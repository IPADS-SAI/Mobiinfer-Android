// Host unit test suite for the MoE I/O-Aware Adaptive Speculative Depth (n_max)
// controller (common/speculative-adaptive.h) and MoE telemetry C APIs (llama.h).
//
// Verifies:
//   1. Hard window_max_rows cliff clamping (eliminates bank-mode fallback cliff).
//   2. Low-W Flash-bound prose (low tail acceptance) contracts smoothly to k=1.
//   3. Low-W Flash-bound code (high acceptance) preserves k=3..5.
//   4. Prose -> Code -> Prose online regime switching recovers upward & contracts back.
//   5. High-W DRAM-resident regime (hit >= 94%, low I/O fraction) holds full n_max (0 regression).
//   6. Hysteresis deadband & cooldown prevent single-step oscillation.
//   7. Env var parsing and NaN/Inf/negative input sanitization.
//   8. C API null-safety (llama_moe_window_max_rows, llama_moe_get_io_telemetry).

#include "llama.h"
#include "speculative-adaptive.h"
#include "speculative-ngram.h"
#include "speculative-internal.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char * expr, const std::string & detail, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n",
                     line, expr, detail.empty() ? "" : " -- ", detail.c_str());
        std::fflush(stderr);
    }
}

#define CHECK(cond) check_cond((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_cond((cond), #cond, (msg), __LINE__)

struct ScopedEnvVar {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char * key, const char * val) : name(key) {
        if (const char * old = std::getenv(key); old != nullptr) {
            had_prev = true;
            prev_val = old;
        }
        set_raw(val);
    }

    ~ScopedEnvVar() {
        set_raw(had_prev ? prev_val.c_str() : nullptr);
    }

    void set_raw(const char * val) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val != nullptr) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

// Deterministic synthetic step generator matching measured MoE Flash-I/O scaling:
//   misses(m) = miss1 * m^0.85,  d_io_ms = misses * t_miss_ms,
//   step_ms   = t_base * (1 + 0.05*k + (k>0 ? 0.12 : 0)) + d_io_ms.
common_speculative_io_adaptive_observation make_step_obs(
        int32_t k_ver,
        int32_t n_acc,
        float   miss1,
        float   t_miss_ms,
        float   t_base_ms,
        float   hit_rate_hint,
        int32_t win_w,
        int32_t win_max_rows) {
    common_speculative_io_adaptive_observation obs{};
    const float m = static_cast<float>(k_ver + 1);
    const float misses = std::max(0.0f, miss1 * std::pow(m, 0.85f));
    const float mr = std::clamp(1.0f - hit_rate_hint, 0.005f, 0.99f);
    const int64_t d_miss   = static_cast<int64_t>(std::lround(misses));
    const int64_t d_unique = std::max<int64_t>(d_miss + 8, static_cast<int64_t>(std::lround(misses / mr)));
    const float d_io_ms    = misses * t_miss_ms;
    const float comp_ms    = t_base_ms * (1.0f + 0.05f * static_cast<float>(k_ver) + (k_ver > 0 ? 0.12f : 0.0f));
    obs.k_verified      = k_ver;
    obs.n_accepted      = std::clamp(n_acc, 0, k_ver);
    obs.step_ms         = comp_ms + d_io_ms;
    obs.d_unique        = d_unique;
    obs.d_miss          = d_miss;
    obs.d_io_ms         = d_io_ms;
    obs.window_width    = win_w;
    obs.window_max_rows = win_max_rows;
    return obs;
}

void test_window_max_rows_hard_cap() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // W=32, window_max_rows=4 (chunk-paging) -> caller n_max=5/6 must clamp to 3 immediately on step 0.
    CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/32, /*max_rows=*/4) == 3);
    CHECK(st.stats.n_win_clamps == 1);

    // W=32, window_max_rows=5 (live-union) -> caller n_max=6 must clamp to 4.
    st.reset();
    CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/32, /*max_rows=*/5) == 4);

    // W=12, window_max_rows=1 -> must clamp to 0 so single-token decode stays in window.
    st.reset();
    CHECK(st.plan_k(cfg, /*caller=*/5, /*W=*/12, /*max_rows=*/1) == 0);

    // W=0 (bank-only, no decode window) -> no window clamp applied.
    st.reset();
    CHECK(st.plan_k(cfg, /*caller=*/5, /*W=*/0, /*max_rows=*/1) == 5);

    // W=96 (< 112 low-RAM guard) still engages hard window cap.
    st.reset();
    CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/96, /*max_rows=*/6) == 5);
    CHECK(st.stats.n_win_clamps == 1);

    // P0-3: Hardware invariant k <= max(0, window_max_rows - 1) applies at ALL window widths
    // (including W >= 112), because exceeding window_max_rows drops the verify batch to cold bank!
    for (int32_t w_hi : { 112, 120, 128, 160 }) {
        st.reset();
        CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/w_hi, /*max_rows=*/6) == 5);
        CHECK(st.stats.n_win_clamps == 1);
        // When window_max_rows >= caller + 1 (e.g. 7 or 8), full caller n_max=6 is preserved.
        st.reset();
        CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/w_hi, /*max_rows=*/7) == 6);
        CHECK(st.stats.n_win_clamps == 0);
    }

    // win_cap_enabled=false disables hard window clamp.
    cfg.win_cap_enabled = false;
    st.reset();
    CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/32, /*max_rows=*/4) == 6);
}

void test_low_w_prose_contracts_to_1() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Simulate W=32 prose (p0 ~ 0.60, p1 ~ 0.25, miss1=50, t_miss=0.80ms, t_base=70ms, hit~78%)
    const int32_t acc_pattern[] = {1, 0, 1, 2, 1, 0, 1, 1, 0, 1, 1, 0};
    int32_t k_last = 0;
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/32, /*max_rows=*/5);
        CHECK(k <= 4); // never violates window_max_rows - 1
        const int32_t a = std::min(k, acc_pattern[step % 12]);
        const auto obs = make_step_obs(k, a, 50.0f, 0.80f, 70.0f, 0.78f, 32, 5);
        st.observe(cfg, obs, 5);
        k_last = k;
    }
    CHECK_MSG(k_last == 1, "W=32 prose should contract to k=1, got k=" + std::to_string(k_last));
    CHECK(st.stats.n_contractions >= 1);

    // Simulate W=64 prose (miss1=29, t_miss=0.72ms, t_base=75ms, hit~88%)
    st.reset();
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/64, /*max_rows=*/8);
        const int32_t a = std::min(k, acc_pattern[step % 12]);
        const auto obs = make_step_obs(k, a, 29.0f, 0.72f, 75.0f, 0.88f, 64, 8);
        st.observe(cfg, obs, 5);
        k_last = k;
    }
    CHECK_MSG(k_last <= 2, "W=64 prose should tighten to k<=2, got k=" + std::to_string(k_last));
}

void test_low_w_code_preserves_depth() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Simulate W=32 code (high acceptance ~0.82 across positions, miss1=60, t_miss=0.72ms, t_base=85ms)
    const int32_t acc_pattern[] = {3, 4, 2, 4, 3, 4, 3, 4};
    int32_t k_last = 0;
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/32, /*max_rows=*/5);
        const int32_t a = std::min(k, acc_pattern[step % 8]);
        const auto obs = make_step_obs(k, a, 60.0f, 0.72f, 85.0f, 0.74f, 32, 5);
        st.observe(cfg, obs, 5);
        k_last = k;
    }
    CHECK_MSG(k_last >= 3 && k_last <= 4, "W=32 code should stay at k=3..4, got k=" + std::to_string(k_last));

    // Simulate W=64 code (high acceptance ~0.82, miss1=35, t_miss=0.65ms, t_base=90ms)
    st.reset();
    const int32_t acc_code64[] = {5, 4, 5, 3, 5, 4, 5, 4};
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/64, /*max_rows=*/8);
        const int32_t a = std::min(k, acc_code64[step % 8]);
        const auto obs = make_step_obs(k, a, 35.0f, 0.65f, 90.0f, 0.85f, 64, 8);
        st.observe(cfg, obs, 5);
        k_last = k;
    }
    CHECK_MSG(k_last >= 4, "W=64 code should stay at k>=4, got k=" + std::to_string(k_last));
}

void test_regime_switch_prose_to_code_and_back() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Phase A: 16 steps of W=48 prose -> contracts to k=1..2
    const int32_t prose_acc[] = {1, 0, 1, 1, 0, 1};
    int32_t k_prose = 0;
    for (int step = 0; step < 16; ++step) {
        const int32_t k = st.plan_k(cfg, 5, 48, 6);
        const auto obs = make_step_obs(k, std::min(k, prose_acc[step % 6]), 40.0f, 0.78f, 72.0f, 0.82f, 48, 6);
        st.observe(cfg, obs, 5);
        k_prose = k;
    }
    CHECK_MSG(k_prose <= 2, "Phase A prose expected k<=2, got " + std::to_string(k_prose));

    // Phase B: 20 steps of code (full acceptance on whatever k is drafted) -> recovers upward to k>=3
    int32_t k_code = 0;
    for (int step = 0; step < 20; ++step) {
        const int32_t k = st.plan_k(cfg, 5, 48, 6);
        const int32_t a = (step % 5 == 4) ? std::max(0, k - 1) : k;
        const auto obs = make_step_obs(k, a, 40.0f, 0.72f, 80.0f, 0.82f, 48, 6);
        st.observe(cfg, obs, 5);
        k_code = k;
    }
    CHECK_MSG(k_code >= 3, "Phase B code recovery expected k>=3, got " + std::to_string(k_code));
    CHECK(st.stats.n_expansions >= 1);

    // Phase C: back to prose -> contracts again
    int32_t k_prose2 = 0;
    for (int step = 0; step < 18; ++step) {
        const int32_t k = st.plan_k(cfg, 5, 48, 6);
        const auto obs = make_step_obs(k, std::min(k, prose_acc[step % 6]), 40.0f, 0.78f, 72.0f, 0.82f, 48, 6);
        st.observe(cfg, obs, 5);
        k_prose2 = k;
    }
    CHECK_MSG(k_prose2 <= 2, "Phase C prose re-contraction expected k<=2, got " + std::to_string(k_prose2));
}

void test_high_w_zero_regression() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // W=192, ~97.5% hit rate, tiny I/O wait (~4-8ms out of 80ms) + healthy acceptance (p_geo ~ 0.80):
    // must hold full n_max=6 with zero short-context regression!
    const int32_t hi_acc[] = {5, 4, 6, 4, 5, 3};
    for (int step = 0; step < 30; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/192, /*max_rows=*/8);
        CHECK_MSG(k == 6, "W=192 high-hit high-acc must hold k=6, got " + std::to_string(k));
        const auto obs = make_step_obs(k, std::min(k, hi_acc[step % 6]), 3.5f, 0.55f, 72.0f, 0.975f, 192, 8);
        st.observe(cfg, obs, 6);
    }
    CHECK(st.stats.n_contractions == 0);
    CHECK(st.stats.n_high_hit_keeps >= 25);

    // W=128 with max_rows=6 and hit=0.90 (< high_hit_bypass 0.94):
    // P0-3 enforces k <= max_rows - 1 = 5 (never drops to cold bank), and P0-4 routes hit=0.90
    // through predict_tps(k) (n_high_hit_keeps == 0) which still selects optimal k=5 at high AL.
    st.reset();
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/128, /*max_rows=*/6);
        CHECK_MSG(k == 5, "W=128 max_rows=6 high-acc must clamp to safe k=5, got " + std::to_string(k));
        const auto obs = make_step_obs(k, std::min(k, hi_acc[step % 6]), 6.0f, 0.55f, 75.0f, 0.90f, 128, 6);
        st.observe(cfg, obs, 6);
    }
    CHECK(st.stats.n_contractions == 0);
    CHECK(st.stats.n_win_clamps == 24);
    CHECK(st.stats.n_high_hit_keeps == 0);
}

void test_p04_no_mid_high_win_keep_bypass() {
    common_speculative_io_adaptive_config cfg{};
    CHECK(std::fabs(cfg.high_hit_min_p_geo - 0.72f) < 1e-6f);
    CHECK(std::fabs(cfg.high_hit_max_io_frac - 0.10f) < 1e-6f);

    // Case 1: W=128/160 with hit=0.88, io_frac~0.25-0.30, p_geo~0.58 (AL~2.3):
    // Previously mid_high_win_keep locked k=6 and bypassed predict_tps(k).
    // Now it MUST go through predict_tps(k) (0 high_hit_keeps) and contract below k=6!
    for (int32_t w : { 128, 160 }) {
        common_speculative_io_adaptive_state st{};
        st.reset();
        const int32_t mid_acc[] = { 1, 2, 1, 0, 2, 1, 1, 2 }; // p_geo ~ 0.55-0.58
        int32_t k_last = 6;
        for (int step = 0; step < 28; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/w, /*max_rows=*/8);
            const auto obs = make_step_obs(k, std::min(k, mid_acc[step % 8]),
                                           /*miss1=*/26.0f, /*t_miss=*/0.75f, /*t_base=*/68.0f,
                                           /*hit=*/0.88f, /*W=*/w, /*max_rows=*/8);
            st.observe(cfg, obs, 6);
            k_last = k;
        }
        CHECK_MSG(st.stats.n_high_hit_keeps == 0,
                  "W=" + std::to_string(w) + " hit=0.88 must NOT trigger high_hit_bypass");
        CHECK_MSG(k_last < 6,
                  "W=" + std::to_string(w) + " mid-AL + significant-IO must contract below k=6, got " +
                  std::to_string(k_last));
    }

    // Case 2: W=192, hit=0.96, low io_frac (~0.05), but p_geo ~ 0.62 (< 0.72):
    // Must NOT engage high_hit_bypass (always run predict_tps optimizer).
    {
        common_speculative_io_adaptive_state st{};
        st.reset();
        const int32_t med_acc[] = { 2, 1, 2, 1, 2, 1 }; // p_geo ~ 0.60
        for (int step = 0; step < 20; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/192, /*max_rows=*/8);
            const auto obs = make_step_obs(k, std::min(k, med_acc[step % 6]),
                                           /*miss1=*/2.0f, /*t_miss=*/0.45f, /*t_base=*/72.0f,
                                           /*hit=*/0.96f, /*W=*/192, /*max_rows=*/8);
            st.observe(cfg, obs, 6);
        }
        CHECK_MSG(st.p_geo() < 0.72f, "Expected p_geo < 0.72, got " + std::to_string(st.p_geo()));
        CHECK_MSG(st.stats.n_high_hit_keeps == 0,
                  "p_geo < 0.72 must NOT trigger high_hit_bypass, got " +
                  std::to_string(st.stats.n_high_hit_keeps));
    }

    // Case 3: W=192, hit=0.96, high p_geo (~0.85 >= 0.72), but io_frac ~ 0.13 (> 0.10):
    // Must NOT engage high_hit_bypass.
    {
        common_speculative_io_adaptive_state st{};
        st.reset();
        for (int step = 0; step < 20; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/192, /*max_rows=*/8);
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = k;
            obs.n_accepted      = (step % 5 == 0) ? (k - 1) : k;
            obs.d_unique        = 500;
            obs.d_miss          = 20; // 96% hit
            obs.d_io_ms         = 14.0f;
            obs.step_ms         = 105.0f; // io_frac = 14/105 = 0.133 > 0.10
            obs.window_width    = 192;
            obs.window_max_rows = 8;
            st.observe(cfg, obs, 6);
        }
        CHECK_MSG(st.stats.n_high_hit_keeps == 0,
                  "io_frac > 0.10 must NOT trigger high_hit_bypass, got " +
                  std::to_string(st.stats.n_high_hit_keeps));
    }
}

void test_p11_pruned_step_no_survivor_bias_or_comp_poisoning() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Feed steps where io_adapt planned k_planned=6, draft ran all 6 slots (draft_ms=14ms),
    // and inner conf_cutoff truncated to k_verified=2 with pruned_pos_prob=0.12.
    // Even if both verified tokens are accepted (na == kv == 2), verify:
    //   1) obs_comp_cnt[2] == 0 (never poisoned by full k_planned=6 draft latency!)
    //   2) p_pos[2] records honest low-prob boundary (prevents survivor bias!)
    //   3) p_geo() does NOT inflate toward 0.95+ as if 2/2 were uncensored 100% acceptance!
    for (int step = 0; step < 12; ++step) {
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = 2;
        obs.k_planned       = 6;
        obs.pruned_pos_prob = 0.12f;
        obs.n_accepted      = 2;
        obs.d_unique        = 400;
        obs.d_miss          = 30;
        obs.d_io_ms         = 15.0f;
        obs.draft_ms        = 14.0f;
        obs.step_ms         = 70.0f * 1.10f + 14.0f + 15.0f;
        obs.window_width    = 96;
        obs.window_max_rows = 8;
        st.observe(cfg, obs, 6);
    }

    CHECK_MSG(st.obs_comp_cnt[2] == 0,
              "Pruned step (k_verified < k_planned) must NOT poison obs_comp_ms_ema[2], got cnt=" +
              std::to_string(st.obs_comp_cnt[2]));
    CHECK_MSG(st.p_pos_den[2] >= 1.0f,
              "Pruned boundary slot j=2 must receive honest denominator, got " +
              std::to_string(st.p_pos_den[2]));
    const float p2_est = st.p_pos_num[2] / st.p_pos_den[2];
    CHECK_MSG(p2_est < 0.25f,
              "Pruned boundary slot j=2 must reflect low cutoff prob (~0.12), got " +
              std::to_string(p2_est));
    CHECK_MSG(st.p_geo() < 0.80f,
              "Pruned na==kv=2 steps must not inflate p_geo to ~0.95+, got " +
              std::to_string(st.p_geo()));

    // Unpruned step (k_planned == k_verified == 2) MUST still record obs_comp_ms_ema[2] normally.
    common_speculative_io_adaptive_observation unpruned{};
    unpruned.k_verified      = 2;
    unpruned.k_planned       = 2;
    unpruned.n_accepted      = 2;
    unpruned.d_unique        = 400;
    unpruned.d_miss          = 30;
    unpruned.d_io_ms         = 15.0f;
    unpruned.draft_ms        = 10.0f;
    unpruned.step_ms         = 70.0f * 1.10f + 10.0f + 15.0f;
    unpruned.window_width    = 96;
    unpruned.window_max_rows = 8;
    st.observe(cfg, unpruned, 6);
    CHECK(st.obs_comp_cnt[2] == 1);
}

void test_p16_observe_acceptance_only_multi_seq() {
    common_speculative_io_adaptive_state s0{};
    common_speculative_io_adaptive_state s1{};
    s0.reset();
    s1.reset();

    // Seq 0: high-acceptance code streak -> p_geo rises >= 0.78 (triggers bypass_p_geo).
    // Seq 1: low-acceptance prose (alternating 1 and 0 accepts) -> p_geo drops <= 0.45 (no bypass).
    for (int step = 0; step < 10; ++step) {
        s0.observe_acceptance_only(/*kv=*/5, /*na=*/5);
        s1.observe_acceptance_only(/*kv=*/5, /*na=*/(step % 2 == 0) ? 1 : 0);
    }
    CHECK(s0.acc_samples == 10u);
    CHECK(s1.acc_samples == 10u);
    CHECK(!s0.has_io_sample && s0.stats.n_updates == 0);
    CHECK(!s1.has_io_sample && s1.stats.n_updates == 0);
    CHECK_MSG(s0.p_geo() >= 0.85f, "Seq 0 high-acc p_geo expected >= 0.85, got " + std::to_string(s0.p_geo()));
    CHECK_MSG(s1.p_geo() <= 0.45f, "Seq 1 low-acc p_geo expected <= 0.45, got " + std::to_string(s1.p_geo()));

    common_speculative_dspine_conf_config ccfg{};
    ccfg.mode = COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON;
    const float lo_probs[6] = { 0.30f, 0.30f, 0.20f, 0.20f, 0.20f, 0.20f };
    // Seq 0 bypasses conf-cutoff via bypass_p_geo (0.78); Seq 1 truncates to 2.
    CHECK(common_speculative_dspine_conf_truncate(ccfg, lo_probs, 6, 6, s0.p_geo()) == 6);
    CHECK(common_speculative_dspine_conf_truncate(ccfg, lo_probs, 6, 6, s1.p_geo()) == 2);
}

void test_inner_outer_coupled_row_cost_and_utility_mode() {
    common_speculative_io_adaptive_config io_cfg{};
    common_speculative_io_adaptive_state  io_st{};
    io_st.reset();

    // Coupled row-cost follows Outer prior_row_compute_frac() across context lengths
    // when not explicitly overridden: 1K -> 0.05, 4K -> 0.0875, 16K -> 0.20.
    const float rc_1k  = common_speculative_coupled_row_cost_ratio(-1.0f, false, io_cfg, io_st, 1024);
    const float rc_4k  = common_speculative_coupled_row_cost_ratio(-1.0f, false, io_cfg, io_st, 4096);
    const float rc_16k = common_speculative_coupled_row_cost_ratio(-1.0f, false, io_cfg, io_st, 16384);
    CHECK(std::fabs(rc_1k  - 0.05f)   < 1e-5f);
    CHECK(std::fabs(rc_4k  - 0.0875f) < 1e-4f);
    CHECK(std::fabs(rc_16k - 0.20f)   < 1e-4f);

    // Explicit row-cost override always wins over Outer prior.
    CHECK(std::fabs(common_speculative_coupled_row_cost_ratio(0.35f, true, io_cfg, io_st, 1024) - 0.35f) < 1e-5f);

    // Utility mode tightens pruning automatically as coupled row-cost grows from 1K -> 16K:
    // probs = {0.80, 0.70, 0.50, 0.50, 0.50, 0.50} => S = {0.80, 0.56, 0.28, 0.14, ...}
    // At 1K (alpha=0.05): U(2)=2.36/1.10=2.145 < U(3)=2.64/1.15=2.296 -> keeps k=3
    // At 16K (alpha=0.20): U(2)=2.36/1.40=1.686 > U(3)=2.64/1.60=1.650 -> prunes to k=2!
    const float probs[6] = { 0.80f, 0.70f, 0.50f, 0.50f, 0.50f, 0.50f };
    common_speculative_dspine_conf_config ucfg{};
    ucfg.mode = COMMON_SPEC_DSPINE_CONF_MODE_UTILITY;
    common_speculative_dspine_conf_gate_state gate{};
    gate.update_hit_rate(ucfg, 0.98f); // Even at high hit rate, UTILITY mode applies!
    CHECK(gate.should_apply(ucfg));
    CHECK(common_speculative_dspine_conf_truncate(ucfg, probs, 6, 6, 0.55f, &gate, rc_1k)  == 3);
    CHECK(common_speculative_dspine_conf_truncate(ucfg, probs, 6, 6, 0.55f, &gate, rc_16k) == 2);

    // In AUTO mode, high-hit gate still bypasses cleanly even when coupled_row_cost is passed;
    // when hit gate engages (hit=0.86), coupled_row_cost tightens 16K vs 1K cleanly!
    common_speculative_dspine_conf_config acfg{};
    acfg.mode = COMMON_SPEC_DSPINE_CONF_MODE_AUTO;
    CHECK(common_speculative_dspine_conf_truncate(acfg, probs, 6, 6, 0.55f, &gate, rc_16k) == 6);
    gate.update_hit_rate(acfg, 0.86f);
    CHECK(common_speculative_dspine_conf_truncate(acfg, probs, 6, 6, 0.55f, &gate, rc_1k)  == 3);
    CHECK(common_speculative_dspine_conf_truncate(acfg, probs, 6, 6, 0.55f, &gate, rc_16k) == 2);
}

void test_long_ctx_sparse_qsa_high_al_vs_low_al() {
    common_speculative_io_adaptive_config cfg{};
    cfg.draft_overhead_frac = 0.16f;

    // 1. Sparse QSA 8.8K GovReport regime (empirical verify slope = 6%/row < 12%, hit = 98%,
    //    p_geo ~ 0.80 >= 0.72, t_base = 70ms, t_dft = 11ms): once 2-point fit measures the true
    //    sparse row slope, compute_inflation_detected() clears and k recovers back to k = 6!
    {
        common_speculative_io_adaptive_state st{};
        st.reset();
        const int32_t hi_acc[] = { 4, 5, 3, 6, 4, 5 }; // p_geo ~ 0.80
        for (int step = 0; step < 36; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/188, /*max_rows=*/7);
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = k;
            obs.n_accepted      = std::min(k, hi_acc[step % 6]);
            obs.d_unique        = 500;
            obs.d_miss          = 10; // 98% hit
            obs.d_io_ms         = 4.0f;
            obs.window_width    = 188;
            obs.window_max_rows = 7;
            obs.n_kv            = 8800;
            obs.draft_ms        = (k > 0) ? 11.0f : 0.0f;
            obs.step_ms         = 70.0f * (1.0f + 0.06f * static_cast<float>(k)) + obs.draft_ms + obs.d_io_ms;
            st.observe(cfg, obs, 6);
        }
        CHECK_MSG(st.k_cur == 6,
                  "Sparse QSA 8.8K high-AL (p_geo>=0.72, 6%/row) must recover to k=6, got k=" +
                  std::to_string(st.k_cur));
    }

    // 2. Sparse QSA 7.1K VCSUM regime (p_geo ~ 0.50 < 0.72, hit = 98%):
    //    must NOT trigger high_hit_bypass and must contract below k = 6!
    {
        common_speculative_io_adaptive_state st{};
        st.reset();
        const int32_t lo_acc[] = { 1, 2, 0, 1, 1, 2, 0, 1 }; // p_geo ~ 0.50
        for (int step = 0; step < 36; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/188, /*max_rows=*/7);
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = k;
            obs.n_accepted      = std::min(k, lo_acc[step % 8]);
            obs.d_unique        = 500;
            obs.d_miss          = 10; // 98% hit
            obs.d_io_ms         = 4.0f;
            obs.window_width    = 188;
            obs.window_max_rows = 7;
            obs.n_kv            = 7100;
            obs.draft_ms        = (k > 0) ? 11.0f : 0.0f;
            obs.step_ms         = 70.0f * (1.0f + 0.06f * static_cast<float>(k)) + obs.draft_ms + obs.d_io_ms;
            st.observe(cfg, obs, 6);
        }
        CHECK(st.stats.n_high_hit_keeps == 0);
        CHECK_MSG(st.k_cur <= 4,
                  "Sparse QSA 7.1K VCSUM low-AL (p_geo~0.50) must contract to k<=4, got k=" +
                  std::to_string(st.k_cur));
    }
}

void test_high_hit_low_acceptance_contracts() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // High-hit-rate DRAM-resident window (W=168, ~97% hit, tiny I/O) with low acceptance
    // (~30%, e.g. Qwen4 3K prose where n_max=5 would force M=6 -> 2x HMX Q-blocks):
    // must NOT stay pinned at k_eff_max=5; must contract k down!
    const int32_t low_acc[] = {0, 1, 0, 0, 1, 0, 1, 0, 0, 1}; // ~30% per-trial p_geo
    int32_t k_last = 5;
    for (int step = 0; step < 28; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/168, /*max_rows=*/8);
        auto obs = make_step_obs(k, std::min(k, low_acc[step % 10]), 2.5f, 0.45f, 70.0f, 0.97f, 168, 8);
        obs.draft_ms = 11.0f;
        obs.n_kv     = 3072;
        st.observe(cfg, obs, 5);
        k_last = k;
    }
    CHECK_MSG(st.p_geo() < 0.40f, "Expected p_geo < 0.40, got " + std::to_string(st.p_geo()));
    CHECK_MSG(k_last < 5, "High-hit low-acceptance must contract below k=5, got k=" + std::to_string(k_last));
    CHECK(st.stats.n_contractions >= 1);
    CHECK(st.stats.n_high_hit_keeps == 0);
}

void test_high_hit_16k_attention_contracts_to_zero_and_recovers() {
    common_speculative_io_adaptive_config cfg{}; // default min_draft=1; auto-bypass to k=0 engages at 16K!
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Phase 1: MiniCPM5 FRID W=160 (100% MoE hit, d_miss=0, d_io_ms=0) at n_kv=16384 where
    // multi-row attention verify + draft (t_nospec=45ms, t_draft=22ms, t_verify(k)=45+10*k)
    // makes spec slower than nospec at low/moderate acceptance (~35%).
    const int32_t low_acc[] = {1, 0, 1, 0, 0, 1, 0, 1};
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/160, /*max_rows=*/8);
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = k;
        obs.n_accepted      = (k > 0) ? std::min(k, low_acc[step % 8]) : 0;
        obs.d_unique        = 432; // 27 MoE layers * 16 experts
        obs.d_miss          = 0;   // 100% FRID hit rate
        obs.d_io_ms         = 0.0f;
        obs.window_width    = 160;
        obs.window_max_rows = 8;
        obs.n_kv            = 16384;
        obs.draft_ms        = (k > 0) ? 22.0f : 0.0f;
        obs.step_ms         = 45.0f + 10.0f * static_cast<float>(k) + obs.draft_ms;
        st.observe(cfg, obs, 5);
    }
    CHECK_MSG(st.k_cur == 0,
              "16K FRID high-attention-cost must contract all the way to k=0 (nospec), got k=" +
              std::to_string(st.k_cur));
    CHECK_MSG(st.t_draft_cnt > 0 && std::fabs(st.t_draft_ms_ema - 22.0f) < 1.0f,
              "Expected real t_draft_ms_ema ~ 22ms, got " + std::to_string(st.t_draft_ms_ema));

    // Phase 2: Acceptance rises sharply (code/table block, 100% accept on k=1 probes and beyond).
    // Periodic zero_probe_interval=16 probes must fire and recover k_cur cleanly back above 0!
    int n_probes = 0;
    for (int step = 0; step < 96; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/160, /*max_rows=*/8);
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = k;
        obs.n_accepted      = k; // full acceptance in code/table regime
        obs.d_unique        = 432;
        obs.d_miss          = 0;
        obs.d_io_ms         = 0.0f;
        obs.window_width    = 160;
        obs.window_max_rows = 8;
        obs.n_kv            = 16384;
        obs.draft_ms        = (k > 0) ? 22.0f : 0.0f;
        obs.step_ms         = 45.0f + 10.0f * static_cast<float>(k) + obs.draft_ms;
        if (k > 0) {
            ++n_probes;
        }
        st.observe(cfg, obs, 5);
    }
    CHECK_MSG(n_probes >= 3, "Expected periodic k=1 probes at 16K to fire, got " + std::to_string(n_probes));
    CHECK_MSG(st.k_cur >= 3, "Expected clean recovery out of k=0 when acceptance rises, got k=" + std::to_string(st.k_cur));
}

void test_io_adaptive_p_min_low_pruning() {
    common_speculative_adaptive_config    adapt_cfg{};
    adapt_cfg.enabled     = true;
    adapt_cfg.n_base      = 5;
    adapt_cfg.n_min_adapt = 3;
    adapt_cfg.n_max_cap   = 6;
    adapt_cfg.p_min_base  = 0.0f;
    adapt_cfg.p_min_low   = 0.25f;
    adapt_cfg.p_min_ext   = 0.40f;

    common_speculative_io_adaptive_config io_cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Cold start (n_updates < 2): p_min_low must NOT trigger prematurely.
    auto p0 = common_speculative_plan_step_io_adaptive(adapt_cfg, io_cfg, st, 5, -1.0f, 168, 8);
    CHECK(std::fabs(p0.p_min - 0.0f) < 1e-6f);

    // Feed low-acceptance observations (p_geo < 0.45): p_min_low (0.25) must engage!
    for (int step = 0; step < 6; ++step) {
        const auto obs = make_step_obs(5, (step % 3 == 0) ? 1 : 0, 2.0f, 0.5f, 70.0f, 0.97f, 168, 8);
        st.observe(io_cfg, obs, 5);
    }
    CHECK(st.p_geo() < 0.45f);
    auto p_low = common_speculative_plan_step_io_adaptive(adapt_cfg, io_cfg, st, 5, -1.0f, 168, 8);
    CHECK_MSG(std::fabs(p_low.p_min - 0.25f) < 1e-6f,
              "Expected p_min_low=0.25 when p_geo < 0.45, got " + std::to_string(p_low.p_min));

    // Recover to high acceptance (p_geo >= 0.45): p_min must return to p_min_base (0.0).
    for (int step = 0; step < 12; ++step) {
        const auto obs = make_step_obs(5, 5, 2.0f, 0.5f, 70.0f, 0.97f, 168, 8);
        st.observe(io_cfg, obs, 5);
    }
    CHECK(st.p_geo() >= 0.45f);
    auto p_hi = common_speculative_plan_step_io_adaptive(adapt_cfg, io_cfg, st, 5, -1.0f, 168, 8);
    CHECK_MSG(std::fabs(p_hi.p_min - 0.0f) < 1e-6f,
              "Expected p_min=0.0 when p_geo >= 0.45, got " + std::to_string(p_hi.p_min));
}

void test_hysteresis_and_sanitization() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Feed NaN / Inf / negative timing values -> controller must never produce NaN or out-of-range k.
    common_speculative_io_adaptive_observation bad{};
    bad.k_verified      = 5;
    bad.n_accepted      = 2;
    bad.step_ms         = std::numeric_limits<float>::quiet_NaN();
    bad.d_unique        = 100;
    bad.d_miss          = 25;
    bad.d_io_ms         = std::numeric_limits<float>::infinity();
    bad.window_width    = 64;
    bad.window_max_rows = 8;
    st.observe(cfg, bad, 5);
    const int32_t k = st.plan_k(cfg, 5, 64, 8);
    CHECK(k >= 1 && k <= 5);
    CHECK(std::isfinite(st.predict_tps(cfg, k)));

    // Disabled config always passes through caller_n_max unchanged.
    cfg.enabled = false;
    st.reset();
    CHECK(st.plan_k(cfg, 6, 32, 4) == 6);
}

void test_non_monotonic_kernel_valley_escape() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Simulate a non-monotonic hardware dispatch valley (e.g. k=2,3 HVX slow at ~250ms while
    // k=1 is 127ms and k=5 is 196ms on W=64 prose). Direct per-k step_ms calibration should
    // escape the slow k=2,3 valley and settle on k=1.
    const int32_t acc_pattern[] = {1, 0, 1, 1, 0, 1};
    int32_t k_last = 0;
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/64, /*max_rows=*/8);
        const int32_t a = std::min(k, acc_pattern[step % 6]);
        auto obs = make_step_obs(k, a, 28.0f, 0.72f, 75.0f, 0.89f, 64, 8);
        if (k == 2 || k == 3) {
            obs.step_ms = 245.0f; // slow HVX valley
        } else if (k == 1) {
            obs.step_ms = 127.0f;
        } else if (k == 5) {
            obs.step_ms = 196.0f;
        }
        st.observe(cfg, obs, 5);
        k_last = k;
    }
    CHECK_MSG(k_last == 1, "Non-monotonic W=64 prose valley should settle at k=1, got k=" + std::to_string(k_last));
}

void test_min_draft_zero_periodic_probe_recovery() {
    common_speculative_io_adaptive_config cfg{};
    cfg.min_draft           = 0;
    cfg.zero_probe_interval = 16;
    common_speculative_io_adaptive_state st{};
    st.reset();

    // Phase 1: Extremely low acceptance + heavy Flash I/O at W=32 -> contracts all the way to k=0.
    for (int step = 0; step < 20; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/32, /*max_rows=*/5);
        if (k > 0) {
            const auto obs = make_step_obs(k, /*n_acc=*/0, 75.0f, 1.10f, 65.0f, 0.72f, 32, 5);
            st.observe(cfg, obs, 5);
        }
    }
    CHECK_MSG(st.k_cur == 0, "Expected k_cur==0 under zero-accept heavy-IO regime, got " + std::to_string(st.k_cur));

    // Phase 2: While k_cur==0, skipping drafts must periodically emit a k=1 probe (every 16 skipped steps),
    // and when those probes observe high code acceptance, the controller must recover out of k=0!
    int n_probes = 0;
    int32_t k_final = 0;
    for (int step = 0; step < 96; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/32, /*max_rows=*/5);
        if (k > 0) {
            ++n_probes;
            const auto obs = make_step_obs(k, /*n_acc=*/k, 45.0f, 0.65f, 80.0f, 0.80f, 32, 5);
            st.observe(cfg, obs, 5);
        }
        k_final = st.k_cur;
    }
    CHECK_MSG(n_probes >= 3, "Expected periodic k=1 probes to fire, got " + std::to_string(n_probes));
    CHECK_MSG(k_final >= 1, "Expected recovery out of k=0 on high-accept probes, got k_cur=" + std::to_string(k_final));

    // Phase 3: Hard window_max_rows == 1 (k_eff_max == 0) must NEVER probe k=1 even over 32 steps.
    st.reset();
    for (int step = 0; step < 32; ++step) {
        CHECK(st.plan_k(cfg, /*caller=*/5, /*W=*/12, /*max_rows=*/1) == 0);
    }
}

void test_cold_step0_no_poisoning_and_header_to_table_recovery() {
    common_speculative_io_adaptive_config cfg{};

    // Case 1: W=96 cold-start header -> warm high-acceptance table (cap=5 & cap=6).
    for (int32_t k_cap : { 5, 6 }) {
        common_speculative_io_adaptive_state st{};
        st.reset();

        const int32_t header_acc[] = { 1, 1, 2, 2 };
        const int32_t body_acc[]   = { 6, 6, 5, 6, 6, 4, 6, 6 };
        int32_t min_k = k_cap;
        int32_t k_last = 0;

        for (int step = 0; step < 36; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/k_cap, /*W=*/96, /*max_rows=*/8);
            min_k = std::min(min_k, k);
            k_last = k;

            const int32_t kv = (step == 0) ? std::min<int32_t>(k, 4)
                             : (step < 3)  ? std::min<int32_t>(k, 3)
                                           : k;
            const int32_t na = std::min(kv, step < 4 ? header_acc[step] : body_acc[(step - 4) % 8]);
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = kv;
            obs.n_accepted      = na;
            obs.window_width    = 96;
            obs.window_max_rows = 8;
            if (step == 0) {
                // Severe cold-window burst right after prefill: 50% miss rate, 208ms I/O, 400ms total.
                obs.d_unique = 933;
                obs.d_miss   = 466;
                obs.d_io_ms  = 208.0f;
                obs.step_ms  = 400.2f;
            } else {
                const float m1 = (step == 1) ? 40.0f : ((step == 2) ? 25.0f : 16.0f);
                const float tm = (step == 1) ? 0.39f : 0.31f;
                const float m  = static_cast<float>(kv + 1);
                const float misses = m1 * std::pow(m, 0.85f);
                obs.d_miss   = static_cast<int64_t>(std::lround(misses));
                obs.d_unique = std::max<int64_t>(obs.d_miss + 8, static_cast<int64_t>(std::lround(320.0f * std::pow(m, 0.65f))));
                obs.d_io_ms  = misses * tm;
                obs.step_ms  = 82.0f * (1.0f + 0.05f * static_cast<float>(kv) + 0.12f) + obs.d_io_ms;
            }
            st.observe(cfg, obs, k_cap);
        }

        CHECK_MSG(st.obs_comp_ms_ema[4] < 160.0f,
                  "Step-0 cold I/O spike must not poison obs_comp_ms_ema[4], got " +
                  std::to_string(st.obs_comp_ms_ema[4]));
        CHECK_MSG(st.predict_step_ms(cfg, k_cap) < 175.0f,
                  "Warm predict_step_ms(k_cap) must reflect warm cache, got " +
                  std::to_string(st.predict_step_ms(cfg, k_cap)));
        CHECK_MSG(min_k >= k_cap - 1,
                  "Cold header must not collapse k by >1 step, got min_k=" + std::to_string(min_k));
        CHECK_MSG(k_last == k_cap,
                  "Warm high-acceptance body must recover full k_cap=" + std::to_string(k_cap) +
                  ", got " + std::to_string(k_last));
        CHECK_MSG(st.stats.avg_k_planned() >= static_cast<double>(k_cap) - 0.30,
                  "Expected high avg_k near k_cap, got " + std::to_string(st.stats.avg_k_planned()));
    }
}

void test_asymmetric_expansion_hysteresis_recovery() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Seed warm state at k_cur = 4 with k_cap = 5 on W = 56 and high acceptance (~85%),
    // where k=5 beats k=4 by ~2.5-3.5% (between expand_hysteresis=0.02 and hysteresis=0.04).
    st.k_cur = 4;
    for (int step = 0; step < 20; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/5, /*W=*/56, /*max_rows=*/8);
        const int32_t a = (step % 6 == 5) ? std::max<int32_t>(0, k - 1) : k;
        const auto obs = make_step_obs(k, a, 31.0f, 0.25f, 90.0f, 0.87f, 56, 8);
        st.observe(cfg, obs, 5);
    }
    CHECK_MSG(st.k_cur == 5,
              "Asymmetric expansion hysteresis must allow 4->5 recovery at high acceptance, got k=" +
              std::to_string(st.k_cur));
    CHECK(st.stats.n_expansions >= 1);
}

void test_persistently_cold_low_ram_initializes_on_step1() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Even when every single step has mr = 0.50 > 0.35 (persistently cold low-RAM window),
    // step 1 must initialize has_io_sample=true and low-acceptance prose must still contract to k=1.
    const int32_t acc_pattern[] = { 1, 0, 1, 0, 1, 0 };
    int32_t k_last = 0;
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/4, /*W=*/24, /*max_rows=*/5);
        const auto obs = make_step_obs(k, std::min(k, acc_pattern[step % 6]), 70.0f, 0.90f, 70.0f, 0.50f, 24, 5);
        st.observe(cfg, obs, 4);
        if (step == 1) {
            CHECK(st.has_io_sample);
        }
        k_last = k;
    }
    CHECK_MSG(k_last == 1,
              "Persistently cold low-RAM prose must still contract to k=1, got k=" + std::to_string(k_last));
}

void test_verify_row_cost_frac_estimator() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Short context prior -> row_compute_frac (0.05)
    CHECK(std::fabs(st.estimate_verify_row_cost_frac(cfg) - 0.05f) < 1e-5f);

    // Cold step-0 long-context prior via n_kv_hint (last_n_kv == 0 before first observe()):
    //   n_kv_hint = 1024  -> 0.05
    //   n_kv_hint = 4096  -> 0.05 * (1 + 0.75 * 1) = 0.0875
    //   n_kv_hint = 16384 -> 0.05 * (1 + 0.75 * 4) = 0.20
    CHECK(std::fabs(st.prior_row_compute_frac(cfg, /*n_kv_hint=*/1024) - 0.05f) < 1e-5f);
    CHECK(std::fabs(st.estimate_verify_row_cost_frac(cfg, /*n_kv_hint=*/1024) - 0.05f) < 1e-5f);
    CHECK(std::fabs(st.estimate_verify_row_cost_frac(cfg, /*n_kv_hint=*/4096) - 0.0875f) < 1e-4f);
    CHECK(std::fabs(st.estimate_verify_row_cost_frac(cfg, /*n_kv_hint=*/16384) - 0.20f) < 1e-4f);

    // Long context prior (n_kv=16384, zero_bypass_min_n_kv=4096 -> scale=4 -> 0.05 * 4 = 0.20)
    // Smaller n_kv_hint must never downgrade last_n_kv (uses std::max(last_n_kv, n_kv_hint)).
    st.last_n_kv = 16384;
    CHECK(std::fabs(st.estimate_verify_row_cost_frac(cfg) - 0.20f) < 1e-4f);
    CHECK(std::fabs(st.estimate_verify_row_cost_frac(cfg, /*n_kv_hint=*/2048) - 0.20f) < 1e-4f);

    // Empirical 2-point linear verify fit: t_v0=45ms, slope=10ms -> 10/45 = 0.2222
    for (int i = 0; i < 4; ++i) {
        common_speculative_io_adaptive_observation zobs{};
        zobs.k_verified = 0; zobs.d_unique = 432; zobs.d_miss = 0;
        zobs.step_ms = 45.0f; zobs.n_kv = 16384; zobs.window_width = 160; zobs.window_max_rows = 8;
        st.observe(cfg, zobs, 5);

        common_speculative_io_adaptive_observation kobs{};
        kobs.k_verified = 5; kobs.n_accepted = 2; kobs.d_unique = 432; kobs.d_miss = 0;
        kobs.draft_ms = 20.0f; kobs.step_ms = 45.0f + 50.0f + 20.0f;
        kobs.n_kv = 16384; kobs.window_width = 160; kobs.window_max_rows = 8;
        st.observe(cfg, kobs, 5);
    }
    const float c_emp = st.estimate_verify_row_cost_frac(cfg);
    CHECK_MSG(std::fabs(c_emp - (10.0f / 45.0f)) < 0.02f,
              "Expected empirical verify row cost frac ~0.222, got " + std::to_string(c_emp));

    // When MoE Flash I/O misses are non-trivial, estimate_total_verify_row_cost_frac()
    // includes marginal I/O miss scaling above pure compute slope.
    common_speculative_io_adaptive_state st_io{};
    st_io.reset();
    for (int i = 0; i < 6; ++i) {
        const auto obs = make_step_obs(/*k=*/4, /*a=*/3, /*m1=*/14.0f, /*tm=*/0.65f,
                                       /*tb=*/46.0f, /*hr=*/0.94f, /*W=*/160, /*max_rows=*/8);
        st_io.observe(cfg, obs, 5);
    }
    const float c_comp = st_io.estimate_verify_row_cost_frac(cfg);
    const float c_tot  = st_io.estimate_total_verify_row_cost_frac(cfg);
    CHECK_MSG(c_tot > c_comp + 0.05f && c_tot < 0.65f,
              "Expected total verify row cost frac > compute frac when MoE misses present, got comp=" +
              std::to_string(c_comp) + " tot=" + std::to_string(c_tot));
}

void test_cheap_draft_2k_no_premature_k0_lockin() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // 2K doc summary with cheap draft (t_dft=6ms, t_base=70ms -> d_frac=0.086 < 0.12)
    // and modest acceptance (~22%, above k=1 breakeven ~0.14): must hold k >= 1, NOT lock into k=0!
    const int32_t modest_acc[] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0 }; // ~22-30% p_geo
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/160, /*max_rows=*/8);
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = k;
        obs.n_accepted      = (k > 0) ? std::min(k, modest_acc[step % 10]) : 0;
        obs.d_unique        = 432;
        obs.d_miss          = 4;
        obs.d_io_ms         = 1.5f;
        obs.window_width    = 160;
        obs.window_max_rows = 8;
        obs.n_kv            = 2048;
        obs.draft_ms        = (k > 0) ? 6.0f : 0.0f;
        obs.step_ms         = 70.0f * (1.0f + 0.05f * static_cast<float>(k)) + obs.draft_ms + obs.d_io_ms;
        st.observe(cfg, obs, 6);
    }
    CHECK_MSG(st.k_cur >= 1,
              "2K cheap-draft (d_frac<0.12) above breakeven must not over-trigger k=0, got k=" +
              std::to_string(st.k_cur));

    // If acceptance genuinely collapses to 0% (< breakeven ~0.14), it still contracts cleanly to k=0.
    // Stop as soon as k_cur first reaches 0 so we can verify both the fast first probe (8 steps)
    // and exponential backoff to full zero_probe_interval (16 steps) after a 0-accept probe.
    for (int step = 0; step < 20 && st.k_cur != 0; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/160, /*max_rows=*/8);
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = k;
        obs.n_accepted      = 0;
        obs.d_unique        = 432;
        obs.d_miss          = 4;
        obs.d_io_ms         = 1.5f;
        obs.window_width    = 160;
        obs.window_max_rows = 8;
        obs.n_kv            = 2048;
        obs.draft_ms        = (k > 0) ? 6.0f : 0.0f;
        obs.step_ms         = 70.0f * (1.0f + 0.05f * static_cast<float>(k)) + obs.draft_ms + obs.d_io_ms;
        st.observe(cfg, obs, 6);
    }
    CHECK_MSG(st.k_cur == 0,
              "2K total acceptance collapse (0%) must still contract to k=0, got k=" +
              std::to_string(st.k_cur));
    CHECK(st.zero_probe_fails == 0);

    // Fast-first-probe (8 steps) + backoff to full zero_probe_interval (16 steps) on failed probe:
    // After contracting to k=0 with cheap draft & low I/O, first k=1 probe fires at step 8;
    // if that probe gets 0 accepts, zero_probe_fails increments and the next probe backs off to 16.
    int steps_to_first_probe = 0;
    for (int s = 1; s <= 16; ++s) {
        const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/160, /*max_rows=*/8);
        if (k == 1) {
            steps_to_first_probe = s;
            common_speculative_io_adaptive_observation zmiss{};
            zmiss.k_verified = 1; zmiss.n_accepted = 0;
            zmiss.d_unique = 432; zmiss.d_miss = 4; zmiss.d_io_ms = 1.5f;
            zmiss.window_width = 160; zmiss.window_max_rows = 8; zmiss.n_kv = 2048;
            zmiss.draft_ms = 6.0f; zmiss.step_ms = 70.0f * 1.05f + 6.0f + 1.5f;
            st.observe(cfg, zmiss, 6);
            break;
        }
    }
    CHECK_MSG(steps_to_first_probe == 8,
              "Cheap-draft first k=0 probe must fire at step 8, got " +
              std::to_string(steps_to_first_probe));
    CHECK(st.zero_probe_fails == 1);

    int steps_to_second_probe = 0;
    for (int s = 1; s <= 20; ++s) {
        const int32_t k = st.plan_k(cfg, /*caller=*/6, /*W=*/160, /*max_rows=*/8);
        if (k == 1) {
            steps_to_second_probe = s;
            break;
        }
    }
    CHECK_MSG(steps_to_second_probe == cfg.zero_probe_interval,
              "After a failed k=1 probe, backoff must return to full zero_probe_interval=16, got " +
              std::to_string(steps_to_second_probe));
}

void test_k_ge_2_contracts_smoothly_under_k0_blackout_hysteresis() {
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    // Configure an uninflated cheap-draft state (d_frac_obs = 0.14 < 0.15, !comp_inflated,
    // t_base = 100ms, c_row = 0.05) with p_geo ~ 0.135 where k_best == 0:
    //   tps(0) = 1.000 / 100 = 0.010000
    //   tps(1) = 1.135 / 119 = 0.009538 -> rel_gain(0 vs 1) = +4.85% (in [0.04, 0.08))
    //   tps(2) = 1.153 / 124 = 0.009300 -> rel_gain(0 vs 2) = +7.52% (in [0.04, 0.08))
    // Scoping the 0.08 blackout hysteresis to k_cur == 1 allows k_cur >= 2 to contract smoothly
    // (2 -> 1) when 0.04 <= rel_gain < 0.08, while still protecting k_cur == 1 from premature k=0.
    st.k_cur            = 2;
    st.has_io_sample    = true;
    st.miss_rate_ema    = 0.0f;
    st.miss1_ema        = 0.0f;
    st.io_frac_ema      = 0.0f;
    st.t_base_ema       = 100.0f;
    st.t_draft_ms_ema   = 14.0f;
    st.t_draft_cnt      = 8;
    st.last_n_kv        = 2048;
    st.acc_succ_ema     = 13.5f;
    st.acc_trials_ema   = 100.0f;
    st.stats.n_updates  = 10;
    st.steps_since_chg  = cfg.cooldown_steps;

    const float tps0 = st.predict_tps(cfg, 0);
    const float tps1 = st.predict_tps(cfg, 1);
    const float tps2 = st.predict_tps(cfg, 2);
    const float rg2  = (tps0 - tps2) / tps2;
    const float rg1  = (tps0 - tps1) / tps1;
    CHECK(tps0 > tps1 && tps1 > tps2);
    CHECK_MSG(rg2 >= 0.04f && rg2 < 0.08f,
              "Expected rel_gain(0 vs 2) in [0.04, 0.08), got " + std::to_string(rg2));
    CHECK_MSG(rg1 >= 0.04f && rg1 < 0.08f,
              "Expected rel_gain(0 vs 1) in [0.04, 0.08), got " + std::to_string(rg1));

    // Step with k_verified=0 (non-perturbing acceptance, preserves t_base=100ms) -> must step 2 -> 1.
    common_speculative_io_adaptive_observation obs{};
    obs.k_verified      = 0;
    obs.n_accepted      = 0;
    obs.d_unique        = 432;
    obs.d_miss          = 0;
    obs.d_io_ms         = 0.0f;
    obs.window_width    = 160;
    obs.window_max_rows = 8;
    obs.n_kv            = 2048;
    obs.step_ms         = 100.0f;
    st.observe(cfg, obs, 5);
    CHECK_MSG(st.k_cur == 1,
              "k_cur=2 with k_best=0 and rel_gain in [0.04, 0.08) must step down to k=1, got k=" +
              std::to_string(st.k_cur));

    // At k_cur=1 after cooldown, the same [0.04, 0.08) gain must NOT cross into k=0 blackout.
    st.steps_since_chg = cfg.cooldown_steps;
    st.observe(cfg, obs, 5);
    CHECK_MSG(st.k_cur == 1,
              "k_cur=1 with cheap draft & rel_gain < 0.08 must hold k=1, got k=" +
              std::to_string(st.k_cur));
}

void test_env_parsing_and_c_api_null_safety() {
    {
        ScopedEnvVar e1("LLAMA_SPEC_IO_ADAPTIVE", "0");
        ScopedEnvVar e2("LLAMA_SPEC_IO_ADAPTIVE_MIN", "0");
        ScopedEnvVar e3("LLAMA_SPEC_IO_ADAPTIVE_HYST", "0.08");
        ScopedEnvVar e4("LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT", "0.96");
        ScopedEnvVar e5("LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP", "0.90");
        ScopedEnvVar e6("LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP", "0");
        ScopedEnvVar e7("LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN", "4");

        const auto cfg = common_speculative_io_adaptive_apply_env({});
        CHECK(!cfg.enabled);
        CHECK(cfg.min_draft == 0);
        CHECK(std::fabs(cfg.hysteresis - 0.08f) < 1e-5f);
        CHECK(std::fabs(cfg.high_hit_bypass - 0.96f) < 1e-5f);
        CHECK(std::fabs(cfg.miss_exp - 0.90f) < 1e-5f);
        CHECK(!cfg.win_cap_enabled);
        CHECK(cfg.cooldown_steps == 4);
    }

    // C API null safety
    CHECK(llama_moe_window_max_rows(nullptr) == 0);
    llama_moe_io_telemetry telem{};
    CHECK(!llama_moe_get_io_telemetry(nullptr, &telem));
    CHECK(!llama_moe_get_io_telemetry(nullptr, nullptr));
}

void test_dspine_conf_hit_rate_gate_high_vs_low_hit() {
    const float lo_probs[7]  = { 0.20f, 0.25f, 0.18f, 0.15f, 0.10f, 0.08f, 0.05f };
    const float mid_probs[7] = { 0.70f, 0.70f, 0.60f, 0.50f, 0.50f, 0.50f, 0.50f };

    common_speculative_dspine_conf_config cfg{}; // AUTO mode, p_min_tok=0.25, p_min_cum=0.15, hit=[<=0.91 on, >=0.94 off]
    CHECK(cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_AUTO);

    // 1. High-hit DRAM-resident MoE regime (W=192, ~97% hit): AUTO mode must bypass conf-cutoff
    //    even on uncertain prose chains so full speculative proposal depth is preserved.
    common_speculative_io_adaptive_config io_cfg{};
    common_speculative_io_adaptive_state  io_st{};
    io_st.reset();
    common_speculative_dspine_conf_gate_state gate{};
    gate.reset();
    common_speculative_dspine_conf_stats stats{};

    for (int step = 0; step < 12; ++step) {
        const auto obs = make_step_obs(/*k=*/6, /*a=*/3, /*miss1=*/3.5f, /*t_miss=*/0.55f,
                                       /*t_base=*/62.0f, /*hit=*/0.97f, /*W=*/192, /*max_rows=*/8);
        io_st.observe(io_cfg, obs, 6);
        if (io_st.has_io_sample) {
            gate.update_hit_rate(cfg, 1.0f - io_st.miss_rate_ema);
        }
        const bool bypassed = (cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_AUTO) && !gate.should_apply(cfg);
        const int32_t k_take = common_speculative_dspine_conf_truncate(
                cfg, lo_probs, 7, 7, /*obs_p_geo=*/0.60f, &gate);
        stats.record(7, k_take, bypassed);
        CHECK_MSG(k_take == 7, "97% hit rate must bypass conf-cutoff, got k_take=" + std::to_string(k_take));
    }
    CHECK(!gate.active);
    CHECK(stats.n_hit_bypass == 12);
    CHECK(stats.n_truncated == 0);

    // 2. Low-hit UFS-bound MoE regime (W=96, ~86% hit): AUTO mode must engage conf-cutoff
    //    and prune uncertain tail rows while still respecting high-AL bypass_p_geo.
    io_st.reset();
    gate.reset();
    stats = {};
    for (int step = 0; step < 12; ++step) {
        const auto obs = make_step_obs(/*k=*/6, /*a=*/3, /*miss1=*/34.0f, /*t_miss=*/0.70f,
                                       /*t_base=*/75.0f, /*hit=*/0.86f, /*W=*/96, /*max_rows=*/8);
        io_st.observe(io_cfg, obs, 6);
        if (io_st.has_io_sample) {
            gate.update_hit_rate(cfg, 1.0f - io_st.miss_rate_ema);
        }
    }
    CHECK_MSG(gate.active, "86% hit rate must engage conf-cutoff");
    CHECK(gate.should_apply(cfg));
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs,  7, 7, /*obs_p_geo=*/0.60f, &gate) == 2);
    CHECK(common_speculative_dspine_conf_truncate(cfg, mid_probs, 7, 7, /*obs_p_geo=*/0.60f, &gate) == 3);
    // High-AL streak bypass (p_geo >= 0.78) still applies cleanly when engaged.
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs,  7, 7, /*obs_p_geo=*/0.85f, &gate) == 7);
}

void test_dspine_conf_hit_rate_gate_hysteresis_no_chatter() {
    const float lo_probs[7] = { 0.20f, 0.25f, 0.18f, 0.15f, 0.10f, 0.08f, 0.05f };
    common_speculative_dspine_conf_config     cfg{}; // enable <= 0.91, disable >= 0.94
    common_speculative_dspine_conf_gate_state gate{};
    gate.reset();

    // Fresh state starts bypassed; deadband sample (0.925) must stay bypassed.
    CHECK(!gate.update_hit_rate(cfg, 0.925f));
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);

    // Drop to enable boundary (0.91) -> engages.
    CHECK(gate.update_hit_rate(cfg, 0.91f));
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 2);

    // Chattering inside (0.91, 0.94) must remain engaged without flipping.
    for (float hr : { 0.915f, 0.925f, 0.935f, 0.939f, 0.920f, 0.912f }) {
        CHECK_MSG(gate.update_hit_rate(cfg, hr),
                  "Hysteresis must hold engaged at hit=" + std::to_string(hr));
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 2);
    }

    // Rise to disable boundary (0.94) -> disengages cleanly.
    CHECK(!gate.update_hit_rate(cfg, 0.94f));
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);

    // Chattering inside (0.91, 0.94) must remain bypassed without flipping.
    for (float hr : { 0.935f, 0.925f, 0.915f, 0.911f, 0.930f }) {
        CHECK_MSG(!gate.update_hit_rate(cfg, hr),
                  "Hysteresis must hold bypassed at hit=" + std::to_string(hr));
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);
    }

    // Standalone counter tracker (used when io_adapt is disabled or n_seq > 1):
    gate.reset();
    int64_t uniq = 1000;
    int64_t miss = 50;
    // Baseline snapshot
    CHECK(!gate.observe_telemetry_counters(cfg, uniq, miss));
    // Cold step-0 burst (mr = 50% > 35%) must be skipped (stays bypassed).
    uniq += 400; miss += 200;
    CHECK(!gate.observe_telemetry_counters(cfg, uniq, miss));
    // Warm 97% hit steps keep gate bypassed.
    for (int s = 0; s < 5; ++s) {
        uniq += 400; miss += 12; // 97% hit
        CHECK(!gate.observe_telemetry_counters(cfg, uniq, miss));
    }
    // Dynamic shrink to 86% hit -> EWMA drops below 0.91 and engages conf-cutoff.
    for (int s = 0; s < 10; ++s) {
        uniq += 400; miss += 56; // 86% hit
        gate.observe_telemetry_counters(cfg, uniq, miss);
    }
    CHECK_MSG(gate.active, "Counter tracker must engage after sustained 86% hit rate");
    // Counter reset (e.g., context reset) must re-baseline safely without corrupting state.
    CHECK(gate.observe_telemetry_counters(cfg, /*total_unique=*/10, /*total_miss=*/1));
    // Warm recovery back to 97% hit -> disengages conf-cutoff.
    for (int s = 0; s < 14; ++s) {
        uniq = 10 + (s + 1) * 400;
        miss = 1  + (s + 1) * 12; // 97% hit
        gate.observe_telemetry_counters(cfg, uniq, miss);
    }
    CHECK_MSG(!gate.active, "Counter tracker must disengage after recovery to 97% hit rate");
}

void test_dspine_conf_hit_rate_gate_explicit_overrides() {
    const float lo_probs[7] = { 0.20f, 0.25f, 0.18f, 0.15f, 0.10f, 0.08f, 0.05f };

    // 1. Explicit FORCE_ON always wins (even at 97% hit or no telemetry).
    {
        ScopedEnvVar e("LLAMA_DSPINE_CONF_CUTOFF", "1");
        const auto cfg = common_speculative_dspine_conf_apply_env({});
        CHECK(cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_FORCE_ON);

        common_speculative_dspine_conf_gate_state gate{};
        gate.update_hit_rate(cfg, 0.97f);
        CHECK(!gate.active);
        CHECK(gate.should_apply(cfg));
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 2);

        gate.on_no_telemetry();
        CHECK(gate.should_apply(cfg));
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 2);
    }

    // 2. Explicit FORCE_OFF always wins (even at 86% hit or nullptr gate).
    {
        ScopedEnvVar e("LLAMA_DSPINE_CONF_CUTOFF", "off");
        const auto cfg = common_speculative_dspine_conf_apply_env({});
        CHECK(cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_FORCE_OFF);

        common_speculative_dspine_conf_gate_state gate{};
        gate.update_hit_rate(cfg, 0.86f);
        CHECK(gate.active);
        CHECK(!gate.should_apply(cfg));
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, nullptr) == 7);
    }

    // 3. Legacy explicit disable via MIN_P=0 & MIN_CUM=0 still disables even when FORCE_ON or low-hit.
    {
        ScopedEnvVar e1("LLAMA_DSPINE_CONF_CUTOFF", "on");
        ScopedEnvVar e2("LLAMA_DSPINE_CONF_MIN_P", "0");
        ScopedEnvVar e3("LLAMA_DSPINE_CONF_MIN_CUM", "0");
        const auto cfg = common_speculative_dspine_conf_apply_env({});
        common_speculative_dspine_conf_gate_state gate{};
        gate.update_hit_rate(cfg, 0.86f);
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);
    }
}

void test_dspine_conf_hit_rate_gate_non_moe_and_sanitization() {
    const float lo_probs[7] = { 0.20f, 0.25f, 0.18f, 0.15f, 0.10f, 0.08f, 0.05f };
    common_speculative_dspine_conf_config     cfg{}; // AUTO mode
    common_speculative_dspine_conf_gate_state gate{};

    // Non-MoE / full-resident MoE (no telemetry): AUTO mode bypasses cleanly.
    gate.on_no_telemetry();
    CHECK(!gate.should_apply(cfg));
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);

    // Transition from low-hit engaged -> full-resident no-telemetry resets latch cleanly.
    CHECK(gate.update_hit_rate(cfg, 0.86f));
    CHECK(gate.should_apply(cfg));
    gate.on_no_telemetry();
    CHECK(!gate.active);
    CHECK(!gate.should_apply(cfg));
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);

    // Direct backward-compat call with hit_gate == nullptr still applies configured thresholds.
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f) == 2);

    // NaN / Inf / out-of-range hit rates are ignored safely without corrupting latch.
    CHECK(!gate.update_hit_rate(cfg, std::numeric_limits<float>::quiet_NaN()));
    CHECK(!gate.update_hit_rate(cfg, std::numeric_limits<float>::infinity()));
    CHECK(!gate.update_hit_rate(cfg, -0.5f));
    CHECK(!gate.update_hit_rate(cfg, 1.5f));
    CHECK(!gate.active);

    // Inverted thresholds are sanitized (enable <= disable, never UB).
    common_speculative_dspine_conf_config inv_cfg{};
    inv_cfg.hit_gate_enable  = 0.96f;
    inv_cfg.hit_gate_disable = 0.90f;
    float lo_eff = 0.0f;
    float hi_eff = 0.0f;
    inv_cfg.effective_hit_gate_thresholds(lo_eff, hi_eff);
    CHECK(lo_eff <= hi_eff);
    CHECK(std::fabs(lo_eff - 0.90f) < 1e-6f);
    CHECK(std::fabs(hi_eff - 0.90f) < 1e-6f);
    CHECK(!gate.update_hit_rate(inv_cfg, 0.90f)); // tie at hi_thr bypasses
    CHECK(gate.update_hit_rate(inv_cfg, 0.89f));  // strictly below engages
}

void test_dspine_conf_hit_rate_gate_cold_start_warmup() {
    const float lo_probs[7] = { 0.20f, 0.25f, 0.18f, 0.15f, 0.10f, 0.08f, 0.05f };
    common_speculative_dspine_conf_config cfg{}; // default min_updates=6, low_residency_ratio=0.55

    // 1. High-residency (W=192/256 = 0.75) cold-start dip during updates 1..5 must stay bypassed,
    //    then warm updates >= 6 at hit=0.97 keep gate bypassed (zero spurious truncations).
    {
        common_speculative_dspine_conf_gate_state gate{};
        gate.reset();
        for (uint32_t upd = 1; upd <= 5; ++upd) {
            CHECK_MSG(!gate.update_hit_rate(cfg, 0.85f, upd, /*window_ratio=*/0.75f),
                      "High-residency cold-start dip at upd=" + std::to_string(upd) + " must stay bypassed");
            CHECK(!gate.active);
            CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);
        }
        for (uint32_t upd = 6; upd <= 10; ++upd) {
            CHECK(!gate.update_hit_rate(cfg, 0.97f, upd, /*window_ratio=*/0.75f));
            CHECK(!gate.active);
            CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 7);
        }
    }

    // 2. High-residency sustained low hit (updates >= 6 at hit=0.89) must engage cleanly,
    //    and clearing active -> false on hit >= 0.94 is always allowed immediately.
    {
        common_speculative_dspine_conf_gate_state gate{};
        gate.reset();
        CHECK(!gate.update_hit_rate(cfg, 0.89f, /*n_updates=*/5, /*window_ratio=*/0.75f));
        CHECK(!gate.active);
        CHECK_MSG(gate.update_hit_rate(cfg, 0.89f, /*n_updates=*/6, /*window_ratio=*/0.75f),
                  "High-residency sustained low hit at upd=6 must engage");
        CHECK(gate.active);
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 2);
        // Clearing on recovery >= 0.94 is always allowed even if n_updates < min_updates.
        CHECK(!gate.update_hit_rate(cfg, 0.95f, /*n_updates=*/1, /*window_ratio=*/0.75f));
        CHECK(!gate.active);
    }

    // 3. Low-residency (W=96/256 = 0.375 < 0.55) low hit engages immediately at updates == 1.
    {
        common_speculative_dspine_conf_gate_state gate{};
        gate.reset();
        CHECK_MSG(gate.update_hit_rate(cfg, 0.88f, /*n_updates=*/1, /*window_ratio=*/0.375f),
                  "Low-residency W=96 low hit must engage immediately at upd=1");
        CHECK(gate.active);
        CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7, 0.55f, &gate) == 2);
    }

    // 4. Unknown residency (window_ratio < 0 or NaN) falls back safely to warmup requirement.
    {
        common_speculative_dspine_conf_gate_state gate{};
        gate.reset();
        CHECK(!gate.update_hit_rate(cfg, 0.85f, /*n_updates=*/3, /*window_ratio=*/-1.0f));
        CHECK(!gate.update_hit_rate(cfg, 0.85f, /*n_updates=*/5, std::numeric_limits<float>::quiet_NaN()));
        CHECK(gate.update_hit_rate(cfg, 0.85f, /*n_updates=*/6, /*window_ratio=*/-1.0f));
        CHECK(gate.active);
    }

    // 5. Fallback observe_telemetry_counters respects window_ratio & telem_updates warmup.
    {
        common_speculative_dspine_conf_gate_state gate{};
        gate.reset();
        int64_t uniq = 1000;
        int64_t miss = 50;
        CHECK(!gate.observe_telemetry_counters(cfg, uniq, miss, /*window_ratio=*/0.75f));
        // 5 low-hit updates (85% hit) on high-residency -> still bypassed during warmup.
        for (int s = 0; s < 5; ++s) {
            uniq += 400; miss += 60;
            CHECK(!gate.observe_telemetry_counters(cfg, uniq, miss, /*window_ratio=*/0.75f));
        }
        // 6th update still low hit -> engages.
        uniq += 400; miss += 60;
        CHECK(gate.observe_telemetry_counters(cfg, uniq, miss, /*window_ratio=*/0.75f));
        CHECK(gate.active);

        // Low-residency counter path engages on 1st non-skipped low-hit update.
        gate.reset();
        uniq = 1000; miss = 50;
        CHECK(!gate.observe_telemetry_counters(cfg, uniq, miss, /*window_ratio=*/0.375f));
        uniq += 400; miss += 60; // 85% hit
        CHECK(gate.observe_telemetry_counters(cfg, uniq, miss, /*window_ratio=*/0.375f));
        CHECK(gate.active);
    }
}

void test_dspine_ngram_io_adapt_shield_and_k0_rescue() {
    // Mirror draft-dspine's io_adapt (draft_overhead_frac=0.16) + LLAMA_SPEC_NGRAM_PREMATCH=1
    // orchestration:
    //  1. io_adapt contracts neural draft to k=0 under 0% acceptance + inflated compute;
    //  2. N-gram pre-matcher rescues k=0 steps (ng_ctx.neural_bypassed_k0 == true -> n_k0_hits >= 1);
    //  3. ngram_last_step gating shields io_adapt's t_draft_ms_ema, acc_samples, p_geo(),
    //     n_updates, and obs_comp_ms_ema[] from 0 ms N-gram steps;
    //  4. Subsequent neural draft steps resume cleanly when N-gram misses or enters cooldown.
    common_speculative_io_adaptive_config io_cfg{};
    io_cfg.draft_overhead_frac = 0.16f;
    common_speculative_io_adaptive_state io_st{};
    io_st.reset();

    common_speculative_ngram_config ng_cfg{};
    ng_cfg.enabled        = true;
    ng_cfg.n_min          = 4;
    ng_cfg.n_max_gram     = 8;
    ng_cfg.min_draft      = 2;
    ng_cfg.cooldown_steps = 2;
    ng_cfg.fallback_on_k0 = true;

    const std::vector<llama_token> prompt = {
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
        200, 201, 202, 203, 204, 205,
        100, 101, 102, 103, 104
    };
    common_speculative_ngram_state ng_st{};
    ng_st.reset(ng_cfg, prompt);

    // Phase 1: Drive io_adapt to k_cur == 0 with 0% neural acceptance at 8K context.
    for (int step = 0; step < 24 && io_st.k_cur != 0; ++step) {
        const int32_t k = io_st.plan_k(io_cfg, /*caller=*/6, /*W=*/160, /*max_rows=*/8);
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = k;
        obs.n_accepted      = 0;
        obs.d_unique        = 432;
        obs.d_miss          = 4;
        obs.d_io_ms         = 1.5f;
        obs.window_width    = 160;
        obs.window_max_rows = 8;
        obs.n_kv            = 8192;
        obs.draft_ms        = (k > 0) ? 9.5f : 0.0f;
        obs.step_ms         = 60.0f * (1.0f + 0.18f * static_cast<float>(k)) + obs.draft_ms + obs.d_io_ms;
        io_st.observe(io_cfg, obs, 6);
    }
    CHECK_MSG(io_st.k_cur == 0, "Expected draft-dspine io_adapt to contract to k=0, got k=" + std::to_string(io_st.k_cur));

    // Snapshot io_adapt state right before N-gram k=0 rescue steps.
    const uint64_t snap_updates   = io_st.stats.n_updates;
    const uint64_t snap_plans     = io_st.stats.n_plans;
    const uint32_t snap_acc_cnt   = io_st.acc_samples;
    const float    snap_p_geo     = io_st.p_geo();
    const float    snap_draft_ms  = io_st.t_draft_ms_ema;
    const float    snap_comp0     = io_st.obs_comp_ms_ema[0];

    // Phase 2: N-gram pre-matcher runs BEFORE io_adapt::plan_k and rescues k=0 steps.
    const int32_t k_win_cap = common_speculative_io_adaptive_state::compute_win_cap(io_cfg, 6, 160, 8);
    CHECK(k_win_cap == 6);
    common_speculative_ngram_context ng_ctx{};
    ng_ctx.n_kv                 = 8192;
    ng_ctx.compute_inflated     = io_st.compute_inflation_detected(io_cfg, k_win_cap) ||
                                  (io_cfg.zero_bypass_min_n_kv > 0 && ng_ctx.n_kv >= io_cfg.zero_bypass_min_n_kv);
    ng_ctx.neural_bypassed_k0   = (io_st.k_cur == 0) && (io_st.effective_min_draft(io_cfg, k_win_cap) == 0);
    ng_ctx.verify_row_cost_frac = io_st.estimate_total_verify_row_cost_frac(io_cfg, ng_ctx.n_kv);
    CHECK(ng_ctx.neural_bypassed_k0);

    std::vector<llama_token> ng_out;
    uint8_t ngram_last_step = 0;
    const bool hit = ng_st.try_draft(ng_cfg, prompt, /*id_last=*/105, k_win_cap, ng_out, ng_ctx);
    CHECK_MSG(hit, "Unambiguous 6-gram must rescue draft-dspine k=0 step");
    CHECK(ng_out.size() >= 2 && ng_out[0] == 106 && ng_out[1] == 107);
    CHECK(ng_st.stats.n_k0_hits == 1);
    ngram_last_step = 1;

    // Accept path gated on ngram_last_step: feeds ONLY ngram_state, never io_adapt_state!
    if (ngram_last_step) {
        ng_st.on_verified(static_cast<int32_t>(ng_out.size()));
        ng_st.on_accept(ng_cfg, static_cast<int32_t>(ng_out.size()));
        ngram_last_step = 0;
    } else {
        CHECK(false);
    }
    CHECK(io_st.stats.n_updates == snap_updates);
    CHECK(io_st.stats.n_plans   == snap_plans);
    CHECK(io_st.acc_samples     == snap_acc_cnt);
    CHECK(std::fabs(io_st.p_geo() - snap_p_geo) < 1e-6f);
    CHECK(std::fabs(io_st.t_draft_ms_ema - snap_draft_ms) < 1e-6f);
    CHECK(std::fabs(io_st.obs_comp_ms_ema[0] - snap_comp0) < 1e-6f);

    // Phase 3: N-gram miss -> neural draft (or k=0 periodic probe) resumes cleanly and updates io_adapt.
    ng_out.clear();
    const bool miss = ng_st.try_draft(ng_cfg, prompt, /*id_last=*/999, k_win_cap, ng_out, ng_ctx);
    CHECK(!miss && ng_out.empty());
    // Force a neural step at k=2 with high acceptance and confirm io_adapt resumes cleanly.
    common_speculative_io_adaptive_observation neural_obs{};
    neural_obs.k_verified      = 2;
    neural_obs.n_accepted      = 2;
    neural_obs.d_unique        = 432;
    neural_obs.d_miss          = 4;
    neural_obs.d_io_ms         = 1.5f;
    neural_obs.window_width    = 160;
    neural_obs.window_max_rows = 8;
    neural_obs.n_kv            = 8192;
    neural_obs.draft_ms        = 8.0f;
    neural_obs.step_ms         = 60.0f * 1.12f + 8.0f + 1.5f;
    io_st.observe(io_cfg, neural_obs, 6);
    CHECK(io_st.stats.n_updates == snap_updates + 1);
    CHECK(io_st.acc_samples     == snap_acc_cnt + 1);
    CHECK(io_st.p_geo() > snap_p_geo);
}

void test_dflash_pruned_pos_prob_and_observe_acceptance_only() {
    // 1. Verify common_speculative_adaptive_len_select() populates dec.pruned_pos_prob accurately
    //    when truncating k_planned -> k_selected (both marginal and cumulative probability inputs),
    //    and leaves it -1.0f when untruncated / disabled / bypassed / invalid.
    common_speculative_adaptive_len_config lcfg{};
    lcfg.enabled        = true;
    lcfg.min_draft      = 2;
    lcfg.p_surv_min     = 0.15f;
    lcfg.row_cost_ratio = 0.10f;
    lcfg.bypass_p_geo   = 0.80f;

    // Marginal probs: [0.90, 0.85, 0.18, 0.10, 0.10]
    // Cumulative surv: [0.90, 0.765, 0.1377 (< 0.15 -> truncated at k=2)]
    // First pruned position is index 2 with marginal prob = 0.18.
    const float marg_probs[5] = { 0.90f, 0.85f, 0.18f, 0.10f, 0.10f };
    const auto d_marg = common_speculative_adaptive_len_select(
            lcfg, marg_probs, 5, 5, /*probs_are_cumulative=*/false, /*obs_p_geo=*/0.60f);
    CHECK(d_marg.truncated);
    CHECK(d_marg.k_selected == 2);
    CHECK_MSG(std::fabs(d_marg.pruned_pos_prob - 0.18f) < 1e-5f,
              "Expected pruned_pos_prob == 0.18, got " + std::to_string(d_marg.pruned_pos_prob));

    // Cumulative input matching the exact same distribution: surv[2]/surv[1] = 0.1377/0.765 = 0.18.
    const float cum_probs[5] = { 0.90f, 0.765f, 0.1377f, 0.01377f, 0.001377f };
    const auto d_cum = common_speculative_adaptive_len_select(
            lcfg, cum_probs, 5, 5, /*probs_are_cumulative=*/true, /*obs_p_geo=*/0.60f);
    CHECK(d_cum.truncated && d_cum.k_selected == 2);
    CHECK_MSG(std::fabs(d_cum.pruned_pos_prob - 0.18f) < 1e-4f,
              "Expected cumulative pruned_pos_prob ~0.18, got " + std::to_string(d_cum.pruned_pos_prob));

    // Untruncated high-confidence chain -> pruned_pos_prob stays -1.0f.
    const float hi_probs[5] = { 0.95f, 0.94f, 0.93f, 0.92f, 0.91f };
    const auto d_full = common_speculative_adaptive_len_select(lcfg, hi_probs, 5, 5, false, 0.60f);
    CHECK(!d_full.truncated && d_full.k_selected == 5);
    CHECK(d_full.pruned_pos_prob < 0.0f);

    // 2. Mirror draft-dflash's !io_step_active (non-MoE / n_seq > 1) loop:
    //    observe_acceptance_only(k_ver, n_acc, k_planned, pruned_pos_prob) keeps p_geo() live
    //    and injects the exact pruned_pos_prob at slot k_ver (preventing survivor bias).
    common_speculative_io_adaptive_state st_non_moe{};
    st_non_moe.reset();
    // 5 pruned steps (k_planned=5 -> k_ver=2, all 2 accepted, pruned_pos_prob=0.18):
    // Without pruned_pos_prob, p_geo would be 1.00 (survivor bias -> spurious bypass_p_geo!);
    // with pruned_pos_prob=0.18, eff_succ=2.18 / eff_trials=3 -> p_geo ~ 0.727 < 0.80.
    for (int s = 0; s < 5; ++s) {
        st_non_moe.observe_acceptance_only(/*k_ver=*/d_marg.k_selected, /*n_acc=*/2,
                                           /*k_planned=*/5, d_marg.pruned_pos_prob);
    }
    CHECK(st_non_moe.acc_samples == 5u);
    CHECK_MSG(st_non_moe.p_geo() < lcfg.bypass_p_geo && st_non_moe.p_geo() > 0.65f,
              "Expected pruned_pos_prob=0.18 to keep p_geo ~0.727 < 0.80, got " +
              std::to_string(st_non_moe.p_geo()));
    CHECK(st_non_moe.p_pos_den[2] > 0.0f);
    const float p_slot2 = st_non_moe.p_pos_num[2] / st_non_moe.p_pos_den[2];
    CHECK_MSG(std::fabs(p_slot2 - 0.18f) < 1e-4f,
              "Expected slot 2 conditional prob == 0.18, got " + std::to_string(p_slot2));

    // When acceptance genuinely climbs to 5/5 unpruned, observe_acceptance_only() drives
    // p_geo() >= bypass_p_geo (0.80), symmetrically engaging LLAMA_SPEC_PRUNE_BYPASS_P_GEO!
    for (int s = 0; s < 10; ++s) {
        st_non_moe.observe_acceptance_only(/*k_ver=*/5, /*n_acc=*/5, /*k_planned=*/5, -1.0f);
    }
    CHECK(st_non_moe.p_geo() >= lcfg.bypass_p_geo);
    const auto d_bypass = common_speculative_adaptive_len_select(
            lcfg, marg_probs, 5, 5, /*probs_are_cumulative=*/false, st_non_moe.p_geo());
    CHECK_MSG(!d_bypass.truncated && d_bypass.k_selected == 5 && d_bypass.pruned_pos_prob < 0.0f,
              "Expected observe_acceptance_only p_geo >= 0.80 to trigger bypass_p_geo cleanly");

    // 3. Mirror draft-dflash's io_step_active path: passing obs.pruned_pos_prob = dec.pruned_pos_prob
    //    uses 0.18 instead of 0.20 fallback and does not poison obs_comp_ms_ema[k_ver].
    common_speculative_io_adaptive_config io_cfg{};
    common_speculative_io_adaptive_state  st_moe{};
    st_moe.reset();
    common_speculative_io_adaptive_observation obs{};
    obs.k_verified      = d_marg.k_selected;
    obs.n_accepted      = d_marg.k_selected;
    obs.k_planned       = 5;
    obs.pruned_pos_prob = d_marg.pruned_pos_prob;
    obs.d_unique        = 432;
    obs.d_miss          = 10;
    obs.d_io_ms         = 4.0f;
    obs.draft_ms        = 12.0f;
    obs.step_ms         = 95.0f;
    obs.window_width    = 160;
    obs.window_max_rows = 8;
    obs.n_kv            = 1024;
    st_moe.observe(io_cfg, obs, 5);
    CHECK(st_moe.obs_comp_cnt[2] == 0u);
    CHECK(st_moe.p_pos_den[2] > 0.0f);
    CHECK(std::fabs((st_moe.p_pos_num[2] / st_moe.p_pos_den[2]) - 0.18f) < 1e-4f);
}

// N-gram matching was gated differently in the two implementations before the tracker was shared.
static void test_ngram_window_per_draft_family() {
    common_speculative_io_adaptive_config cfg{};
    cfg.enabled = cfg.win_cap_enabled = true;
    llama_moe_io_telemetry snap{};
    snap.window_width = 32;
    snap.window_max_rows = 4;

    auto cap = [&](common_speculative_type type, uint32_t n_seq, bool have_telemetry) {
        common_speculative_io_tracker tracker;
        tracker.init(n_seq);
        common_speculative_ngram_context ctx{};
        int32_t k = -1;
        tracker.populate_ngram_ctx(cfg, snap, have_telemetry, type, n_seq - 1, 6, ctx, k);
        return k;
    };
    for (auto type : {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
                      COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE}) {
        CHECK(cap(type, 1, false) == 6);
        CHECK(cap(type, 1, true) == 3);
        CHECK(cap(type, 2, false) == 6);
        CHECK(cap(type, 2, true) == (type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE ? 3 : 6));
        cfg.enabled = false;
        CHECK(cap(type, 1, true) == 6);
        CHECK(cap(type, 2, true) == 6);
        cfg.enabled = true;
    }
}

// A pending k=0 sample must describe exactly one committed target token. Omni duplex skips
// draft() on chunk step 0 (and when n_draft_req == 0); the server can skip drafting too. The
// next settle must not charge the inter-chunk wait / prefill misses to the k=0 cost model.
static void test_zero_step_settle_requires_one_token() {
    common_speculative_io_adaptive_config cfg{};
    cfg.enabled = true;

    auto arm = [](common_speculative_io_tracker & tr, int64_t age_us, bool det) {
        tr.zero_step_active[0]   = 1;
        tr.step_deterministic[0] = det ? 1 : 0;
        tr.step_start_us[0]      = ggml_time_us() - age_us;
        tr.step_snap[0]          = llama_moe_io_telemetry{};
        tr.step_caller_cap[0]    = 5;
        tr.step_n_kv[0]          = 4096;
    };
    llama_moe_io_telemetry gap{};   // chunk boundary: ~1.2 s, prefill misses, I/O wait
    gap.total_unique  = 3000;
    gap.total_miss    = 2400;
    gap.total_wait_ns = 600000000;
    gap.window_width  = 192;
    gap.window_max_rows = 8;
    llama_moe_io_telemetry one = gap; // genuine k=0 decode: ~69 ms, warm window
    one.total_unique  = 100;
    one.total_miss    = 2;
    one.total_wait_ns = 1000000;

    // Stale: position moved by 66 (prefill + step 0) -> discarded, flag cleared.
    {
        common_speculative_io_tracker tr;
        tr.init(1, 256);
        arm(tr, 1200000, false);
        tr.settle_zero_step(cfg, gap, 0, false, 4162);
        CHECK(tr.zero_step_active[0] == 0);
        CHECK(tr.state[0].stats.n_updates == 0u);
        CHECK(tr.state[0].obs_comp_cnt[0] == 0u);
    }
    // Skipped draft step: two tokens committed -> discarded.
    {
        common_speculative_io_tracker tr;
        tr.init(1, 256);
        arm(tr, 140000, false);
        tr.settle_zero_step(cfg, one, 0, false, 4098);
        CHECK(tr.state[0].stats.n_updates == 0u);
    }
    // Warm k=0 cost estimate must survive a chunk boundary untouched.
    {
        common_speculative_io_tracker tr;
        tr.init(1, 256);
        arm(tr, 69000, false);
        tr.settle_zero_step(cfg, one, 0, false, 4097);
        const float warm = tr.state[0].obs_comp_ms_ema[0];
        const float miss1 = tr.state[0].miss1_ema;
        CHECK(tr.state[0].obs_comp_cnt[0] == 1u);
        arm(tr, 1200000, false);
        tr.settle_zero_step(cfg, gap, 0, false, 4162);
        CHECK(tr.state[0].obs_comp_cnt[0] == 1u);
        CHECK(tr.state[0].obs_comp_ms_ema[0] == warm);
        CHECK(tr.state[0].miss1_ema == miss1);
    }
    // Genuine consecutive k=0 step -> recorded exactly as before.
    {
        common_speculative_io_tracker tr;
        tr.init(1, 256);
        arm(tr, 69000, false);
        tr.settle_zero_step(cfg, one, 0, false, 4097);
        CHECK(tr.state[0].stats.n_updates == 1u);
        CHECK(tr.state[0].obs_comp_cnt[0] == 1u);
        CHECK(tr.state[0].obs_comp_ms_ema[0] > 50.0f && tr.state[0].obs_comp_ms_ema[0] < 200.0f);
    }
    // Callers that pass no position keep the previous behavior.
    {
        common_speculative_io_tracker tr;
        tr.init(1, 256);
        arm(tr, 69000, false);
        tr.settle_zero_step(cfg, one, 0, false);
        CHECK(tr.state[0].stats.n_updates == 1u);
    }
    // Deterministic mode never reads wall-clock and is unchanged (still settles).
    {
        common_speculative_io_tracker tr;
        tr.init(1, 256);
        arm(tr, 1200000, true);
        tr.settle_zero_step(cfg, gap, 0, true, 4162);
        CHECK(tr.state[0].stats.n_updates == 1u);
        CHECK(tr.state[0].obs_comp_cnt[0] == 0u);
    }
}

void test_deterministic_mode_ignores_wall_clock_and_moe_cache_jitter() {
    // Regression test for VLM/text greedy determinism across repeats:
    // Repeated identical greedy/seeded requests see wildly different wall-clock latency
    // (cold HTP graph compile vs warm cache, thermal throttling) and MoE slot-cache
    // hit rates (cold r1 vs warm r2/r3). With obs.deterministic = true (default AUTO mode),
    // plan_k() must produce the exact same step-by-step verify depth k across all repeats
    // while using a deterministic static residency prior (window_width / n_expert) so low-W
    // MoE never falsely triggers high_hit_bypass and high-W / dense retains full k_max.
    common_speculative_io_adaptive_config cfg{};
    const int32_t acc_pattern[] = { 1, 2, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1 };

    auto run_repeat = [&](int32_t W, int32_t n_expert, int32_t caller_k,
                          float miss1, float t_miss, float t_base, float hit_hint,
                          float step0_spike_ms, common_speculative_io_adaptive_state & out_st) {
        out_st.reset();
        std::vector<int32_t> ks;
        for (int step = 0; step < 30; ++step) {
            const int32_t k = out_st.plan_k(cfg, caller_k, W, /*max_rows=*/8);
            ks.push_back(k);
            const int32_t a = std::min(k, acc_pattern[step % 12]);
            auto obs = make_step_obs(k, a, miss1, t_miss, t_base, hit_hint, W, 8);
            if (step == 0) {
                obs.step_ms += step0_spike_ms;
                obs.draft_ms = 90.0f;
            }
            obs.n_kv          = 293 + step * 2;
            obs.n_expert      = n_expert;
            obs.deterministic = true;
            out_st.observe(cfg, obs, caller_k);
        }
        CHECK(out_st.obs_comp_cnt[0] == 0u && out_st.obs_comp_cnt[3] == 0u && out_st.obs_comp_cnt[4] == 0u);
        CHECK(out_st.t_draft_cnt == 0u);
        return ks;
    };

    // 1. Low-residency MoE (W=48/256 and W=64/256, p_geo ~ 0.50-0.60, caller_k=6):
    //    - 3 repeats with extreme latency/miss jitter produce bit-identical k trajectories.
    //    - high_hit_bypass MUST NOT trigger (n_high_hit_keeps == 0).
    //    - Steady-state k stays conservatively bounded (<= 2, no inflation to k=5..6).
    for (int32_t W : { 48, 64 }) {
        common_speculative_io_adaptive_state s1{}, s2{}, s3{};
        const auto r1 = run_repeat(W, 256, 6, /*miss1=*/65.0f, /*t_miss=*/0.75f, /*t_base=*/115.0f, /*hit=*/0.74f, /*spike=*/240.0f, s1);
        const auto r2 = run_repeat(W, 256, 6, /*miss1=*/20.0f, /*t_miss=*/0.18f, /*t_base=*/82.0f,  /*hit=*/0.95f, /*spike=*/0.0f,   s2);
        const auto r3 = run_repeat(W, 256, 6, /*miss1=*/6.0f,  /*t_miss=*/0.12f, /*t_base=*/140.0f, /*hit=*/0.98f, /*spike=*/90.0f,  s3);
        CHECK_MSG(r1 == r2, "Deterministic repeat r1 and r2 must produce identical k trajectories for W=" + std::to_string(W));
        CHECK_MSG(r2 == r3, "Deterministic repeat r2 and r3 must produce identical k trajectories for W=" + std::to_string(W));
        CHECK_MSG(s1.stats.n_high_hit_keeps == 0u,
                  "Low-residency det_mode (W=" + std::to_string(W) + "/256) must NOT trigger high_hit_bypass");
        CHECK_MSG(s1.miss1_ema > 30.0f && s1.miss_rate_ema > 0.10f,
                  "Low-residency det_mode must apply deterministic static miss prior");
        CHECK_MSG(r1.back() <= 2,
                  "Low-residency det_mode (W=" + std::to_string(W) + "/256, p_geo~0.55) must keep k conservatively bounded (<=2), got k=" +
                  std::to_string(r1.back()));
    }

    // 2. High-residency MoE (W=192/256, W=256/256) and non-MoE (n_expert=0):
    //    With healthy acceptance (p_geo >= 0.72), det_mode holds full k_max=6.
    for (int tc = 0; tc < 3; ++tc) {
        const int32_t W        = (tc == 0) ? 192 : ((tc == 1) ? 256 : 0);
        const int32_t n_expert = (tc < 2)  ? 256 : 0;
        common_speculative_io_adaptive_state st{};
        st.reset();
        int32_t k_last = 0;
        for (int step = 0; step < 20; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/6, W, /*max_rows=*/8);
            auto obs = make_step_obs(k, std::min<int32_t>(k, (step % 3 == 0) ? 4 : 5),
                                     /*miss1=*/18.0f, /*t_miss=*/0.40f, /*t_base=*/90.0f, /*hit=*/0.88f, W, 8);
            obs.n_expert      = n_expert;
            obs.window_ratio  = (n_expert > 0) ? (static_cast<float>(W) / static_cast<float>(n_expert)) : -1.0f;
            obs.deterministic = true;
            st.observe(cfg, obs, 6);
            k_last = k;
        }
        CHECK_MSG(k_last == 6, "High-residency/non-MoE det_mode must allow full k_max=6, got k=" + std::to_string(k_last));
        CHECK_MSG(st.stats.n_high_hit_keeps > 0u,
                  "High-residency/non-MoE det_mode with healthy p_geo must engage high_hit_bypass");
    }

    // 3. Hard physical window_max_rows - 1 safety cap must remain enforced in deterministic mode.
    {
        common_speculative_io_adaptive_state st{};
        st.reset();
        CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/32, /*max_rows=*/4) == 3);
        auto obs = make_step_obs(3, 2, 40.0f, 0.7f, 90.0f, 0.80f, 32, 4);
        obs.n_expert      = 256;
        obs.deterministic = true;
        st.observe(cfg, obs, 6);
        CHECK(st.plan_k(cfg, /*caller=*/6, /*W=*/32, /*max_rows=*/4) <= 3);
    }

    // 4. Long-context (n_kv >= 4096) low-acceptance contraction still works deterministically.
    {
        common_speculative_io_adaptive_state st{};
        st.reset();
        int32_t k_last = 4;
        for (int step = 0; step < 20; ++step) {
            const int32_t k = st.plan_k(cfg, /*caller=*/4, /*W=*/64, /*max_rows=*/8);
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = k;
            obs.n_accepted      = 0;
            obs.window_width    = 64;
            obs.window_max_rows = 8;
            obs.n_expert        = 256;
            obs.n_kv            = 8192;
            obs.deterministic   = true;
            st.observe(cfg, obs, 4);
            k_last = k;
        }
        CHECK_MSG(k_last <= 1, "Long-ctx zero-acceptance must still contract deterministically, got k=" + std::to_string(k_last));
    }

    // 5. Explicit LLAMA_SPEC_DEPTH_MODE=io overrides obs.deterministic so telemetry A/B remains reachable.
    {
        common_speculative_io_adaptive_config io_explicit{};
        io_explicit.depth_mode          = COMMON_SPEC_DEPTH_MODE_IO;
        io_explicit.depth_mode_explicit = true;
        common_speculative_io_adaptive_state st{};
        st.reset();
        auto obs = make_step_obs(3, 1, 25.0f, 0.60f, 80.0f, 0.88f, 64, 8);
        obs.n_expert      = 256;
        obs.deterministic = true;
        st.observe(io_explicit, obs, 4);
        CHECK(st.miss1_ema > 0.0f);
        CHECK(st.obs_comp_cnt[3] == 1u);
    }

    // 6. DSpine2 deterministic static residency gate: low-W (<0.39, e.g. W<=96/256) engages
    //    AUTO cutoff; W>=100/256 (e.g. W=108, W=128, W=192) and non-MoE bypass cleanly.
    {
        common_speculative_dspine_conf_config ccfg{}; // AUTO, low_residency_ratio=0.39
        common_speculative_dspine_conf_gate_state gate{};
        CHECK(gate.set_deterministic_residency(ccfg, 0.0f));
        CHECK(gate.should_apply(ccfg));
        CHECK(gate.set_deterministic_residency(ccfg, 48.0f / 256.0f));
        CHECK(gate.should_apply(ccfg));
        CHECK(gate.set_deterministic_residency(ccfg, 64.0f / 256.0f));
        CHECK(gate.should_apply(ccfg));
        CHECK(gate.set_deterministic_residency(ccfg, 96.0f / 256.0f));
        CHECK(gate.should_apply(ccfg));
        CHECK(!gate.set_deterministic_residency(ccfg, 108.0f / 256.0f));
        CHECK(!gate.should_apply(ccfg));
        CHECK(!gate.set_deterministic_residency(ccfg, 128.0f / 256.0f));
        CHECK(!gate.should_apply(ccfg));
        CHECK(!gate.set_deterministic_residency(ccfg, 192.0f / 256.0f));
        CHECK(!gate.should_apply(ccfg));
        CHECK(!gate.set_deterministic_residency(ccfg, -1.0f));
        CHECK(!gate.should_apply(ccfg));

        // Live high hit rate (>= 0.94) always bypasses even when static window_ratio < 0.39.
        gate.reset();
        CHECK(gate.update_hit_rate(ccfg, 0.88f, /*n_updates=*/1, /*window_ratio=*/96.0f / 256.0f));
        CHECK(gate.should_apply(ccfg));
        CHECK(!gate.update_hit_rate(ccfg, 0.95f, /*n_updates=*/2, /*window_ratio=*/96.0f / 256.0f));
        CHECK(!gate.should_apply(ccfg));
    }

    // 7. Regression for v0.5.13 det_mode static prior & DFlashSpine 0.11f overhead:
    //    W=100, W=108, W=128 must predict realistic >=95.8% hit rate and enable high_hit_bypass
    //    (holding full k=6 under healthy acceptance instead of crushing to k=2), while
    //    DFlashSpine at >=4K context with moderate prose acceptance must not collapse to k=0.
    for (int32_t W : { 100, 108, 128 }) {
        common_speculative_io_adaptive_config dcfg{};
        dcfg.draft_overhead_frac = 0.11f;
        common_speculative_io_adaptive_state st{};
        st.reset();
        int32_t k_last = 0;
        for (int step = 0; step < 20; ++step) {
            const int32_t k = st.plan_k(dcfg, /*caller=*/6, W, /*max_rows=*/8);
            auto obs = make_step_obs(k, std::min<int32_t>(k, (step % 3 == 0) ? 4 : 5),
                                     /*miss1=*/10.0f, /*t_miss=*/0.50f, /*t_base=*/65.0f, /*hit=*/0.97f, W, 8);
            obs.n_expert      = 256;
            obs.deterministic = true;
            st.observe(dcfg, obs, 6);
            k_last = k;
        }
        CHECK_MSG(1.0f - st.miss_rate_ema >= 0.955f,
                  "Calibrated det_mode prior at W=" + std::to_string(W) +
                  " must predict >=95.5% hit rate, got " + std::to_string(1.0f - st.miss_rate_ema));
        CHECK_MSG(st.stats.n_high_hit_keeps > 0u && k_last == 6,
                  "Calibrated det_mode at W=" + std::to_string(W) +
                  " must engage high_hit_bypass and keep k=6, got k=" + std::to_string(k_last));
    }
    {
        common_speculative_io_adaptive_config dcfg{};
        dcfg.draft_overhead_frac = 0.11f;
        common_speculative_io_adaptive_state st{};
        st.reset();
        int32_t zero_steps = 0;
        int32_t k_last = 6;
        for (int step = 0; step < 24; ++step) {
            const int32_t k = st.plan_k(dcfg, /*caller=*/6, /*W=*/128, /*max_rows=*/8);
            if (k == 0) {
                ++zero_steps;
            }
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = k;
            obs.n_accepted      = std::min<int32_t>(k, (step % 2 == 0) ? 1 : 2); // p_geo ~ 0.60
            obs.window_width    = 128;
            obs.window_max_rows = 8;
            obs.n_expert        = 256;
            obs.n_kv            = 4096 + step * 2;
            obs.deterministic   = true;
            st.observe(dcfg, obs, 6);
            k_last = k;
        }
        CHECK_MSG(zero_steps == 0 && k_last >= 2,
                  "DFlashSpine (draft_overhead_frac=0.11) at 4K moderate prose must not collapse to k=0/1 (zeros=" +
                  std::to_string(zero_steps) + " k_last=" + std::to_string(k_last) + ")");
    }
}

void test_cold_step0_compute_outlier_does_not_trigger_blackout() {
    // Interactive mode (obs.deterministic = false): even when MoE miss rate is moderate
    // (mr = 0.15 <= 0.35), a one-time cold step-0 HTP graph-compile compute/draft spike
    // must NOT poison obs_comp_ms_ema[k] or t_draft_ms_ema and trigger false k=0 blackouts.
    common_speculative_io_adaptive_config cfg{};
    common_speculative_io_adaptive_state  st{};
    st.reset();

    const int32_t acc_seq[] = { 2, 2, 1, 2, 3, 2, 1, 2 };
    int32_t zero_steps = 0;
    for (int step = 0; step < 24; ++step) {
        const int32_t k = st.plan_k(cfg, /*caller=*/4, /*W=*/160, /*max_rows=*/8);
        if (k == 0) {
            ++zero_steps;
        }
        common_speculative_io_adaptive_observation obs{};
        obs.k_verified      = k;
        obs.n_accepted      = std::min(k, acc_seq[step % 8]);
        obs.window_width    = 160;
        obs.window_max_rows = 8;
        obs.n_expert        = 256;
        obs.n_kv            = 320 + step * 2;
        obs.d_unique        = 400;
        obs.d_miss          = (step == 0) ? 60 : 12; // mr=0.15 <= 0.35 on step 0!
        obs.d_io_ms         = static_cast<float>(obs.d_miss) * 0.35f;
        if (step == 0) {
            // Cold HTP decode + draft graph compilation outlier on step 0
            obs.draft_ms = 85.0f;
            obs.step_ms  = 360.0f + obs.d_io_ms;
        } else {
            obs.draft_ms = 9.0f;
            obs.step_ms  = 75.0f * (1.0f + 0.05f * static_cast<float>(k)) + obs.draft_ms + obs.d_io_ms;
        }
        st.observe(cfg, obs, 4);
        if (step == 0) {
            CHECK_MSG(st.obs_comp_cnt[4] == 0u,
                      "Step-0 cold HTP compute outlier must not anchor obs_comp_ms_ema[4]");
            CHECK_MSG(st.t_draft_cnt == 0u,
                      "Step-0 cold HTP draft outlier must not anchor t_draft_ms_ema");
        }
    }
    CHECK_MSG(zero_steps == 0,
              "Cold step-0 compute outlier must not cause k=0 blackouts in interactive mode, got " +
              std::to_string(zero_steps));
    CHECK_MSG(st.t_draft_cnt > 0u && st.t_draft_ms_ema < 15.0f,
              "Warm t_draft_ms_ema should reflect ~9ms (not step-0 85ms), got " +
              std::to_string(st.t_draft_ms_ema));
    CHECK_MSG(st.obs_comp_ms_ema[4] < 130.0f,
              "Warm obs_comp_ms_ema[4] should reflect ~100ms (not step-0 360ms), got " +
              std::to_string(st.obs_comp_ms_ema[4]));
}

} // namespace

int main() {
    test_ngram_window_per_draft_family();
    test_zero_step_settle_requires_one_token();
    test_window_max_rows_hard_cap();
    test_low_w_prose_contracts_to_1();
    test_low_w_code_preserves_depth();
    test_regime_switch_prose_to_code_and_back();
    test_high_w_zero_regression();
    test_p04_no_mid_high_win_keep_bypass();
    test_p11_pruned_step_no_survivor_bias_or_comp_poisoning();
    test_p16_observe_acceptance_only_multi_seq();
    test_inner_outer_coupled_row_cost_and_utility_mode();
    test_long_ctx_sparse_qsa_high_al_vs_low_al();
    test_high_hit_low_acceptance_contracts();
    test_high_hit_16k_attention_contracts_to_zero_and_recovers();
    test_io_adaptive_p_min_low_pruning();
    test_hysteresis_and_sanitization();
    test_non_monotonic_kernel_valley_escape();
    test_min_draft_zero_periodic_probe_recovery();
    test_cold_step0_no_poisoning_and_header_to_table_recovery();
    test_asymmetric_expansion_hysteresis_recovery();
    test_persistently_cold_low_ram_initializes_on_step1();
    test_verify_row_cost_frac_estimator();
    test_cheap_draft_2k_no_premature_k0_lockin();
    test_k_ge_2_contracts_smoothly_under_k0_blackout_hysteresis();
    test_env_parsing_and_c_api_null_safety();
    test_dspine_conf_hit_rate_gate_high_vs_low_hit();
    test_dspine_conf_hit_rate_gate_hysteresis_no_chatter();
    test_dspine_conf_hit_rate_gate_explicit_overrides();
    test_dspine_conf_hit_rate_gate_non_moe_and_sanitization();
    test_dspine_conf_hit_rate_gate_cold_start_warmup();
    test_dspine_ngram_io_adapt_shield_and_k0_rescue();
    test_dflash_pruned_pos_prob_and_observe_acceptance_only();
    test_deterministic_mode_ignores_wall_clock_and_moe_cache_jitter();
    test_cold_step0_compute_outlier_does_not_trigger_blackout();

    std::printf("test-spec-io-adaptive: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
