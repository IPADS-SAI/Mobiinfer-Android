// Dedicated host unit tests for single-point server runtime config parsing,
// thermal guard delegation, Q4 probe settings, invalid-value fallbacks,
// dynamic re-read isolation (ScopedEnv), and deterministic [server-cfg] summaries.

#include "server-runtime-config.h"
#include "server-thermal-guard.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond) do { \
    if (cond) { \
        ++g_passed; \
    } else { \
        ++g_failed; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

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
};

using env_map = std::unordered_map<std::string, std::string>;

server_runtime_config::env_lookup_fn make_lookup(const env_map & m) {
    return [&m](const char * name) -> const char * {
        if (!name) {
            return nullptr;
        }
        auto it = m.find(name);
        return it == m.end() ? nullptr : it->second.c_str();
    };
}

void test_defaults_and_empty_summary() {
    const env_map empty;
    const auto cfg = server_runtime_config::from_lookup(make_lookup(empty));

    CHECK(cfg.trace == 0);
    CHECK(cfg.slots_debug == 0);
    CHECK(!cfg.spec_probe);
    CHECK(!cfg.profile_target);
    CHECK(!cfg.q4_greedy_argmax);
    CHECK(!cfg.q4_rs_rows_probe);
    CHECK(!cfg.q4_rs_replacement_step);
    CHECK(cfg.draft_max_ctx == 32768u);
    CHECK(!cfg.media_embd_batch);
    CHECK(!cfg.mmproj_unload_after_encode);
    CHECK(cfg.moe_prefill_warm_rows == 0);
    CHECK(cfg.decode_checkpoint_step == 0);
    CHECK(cfg.moe_shrunk_draft_pmin == 0.0f);
    CHECK(cfg.moe_shrunk_draft_nmax == 0);
    CHECK(cfg.dflash_swa_skip);
    CHECK(!cfg.moe_auto_window);
    CHECK(!cfg.moe_dynamic_window);
    CHECK(cfg.moe_auto_low_mb == 2000);
    CHECK(cfg.moe_auto_high_mb == 3500);
    CHECK(cfg.moe_auto_need_mb == 5400);
    CHECK(cfg.moe_auto_cooldown_ms == 5000);
    CHECK(cfg.moe_auto_check_ms == 500);
    CHECK(cfg.moe_auto_target == 0);
    CHECK(cfg.thermal_guard_enabled == server_runtime_config::k_default_thermal_guard_enabled);
    CHECK(cfg.thermal_guard_min_tokens == 8192);
    CHECK(cfg.thermal_guard_poll_ms == 2000);
    CHECK(!cfg.q4_probe);
    CHECK(cfg.q4_probe_cases.empty());
    CHECK(cfg.q4_probe_refs.empty());
    CHECK(cfg.q4_probe_max_cases == 0);
    CHECK(cfg.q4_probe_repeat);
    CHECK(cfg.q4_apk_sha256_or_na() == "n/a");
    CHECK(cfg.q4_model_sha256_or_na() == "n/a");
    CHECK(cfg.format_summary().empty());
}

void test_valid_overrides_and_clamping() {
    const env_map env = {
        {"LLAMA_TRACE", "2"},
        {"LLAMA_SERVER_SLOTS_DEBUG", "3"},
        {"LLAMA_SPEC_PROBE", "1"},
        {"LLAMA_PROFILE_TARGET", "1"},
        {"LLAMA_Q4_GREEDY_ARGMAX", "1"},
        {"LLAMA_Q4_RS_ROWS", "1"},
        {"LLAMA_Q4_RS_REPLACEMENT_STEP", "1"},
        {"LLAMA_DRAFT_MAX_CTX", "65536"},
        {"MB_MEDIA_EMBD_BATCH", "1"},
        {"MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1"},
        {"LLAMA_MOE_PREFILL_WARM_ROWS", "512"},
        {"LLAMA_SERVER_DECODE_CHECKPOINT_STEP", "4"},
        {"LLAMA_MOE_SHRUNK_DRAFT_PMIN", "0.75"},
        {"LLAMA_MOE_SHRUNK_DRAFT_NMAX", "3"},
        {"LLAMA_DFLASH_SWA_SKIP", "0"},
        {"LLAMA_MOE_AUTO_WINDOW", "1"},
        {"LLAMA_MOE_DYNAMIC_WINDOW", "1"},
        {"LLAMA_MOE_AUTO_LOW_MB", "1500"},
        {"LLAMA_MOE_AUTO_HIGH_MB", "3000"},
        {"LLAMA_MOE_AUTO_NEED_MB", "4200"},
        {"LLAMA_MOE_AUTO_COOLDOWN_MS", "20"},
        {"LLAMA_MOE_AUTO_CHECK_MS", "10"},
        {"LLAMA_MOE_AUTO_TARGET", "64"},
        {"LLAMA_THERMAL_GUARD", "true"},
        {"LLAMA_THERMAL_GUARD_MIN_TOKENS", "16384"},
        {"LLAMA_THERMAL_GUARD_POLL_MS", "999999"},
        {"LLAMA_Q4_PROBE", "1"},
        {"LLAMA_Q4_PROBE_CASES", "smoke"},
        {"LLAMA_Q4_PROBE_REFS", "1,L"},
        {"LLAMA_Q4_PROBE_MAX_CASES", "5"},
        {"LLAMA_Q4_PROBE_REPEAT", "0"},
        {"LLAMA_Q4_APK_SHA256", "abc123"},
        {"LLAMA_Q4_MODEL_SHA256", "def456"},
    };
    const auto cfg = server_runtime_config::from_lookup(make_lookup(env));

    CHECK(cfg.trace == 2);
    CHECK(cfg.slots_debug == 3);
    CHECK(cfg.spec_probe);
    CHECK(cfg.profile_target);
    CHECK(cfg.q4_greedy_argmax);
    CHECK(cfg.q4_rs_rows_probe);
    CHECK(cfg.q4_rs_replacement_step);
    CHECK(cfg.draft_max_ctx == 65536u);
    CHECK(cfg.media_embd_batch);
    CHECK(cfg.mmproj_unload_after_encode);
    CHECK(cfg.moe_prefill_warm_rows == 512);   // within [0, 1024]
    CHECK(cfg.decode_checkpoint_step == 8);    // clamped up from 4 -> 8
    CHECK(std::fabs(cfg.moe_shrunk_draft_pmin - 0.75f) < 1e-6f);
    CHECK(cfg.moe_shrunk_draft_nmax == 3);
    CHECK(!cfg.dflash_swa_skip);
    CHECK(cfg.moe_auto_window);
    CHECK(cfg.moe_dynamic_window);
    CHECK(cfg.moe_auto_low_mb == 1500);
    CHECK(cfg.moe_auto_high_mb == 3000);
    CHECK(cfg.moe_auto_need_mb == 4200);
    CHECK(cfg.moe_auto_cooldown_ms == 100);    // floor 100 ms
    CHECK(cfg.moe_auto_check_ms == 50);        // floor 50 ms
    CHECK(cfg.moe_auto_target == 64);
    CHECK(cfg.thermal_guard_enabled);
    CHECK(cfg.thermal_guard_min_tokens == 16384);
    CHECK(cfg.thermal_guard_poll_ms == 60000); // cap 60000 ms
    CHECK(cfg.q4_probe);
    CHECK(cfg.q4_probe_cases == "smoke");
    CHECK(cfg.q4_probe_refs == "1,L");
    CHECK(cfg.q4_probe_max_cases == 5);
    CHECK(!cfg.q4_probe_repeat);
    CHECK(cfg.q4_apk_sha256_or_na() == "abc123");
    CHECK(cfg.q4_model_sha256_or_na() == "def456");

    // Thermal guard delegation parity
    const auto tg = server_thermal_guard_config::from_lookup(make_lookup(env));
    CHECK(tg.enabled == cfg.thermal_guard_enabled);
    CHECK(tg.min_prompt_tokens == 16384);
    CHECK(tg.poll_interval_ms == 60000);

    // Deterministic [server-cfg] summary formatting
    const std::string s1 = cfg.format_summary();
    const std::string s2 = cfg.format_summary();
    CHECK(!s1.empty());
    CHECK(s1 == s2);
    CHECK(s1.find("trace=2") != std::string::npos);
    CHECK(s1.find("slots_debug=3") != std::string::npos);
    CHECK(s1.find("spec_probe=1") != std::string::npos);
    CHECK(s1.find("profile_target=1") != std::string::npos);
    CHECK(s1.find("q4_greedy_argmax=1") != std::string::npos);
    CHECK(s1.find("draft_max_ctx=65536") != std::string::npos);
    CHECK(s1.find("media_embd_batch=1") != std::string::npos);
    CHECK(s1.find("mmproj_unload_after_encode=1") != std::string::npos);
    CHECK(s1.find("moe_prefill_warm_rows=512") != std::string::npos);
    CHECK(s1.find("decode_checkpoint_step=8") != std::string::npos);
    CHECK(s1.find("dflash_swa_skip=0") != std::string::npos);
    CHECK(s1.find("moe_auto_window=1") != std::string::npos);
    CHECK(s1.find("thermal_min_tokens=16384") != std::string::npos);
    CHECK(s1.find("thermal_poll_ms=60000") != std::string::npos);
    CHECK(s1.find("q4_probe=1") != std::string::npos);
    CHECK(s1.find("q4_probe_repeat=0") != std::string::npos);
}

void test_invalid_values_and_overflow_fallbacks() {
    const env_map bad = {
        {"LLAMA_TRACE", "not-an-int"},
        {"LLAMA_SERVER_SLOTS_DEBUG", "12abc"},
        {"LLAMA_PROFILE_TARGET", "2"},         // exact "1" required
        {"LLAMA_Q4_GREEDY_ARGMAX", "1trailing"},
        {"LLAMA_Q4_RS_ROWS", "0"},
        {"LLAMA_Q4_RS_REPLACEMENT_STEP", "2"}, // leading '1' required
        {"LLAMA_DRAFT_MAX_CTX", "-100"},
        {"LLAMA_MOE_PREFILL_WARM_ROWS", "-5"},
        {"LLAMA_SERVER_DECODE_CHECKPOINT_STEP", "999"},
        {"LLAMA_MOE_SHRUNK_DRAFT_PMIN", "1.5"},
        {"LLAMA_MOE_SHRUNK_DRAFT_NMAX", "-4"},
        {"LLAMA_MOE_AUTO_LOW_MB", "garbage"},
        {"LLAMA_THERMAL_GUARD", "maybe"},
        {"LLAMA_THERMAL_GUARD_MIN_TOKENS", "-1"},
        {"LLAMA_THERMAL_GUARD_POLL_MS", "xyz"},
        {"LLAMA_Q4_PROBE_MAX_CASES", "-2"},
    };
    const auto cfg = server_runtime_config::from_lookup(make_lookup(bad));

    CHECK(cfg.trace == 0);
    CHECK(cfg.slots_debug == 0);
    CHECK(!cfg.profile_target);
    CHECK(!cfg.q4_greedy_argmax);
    CHECK(!cfg.q4_rs_rows_probe);
    CHECK(!cfg.q4_rs_replacement_step);
    CHECK(cfg.draft_max_ctx == 32768u);
    CHECK(cfg.moe_prefill_warm_rows == 0);
    CHECK(cfg.decode_checkpoint_step == 256); // clamped down to 256
    CHECK(cfg.moe_shrunk_draft_pmin == 0.0f); // >1.0 rejected
    CHECK(cfg.moe_shrunk_draft_nmax == 0);    // negative rejected
    CHECK(cfg.moe_auto_low_mb == 2000);
    CHECK(cfg.thermal_guard_enabled == server_runtime_config::k_default_thermal_guard_enabled);
    CHECK(cfg.thermal_guard_min_tokens == 8192);
    CHECK(cfg.thermal_guard_poll_ms == 2000);
    CHECK(cfg.q4_probe_max_cases == 0);

    // Overflowing positive values clamp safely without wraparound.
    const env_map overflow = {
        {"LLAMA_THERMAL_GUARD_MIN_TOKENS", "9999999999999999999999"},
        {"LLAMA_THERMAL_GUARD_POLL_MS", "9999999999999999999999"},
        {"LLAMA_MOE_SHRUNK_DRAFT_PMIN", "nan"},
    };
    const auto cfg_ov = server_runtime_config::from_lookup(make_lookup(overflow));
    CHECK(cfg_ov.thermal_guard_min_tokens == (1 << 30));
    CHECK(cfg_ov.thermal_guard_poll_ms == 60000);
    CHECK(cfg_ov.moe_shrunk_draft_pmin == 0.0f);
}

void test_dynamic_reread_isolation_with_scoped_env() {
    // Verify from_env() has ZERO process-wide static cache: mutating env
    // variables between calls immediately reflects in fresh snapshots.
    {
        ScopedEnv e1("LLAMA_SPEC_PROBE", "0");
        ScopedEnv e2("MB_MEDIA_EMBD_BATCH", "0");
        ScopedEnv e2b("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "0");
        ScopedEnv e3("LLAMA_SERVER_DECODE_CHECKPOINT_STEP", "0");
        ScopedEnv e4("LLAMA_DFLASH_SWA_SKIP", "1");
        ScopedEnv e5("LLAMA_THERMAL_GUARD", "off");
        ScopedEnv e6("LLAMA_THERMAL_GUARD_MIN_TOKENS", "8192");

        const auto c0 = server_runtime_config::from_env();
        CHECK(!c0.spec_probe);
        CHECK(!c0.media_embd_batch);
        CHECK(!c0.mmproj_unload_after_encode);
        CHECK(c0.decode_checkpoint_step == 0);
        CHECK(c0.dflash_swa_skip);
        CHECK(!c0.thermal_guard_enabled);
        CHECK(c0.thermal_guard_min_tokens == 8192);
    }

    {
        ScopedEnv e1("LLAMA_SPEC_PROBE", "1");
        ScopedEnv e2("MB_MEDIA_EMBD_BATCH", "1");
        ScopedEnv e2b("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1");
        ScopedEnv e3("LLAMA_SERVER_DECODE_CHECKPOINT_STEP", "32");
        ScopedEnv e4("LLAMA_DFLASH_SWA_SKIP", "0");
        ScopedEnv e5("LLAMA_THERMAL_GUARD", "on");
        ScopedEnv e6("LLAMA_THERMAL_GUARD_MIN_TOKENS", "4096");

        const auto c1 = server_runtime_config::from_env();
        CHECK(c1.spec_probe);
        CHECK(c1.media_embd_batch);
        CHECK(c1.mmproj_unload_after_encode);
        CHECK(c1.decode_checkpoint_step == 32);
        CHECK(!c1.dflash_swa_skip);
        CHECK(c1.thermal_guard_enabled);
        CHECK(c1.thermal_guard_min_tokens == 4096);

        const auto tg1 = server_thermal_guard_config::from_env();
        CHECK(tg1.enabled);
        CHECK(tg1.min_prompt_tokens == 4096);
    }

    {
        ScopedEnv e1("LLAMA_SPEC_PROBE", nullptr);
        ScopedEnv e2("MB_MEDIA_EMBD_BATCH", nullptr);
        ScopedEnv e2b("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", nullptr);
        ScopedEnv e3("LLAMA_SERVER_DECODE_CHECKPOINT_STEP", nullptr);
        ScopedEnv e4("LLAMA_DFLASH_SWA_SKIP", nullptr);

        const auto c2 = server_runtime_config::from_env();
        CHECK(!c2.spec_probe);
        CHECK(!c2.media_embd_batch);
        CHECK(!c2.mmproj_unload_after_encode);
        CHECK(c2.decode_checkpoint_step == 0);
        CHECK(c2.dflash_swa_skip);
    }
}

} // namespace

int main() {
    test_defaults_and_empty_summary();
    test_valid_overrides_and_clamping();
    test_invalid_values_and_overflow_fallbacks();
    test_dynamic_reread_isolation_with_scoped_env();

    std::printf("test-server-runtime-config: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
