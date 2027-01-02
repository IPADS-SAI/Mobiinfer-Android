// Unit tests for centralized MoE environment variable parsing (src/llama-moe-env.{h,cpp}).
//
// Verifies:
//   - Unified parsing primitives (flag/int_clamped/dbl/str/present/nonempty/strict validators)
//   - Default configuration snapshot across all 4 sections
//   - Per-instance snapshot isolation (no stale process-level static cache)
//   - Strict validation errors & legacy compatibility checks
//   - Live test-injection hooks

#include "../src/llama-moe-env.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static int g_failures = 0;

static void expect_true(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

static void expect_eq_ll(const char * expr, long long got, long long want, int line) {
    if (got != want) {
        ++g_failures;
        std::printf("FAIL %s:%d: %s = %lld, want %lld\n", __FILE__, line, expr, got, want);
    }
}

#define EXPECT_TRUE(expr)      expect_true(#expr, (bool)(expr), __LINE__)
#define EXPECT_EQ(expr, want)  expect_eq_ll(#expr, (long long)(expr), (long long)(want), __LINE__)

#define EXPECT_THROWS(stmt) do { \
    bool threw = false; \
    try { stmt; } catch (const std::runtime_error &) { threw = true; } \
    expect_true("throws: " #stmt, threw, __LINE__); \
} while (0)

#ifdef _WIN32
static void set_env(const char * k, const char * v) { _putenv_s(k, v ? v : ""); }
static void unset_env(const char * k) { _putenv_s(k, ""); }
#else
static void set_env(const char * k, const char * v) { setenv(k, v, 1); }
static void unset_env(const char * k) { unsetenv(k); }
#endif

static void clear_test_envs() {
    const char * names[] = {
        "LLAMA_MOE_TEST_FLAG",
        "LLAMA_MOE_TEST_INT",
        "LLAMA_MOE_TEST_DBL",
        "LLAMA_MOE_DECODE_WINDOW",
        "LLAMA_MOE_WINDOW_MAX_ROWS",
        "LLAMA_MOE_IO_THREADS",
        "LLAMA_MOE_IO_POOL",
        "LLAMA_MOE_O_DIRECT",
        "LLAMA_MOE_IO_ZEROCOPY_DIRECT",
        "LLAMA_MOE_IO_SUBEXPERT_SPLIT",
        "LLAMA_MOE_IO_AIO",
        "LLAMA_MOE_IO_DEMAND_PRIORITY",
        "LLAMA_MOE_PREFETCH_CANCEL_STALE",
        "LLAMA_MOE_PIN_NON_PRIME",
        "LLAMA_MOE_IO_NICE",
        "LLAMA_MOE_EXPERT_READY",
        "LLAMA_MOE_EVICT",
        "LLAMA_MOE_EVICT_LAYERS",
        "LLAMA_MOE_PF_PROBATION",
        "LLAMA_MOE_EXPERT_IO_BUDGET",
        "LLAMA_MOE_PREFETCH_H1_FRONT",
        "LLAMA_MOE_PREFETCH_REFRESH",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
        "LLAMA_MOE_LOOKAHEAD_HORIZON",
        "LLAMA_MOE_LOOKAHEAD_ADAPTIVE",
        "LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW",
        "LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY",
        "LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE",
        "LLAMA_MOE_PREFILL_PREFETCH",
        "LLAMA_MOE_PREFILL_SPLIT",
        "LLAMA_MOE_PREFILL_DEC_RAM_HIT",
        "LLAMA_MOE_PREFILL_PF_BUDGET",
        "LLAMA_MOE_PF_DELTA_RETAIN",
        "LLAMA_MOE_CHUNK_PAGING",
        "LLAMA_MOE_CHUNK_SLOTS",
        "LLAMA_MOE_CHUNK_MAX_MAPS",
        "LLAMA_MOE_CHUNK_INLINE_MAP",
        "LLAMA_MOE_K8_BACKINGS",
        "LLAMA_MOE_K8_EXTENDED_BACKINGS",
        "LLAMA_MOE_FIXEDVA_LAYERS",
        "LLAMA_MOE_K8_SPLIT_LAYERS",
        "LLAMA_MOE_K8_LAYER",
        "LLAMA_MOE_TEST_CLOCK_MS",
        "LLAMA_MOE_TEST_MEMAVAIL_KB",
        "LLAMA_MOE_TEST_FAIL_ARENA",
        "LLAMA_MOE_TEST_FAIL_ARENA_RESIZE",
        "LLAMA_MOE_TEST_FAIL_DEFER_ALLOC",
        "LLAMA_MOE_DROP_CACHED_EXPERT_PAGES",
        "LLAMA_MOE_OWNERSHIP_GROUP",
        "LLAMA_MOE_OWNERSHIP_MAX_MIB",
        "LLAMA_MOE_MERGE_READS",
        "LLAMA_MOE_MERGE_PREFETCH",
        "LLAMA_MOE_MERGE_SCRATCH_MB",
        "LLAMA_MOE_PREWARM_PIN",
        "LLAMA_MOE_PREWARM_FILL_EMPTY",
        "LLAMA_MOE_HOT_CACHE_PATH",
        "LLAMA_MOE_VERIFY_CRC_ONCE",
        "LLAMA_MOE_PREFETCH_READ",
        "LLAMA_MOE_PREFETCH_QUEUE",
        "LLAMA_MOE_PREFETCH_WORKERS",
        "LLAMA_MOE_PREFETCH_MAX_ROWS",
        "LLAMA_MOE_MATMUL_SPLIT",
        "LLAMA_MOE_OWNERSHIP_GROUP",
        "LLAMA_MOE_PREFILL_WARM_ROWS",
        "LLAMA_MOE_PREFILL_WARM_THREADS",
        "LLAMA_MOE_PREFILL_WARM_PACE_US",
        "LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE",
        "LLAMA_MOE_SLAB_FALLBACK_W",
        "LLAMA_MOE_SLAB_POOL_PRELOW_MB",
        "LLAMA_MOE_SLAB_RESTORE_STEP_MB",
        "LLAMA_MOE_SLAB_RESTORE_GAP_MS",
        "LLAMA_MOE_SLAB_RESTORE_DELAY_MS",
        "LLAMA_MOE_SLAB_POOL_TRIM_MB",
        "LLAMA_MOE_SLAB_POOL_PREALLOC",
        "LLAMA_MOE_READ_DELAY_US",
        "LLAMA_MOE_TEST_UNMAP_PASSES",
    };
    for (const char * n : names) {
        unset_env(n);
    }
}

static void test_primitives() {
    clear_test_envs();

    EXPECT_TRUE(!llama_moe::env::present("LLAMA_MOE_TEST_FLAG"));
    EXPECT_TRUE(!llama_moe::env::nonempty("LLAMA_MOE_TEST_FLAG"));
    EXPECT_TRUE(llama_moe::env::flag("LLAMA_MOE_TEST_FLAG", true) == true);
    EXPECT_TRUE(llama_moe::env::flag("LLAMA_MOE_TEST_FLAG", false) == false);

    for (const char * off : { "0", "false", "FALSE", "False", "off", "OFF", "Off", "no", "NO", "No" }) {
        set_env("LLAMA_MOE_TEST_FLAG", off);
        EXPECT_TRUE(llama_moe::env::flag("LLAMA_MOE_TEST_FLAG", true) == false);
    }
    for (const char * on : { "1", "true", "TRUE", "True", "on", "ON", "On", "yes" }) {
        set_env("LLAMA_MOE_TEST_FLAG", on);
        EXPECT_TRUE(llama_moe::env::flag("LLAMA_MOE_TEST_FLAG", false) == true);
    }

    set_env("LLAMA_MOE_TEST_INT", "999");
    EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 64);
    set_env("LLAMA_MOE_TEST_INT", "-5");
    EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 1);
    unset_env("LLAMA_MOE_TEST_INT");
    EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 4);

    set_env("LLAMA_MOE_TEST_DBL", "2.5");
    EXPECT_TRUE(std::fabs(llama_moe::env::dbl("LLAMA_MOE_TEST_DBL", 1.0, 0.0, 8.0) - 2.5) < 1e-9);
    set_env("LLAMA_MOE_TEST_DBL", "99.0");
    EXPECT_TRUE(std::fabs(llama_moe::env::dbl("LLAMA_MOE_TEST_DBL", 1.0, 0.0, 8.0) - 1.0) < 1e-9);

    EXPECT_TRUE(llama_moe::env::parse_strict_bool("X", "", false) == false);
    EXPECT_TRUE(llama_moe::env::parse_strict_bool("X", "0", true) == false);
    EXPECT_TRUE(llama_moe::env::parse_strict_bool("X", "1", false) == true);
    EXPECT_THROWS(llama_moe::env::parse_strict_bool("X", "2", false));
    EXPECT_THROWS(llama_moe::env::parse_strict_int32("abc", 10, 1, 64, "bad"));
    EXPECT_THROWS(llama_moe::env::parse_strict_int32("65", 10, 1, 64, "bad"));
    EXPECT_EQ(llama_moe::env::parse_strict_int32("16", 10, 1, 64, "bad"), 16);
}

static void test_per_instance_isolation() {
    clear_test_envs();

    // Instance 1: default snapshot
    const llama_moe_env_config c1 = llama_moe_env_config::from_env();
    EXPECT_EQ(c1.io_threads, 4);
    EXPECT_TRUE(c1.io_pool);
    EXPECT_EQ(c1.o_direct_mode, 1);
    EXPECT_TRUE(c1.io_zerocopy_direct);
    EXPECT_EQ(c1.io_subexpert_split, 1);
    EXPECT_EQ(c1.io_aio_mode, 0);
    EXPECT_TRUE(c1.io_demand_priority);
    EXPECT_TRUE(c1.prefetch_cancel_stale);
    EXPECT_TRUE(c1.verify_crc);
    EXPECT_TRUE(c1.verify_crc_once);
    EXPECT_EQ(c1.lookahead_horizon, 2);
    EXPECT_TRUE(c1.lookahead_adaptive);
    EXPECT_EQ(c1.lookahead_adaptive_window, 4);
    EXPECT_EQ(c1.lookahead_adaptive_min_residency, 60);
    EXPECT_TRUE(!c1.dsp_slot_map_stage2_warm_promote);
    EXPECT_TRUE(c1.prefill_dec_ram_hit);
    EXPECT_TRUE(!c1.prefill_prefetch);
    EXPECT_TRUE(c1.prewarm_pin);
    EXPECT_TRUE(!c1.drop_cached_expert_pages);
    EXPECT_EQ(c1.chunk_slots(false), 10);
    EXPECT_EQ(c1.chunk_slots(true), 11);
    EXPECT_EQ(c1.chunk_max_maps(), 200);

    // Mutate environment and take instance 2 snapshot
    set_env("LLAMA_MOE_IO_THREADS", "8");
    set_env("LLAMA_MOE_IO_POOL", "off");
    set_env("LLAMA_MOE_O_DIRECT", "0");
    set_env("LLAMA_MOE_IO_ZEROCOPY_DIRECT", "0");
    set_env("LLAMA_MOE_IO_SUBEXPERT_SPLIT", "2");
    set_env("LLAMA_MOE_IO_AIO", "4");
    set_env("LLAMA_MOE_IO_DEMAND_PRIORITY", "0");
    set_env("LLAMA_MOE_PREFETCH_CANCEL_STALE", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_HORIZON", "4");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW", "8");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY", "80");
    set_env("LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE", "true");
    set_env("LLAMA_MOE_PREFILL_DEC_RAM_HIT", "0");
    set_env("LLAMA_MOE_PREFILL_PREFETCH", "1");
    set_env("LLAMA_MOE_PREFILL_PF_BUDGET", "off");
    set_env("LLAMA_MOE_PREWARM_PIN", "0");
    set_env("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES", "1");
    set_env("LLAMA_MOE_CHUNK_PAGING", "1");
    set_env("LLAMA_MOE_CHUNK_SLOTS", "16");

    const llama_moe_env_config c2 = llama_moe_env_config::from_env();
    EXPECT_EQ(c2.io_threads, 8);
    EXPECT_TRUE(!c2.io_pool);
    EXPECT_EQ(c2.o_direct_mode, 0);
    EXPECT_TRUE(!c2.io_zerocopy_direct);
    EXPECT_EQ(c2.io_subexpert_split, 2);
    EXPECT_EQ(c2.io_aio_mode, 4);
    EXPECT_TRUE(!c2.io_demand_priority);
    EXPECT_TRUE(!c2.prefetch_cancel_stale);
    EXPECT_EQ(c2.lookahead_horizon, 4);
    EXPECT_TRUE(!c2.lookahead_adaptive);
    EXPECT_EQ(c2.lookahead_adaptive_window, 8);
    EXPECT_EQ(c2.lookahead_adaptive_min_residency, 80);
    EXPECT_TRUE(c2.dsp_slot_map_stage2_warm_promote);
    EXPECT_TRUE(!c2.prefill_dec_ram_hit);
    EXPECT_TRUE(c2.prefill_prefetch);
    EXPECT_TRUE(c2.prefill_pf_budget_mult == 0.0);
    EXPECT_TRUE(!c2.prewarm_pin);
    EXPECT_TRUE(c2.drop_cached_expert_pages);
    EXPECT_TRUE(c2.chunk_paging_enabled());
    EXPECT_EQ(c2.chunk_slots(false), 16);

    // Instance 1 remains unaffected
    EXPECT_EQ(c1.io_threads, 4);
    EXPECT_TRUE(c1.io_pool);
    EXPECT_TRUE(c1.prefill_dec_ram_hit);
    EXPECT_TRUE(!c1.chunk_paging_enabled());
}

static void test_validators_and_parsers() {
    clear_test_envs();

    set_env("LLAMA_MOE_CHUNK_PAGING", "2");
    llama_moe_env_config bad = llama_moe_env_config::from_env();
    EXPECT_THROWS(bad.chunk_paging_enabled());

    clear_test_envs();
    set_env("LLAMA_MOE_CHUNK_INLINE_MAP", "1");
    bad = llama_moe_env_config::from_env();
    EXPECT_THROWS(bad.check_chunk_inline_map());

    clear_test_envs();
    set_env("LLAMA_MOE_K8_BACKINGS", "9");
    bad = llama_moe_env_config::from_env();
    EXPECT_THROWS(bad.k8_backings());

    clear_test_envs();
    set_env("LLAMA_MOE_K8_EXTENDED_BACKINGS", "8");
    bad = llama_moe_env_config::from_env();
    EXPECT_THROWS(bad.k8_extended_backings());

    clear_test_envs();
    set_env("LLAMA_MOE_EXPERT_IO_BUDGET", "65");
    bad = llama_moe_env_config::from_env();
    EXPECT_THROWS(bad.expert_io_budget());

    clear_test_envs();
    set_env("LLAMA_MOE_EXPERT_READY", "1");
    bad = llama_moe_env_config::from_env();
    EXPECT_THROWS(bad.reject_inert_slot_manager_env());

    clear_test_envs();
    set_env("LLAMA_MOE_FIXEDVA_LAYERS", "0,2-4");
    auto cfg = llama_moe_env_config::from_env();
    const auto fv = cfg.fixedva_layers();
    EXPECT_EQ(fv.size(), 4);
    EXPECT_TRUE(fv.count(0) && fv.count(2) && fv.count(3) && fv.count(4));

    set_env("LLAMA_MOE_K8_SPLIT_LAYERS", "1-3,5");
    cfg = llama_moe_env_config::from_env();
    const auto k8 = cfg.k8_split_layers(8);
    EXPECT_TRUE(!k8[0] && k8[1] && k8[2] && k8[3] && !k8[4] && k8[5]);
}

static void test_live_hooks() {
    clear_test_envs();

    int64_t ms = 0;
    EXPECT_TRUE(!llama_moe::env::live_test_clock_ms(ms));
    set_env("LLAMA_MOE_TEST_CLOCK_MS", "12345");
    EXPECT_TRUE(llama_moe::env::live_test_clock_ms(ms));
    EXPECT_EQ(ms, 12345);

    long kb = 0;
    EXPECT_TRUE(!llama_moe::env::live_test_memavail_kb(kb));
    set_env("LLAMA_MOE_TEST_MEMAVAIL_KB", "2097152");
    EXPECT_TRUE(llama_moe::env::live_test_memavail_kb(kb));
    EXPECT_EQ(kb, 2097152);

    EXPECT_TRUE(!llama_moe::env::live_test_fail_arena(false));
    EXPECT_TRUE(!llama_moe::env::live_test_fail_arena(true));
    set_env("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1");
    EXPECT_TRUE(!llama_moe::env::live_test_fail_arena(false));
    EXPECT_TRUE(llama_moe::env::live_test_fail_arena(true));

    clear_test_envs();
}

static void test_case_insensitive_false_tokens() {
    clear_test_envs();

    // Unified case-insensitive false tokens across LLAMA_MOE_O_DIRECT,
    // LLAMA_MOE_PREFILL_PF_BUDGET, and LLAMA_MOE_PIN_NON_PRIME.
    for (const char * off : { "0", "false", "FALSE", "False", "off", "OFF", "Off", "no", "NO", "No" }) {
        set_env("LLAMA_MOE_O_DIRECT", off);
        set_env("LLAMA_MOE_PREFILL_PF_BUDGET", off);
        set_env("LLAMA_MOE_PIN_NON_PRIME", off);
        const llama_moe_env_config cfg = llama_moe_env_config::from_env();
        EXPECT_EQ(cfg.o_direct_mode, 0);
        EXPECT_TRUE(!cfg.o_direct_auto_warn);
        EXPECT_TRUE(cfg.prefill_pf_budget_mult == 0.0);
        EXPECT_TRUE(!cfg.pin_non_prime);
    }

    // LLAMA_MOE_O_DIRECT="auto" (case-insensitive) keeps mode=1 and sets warning flag.
    for (const char * auto_tok : { "auto", "Auto", "AUTO" }) {
        set_env("LLAMA_MOE_O_DIRECT", auto_tok);
        const llama_moe_env_config cfg = llama_moe_env_config::from_env();
        EXPECT_EQ(cfg.o_direct_mode, 1);
        EXPECT_TRUE(cfg.o_direct_auto_warn);
    }

    // LLAMA_MOE_PREFILL_PF_BUDGET numeric & invalid fallback behavior preserved.
    set_env("LLAMA_MOE_PREFILL_PF_BUDGET", "0.0");
    EXPECT_TRUE(llama_moe_env_config::from_env().prefill_pf_budget_mult == 0.0);
    set_env("LLAMA_MOE_PREFILL_PF_BUDGET", "2.5");
    EXPECT_TRUE(std::fabs(llama_moe_env_config::from_env().prefill_pf_budget_mult - 2.5) < 1e-9);
    set_env("LLAMA_MOE_PREFILL_PF_BUDGET", "abc");
    EXPECT_TRUE(std::fabs(llama_moe_env_config::from_env().prefill_pf_budget_mult - 1.15) < 1e-9);
    set_env("LLAMA_MOE_PREFILL_PF_BUDGET", "9.5");
    EXPECT_TRUE(std::fabs(llama_moe_env_config::from_env().prefill_pf_budget_mult - 1.15) < 1e-9);

    set_env("LLAMA_MOE_PIN_NON_PRIME", "1");
    EXPECT_TRUE(llama_moe_env_config::from_env().pin_non_prime);

    clear_test_envs();
}

static void test_checked_int_parsing() {
    clear_test_envs();

    // int_clamped: valid, negative clamp, upper clamp, empty, non-numeric, trailing garbage, 32-bit/64-bit overflow
    set_env("LLAMA_MOE_TEST_INT", "12");
    EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 12);
    set_env("LLAMA_MOE_TEST_INT", "-100");
    EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 1);
    set_env("LLAMA_MOE_TEST_INT", "500");
    EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 64);
    for (const char * bad : { "", "abc", "12abc", "   ", "3000000000", "-3000000000", "99999999999999999999999", "-99999999999999999999999" }) {
        set_env("LLAMA_MOE_TEST_INT", bad);
        EXPECT_EQ(llama_moe::env::int_clamped("LLAMA_MOE_TEST_INT", 4, 1, 64), 4);
    }

    // Invalid/overflow strings fall back cleanly to defaults instead of silently parsing as 0
    set_env("LLAMA_MOE_IO_THREADS", "abc");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "not_a_num");
    set_env("LLAMA_MOE_LOOKAHEAD_HORIZON", "abc");
    set_env("LLAMA_MOE_PREFETCH_READ", "999999999999999999999");
    set_env("LLAMA_MOE_PREFETCH_QUEUE", "12x");
    set_env("LLAMA_MOE_PREFETCH_WORKERS", "xyz");
    set_env("LLAMA_MOE_PREFETCH_MAX_ROWS", "abc");
    set_env("LLAMA_MOE_MATMUL_SPLIT", "bad");
    set_env("LLAMA_MOE_OWNERSHIP_GROUP", "abc");
    set_env("LLAMA_MOE_OWNERSHIP_MAX_MIB", "abc");
    set_env("LLAMA_MOE_MERGE_SCRATCH_MB", "abc");
    set_env("LLAMA_MOE_PREFILL_WARM_ROWS", "abc");
    set_env("LLAMA_MOE_PREFILL_WARM_THREADS", "3000000000");
    set_env("LLAMA_MOE_PREFILL_WARM_PACE_US", "abc");
    set_env("LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE", "99999999999999999999999");
    set_env("LLAMA_MOE_SLAB_FALLBACK_W", "abc");
    set_env("LLAMA_MOE_SLAB_POOL_PRELOW_MB", "abc");
    set_env("LLAMA_MOE_SLAB_RESTORE_STEP_MB", "99999999999999999999");
    set_env("LLAMA_MOE_SLAB_RESTORE_GAP_MS", "10ms");
    set_env("LLAMA_MOE_SLAB_RESTORE_DELAY_MS", "bad");
    set_env("LLAMA_MOE_SLAB_POOL_TRIM_MB", "bad");
    set_env("LLAMA_MOE_SLAB_POOL_PREALLOC", "bad");
    set_env("LLAMA_MOE_READ_DELAY_US", "bad");
    set_env("LLAMA_MOE_TEST_UNMAP_PASSES", "abc");

    const llama_moe_env_config bad_cfg = llama_moe_env_config::from_env();
    EXPECT_EQ(bad_cfg.io_threads, 4);
    EXPECT_TRUE(!bad_cfg.lookahead_depth_present);
    EXPECT_EQ(bad_cfg.lookahead_depth, 8);
    EXPECT_EQ(bad_cfg.lookahead_horizon, 2);
    EXPECT_EQ(bad_cfg.prefetch_read, -1);
    EXPECT_EQ(bad_cfg.prefetch_queue, 4);
    EXPECT_EQ(bad_cfg.prefetch_workers, 0);
    EXPECT_EQ(bad_cfg.prefetch_max_rows, 1);
    EXPECT_EQ(bad_cfg.matmul_split, 0);
    EXPECT_TRUE(!bad_cfg.ownership_group_present);
    EXPECT_EQ(bad_cfg.ownership_group, 0);
    EXPECT_EQ(bad_cfg.ownership_max_mib, 0);
    EXPECT_EQ(bad_cfg.merge_scratch_bytes, 16u * 1024u * 1024u);
    EXPECT_TRUE(!bad_cfg.prefill_warm_rows_present);
    EXPECT_EQ(bad_cfg.prefill_warm_rows_val, 0);
    EXPECT_EQ(bad_cfg.prefill_warm_threads, 0);
    EXPECT_EQ(bad_cfg.prefill_warm_pace_us, 0);
    EXPECT_EQ(bad_cfg.chunk_pool_release_compact_hot_age, 64);
    EXPECT_EQ(bad_cfg.slab_fallback_w, 0);
    EXPECT_EQ(bad_cfg.slab_pool_prelow_mb, -1);
    EXPECT_EQ(bad_cfg.slab_restore_step_mb, -1);
    EXPECT_EQ(bad_cfg.slab_restore_gap_ms, -1);
    EXPECT_EQ(bad_cfg.slab_restore_delay_ms, -1);
    EXPECT_EQ(bad_cfg.slab_pool_trim_mb, -1);
    EXPECT_TRUE(bad_cfg.slab_pool_prealloc_present);
    EXPECT_EQ(bad_cfg.slab_pool_prealloc, 0);
    EXPECT_EQ(bad_cfg.read_delay_us, 0);
    EXPECT_EQ(llama_moe::env::live_test_unmap_passes(), 1);

    // Valid negative & positive values on checked fields
    set_env("LLAMA_MOE_PREFETCH_READ", "0");
    set_env("LLAMA_MOE_SLAB_POOL_PRELOW_MB", "-5");
    set_env("LLAMA_MOE_SLAB_RESTORE_STEP_MB", "128");
    set_env("LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE", "120");
    set_env("LLAMA_MOE_TEST_UNMAP_PASSES", "3");
    const llama_moe_env_config ok_cfg = llama_moe_env_config::from_env();
    EXPECT_EQ(ok_cfg.prefetch_read, 0);
    EXPECT_EQ(ok_cfg.slab_pool_prelow_mb, 0);
    EXPECT_EQ(ok_cfg.slab_restore_step_mb, 128);
    EXPECT_EQ(ok_cfg.chunk_pool_release_compact_hot_age, 120);
    EXPECT_EQ(llama_moe::env::live_test_unmap_passes(), 3);

    // k8_backings rejects non-numeric and trailing-garbage strings strictly
    set_env("LLAMA_MOE_K8_BACKINGS", "4abc");
    EXPECT_THROWS(llama_moe_env_config::from_env().k8_backings());
    set_env("LLAMA_MOE_K8_BACKINGS", "999999999999999999999");
    EXPECT_THROWS(llama_moe_env_config::from_env().k8_backings());
    set_env("LLAMA_MOE_K8_BACKINGS", "4");
    EXPECT_EQ(llama_moe_env_config::from_env().k8_backings(), 4);

    // fixedva_layers skips invalid/overflow tokens safely without UB or bogus 0
    set_env("LLAMA_MOE_FIXEDVA_LAYERS", "abc");
    EXPECT_EQ(llama_moe_env_config::from_env().fixedva_layers().size(), 0);
    set_env("LLAMA_MOE_FIXEDVA_LAYERS", "3");
    {
        const auto fv = llama_moe_env_config::from_env().fixedva_layers();
        EXPECT_EQ(fv.size(), 3);
        EXPECT_TRUE(fv.count(0) && fv.count(1) && fv.count(2));
    }
    set_env("LLAMA_MOE_FIXEDVA_LAYERS", "1,bad,3-bad,5-6");
    {
        const auto fv = llama_moe_env_config::from_env().fixedva_layers();
        EXPECT_EQ(fv.size(), 3);
        EXPECT_TRUE(fv.count(1) && fv.count(5) && fv.count(6) && !fv.count(0));
    }

    clear_test_envs();
}

static void test_pf_delta_retain_env() {
    clear_test_envs();
    {
        const llama_moe_env_config def_cfg = llama_moe_env_config::from_env();
        EXPECT_TRUE(!def_cfg.pf_delta_retain);
        EXPECT_TRUE(def_cfg.format_summary().find("pf_delta_retain=1") == std::string::npos);
    }
    set_env("LLAMA_MOE_PF_DELTA_RETAIN", "1");
    {
        const llama_moe_env_config on_cfg = llama_moe_env_config::from_env();
        EXPECT_TRUE(on_cfg.pf_delta_retain);
        EXPECT_TRUE(on_cfg.format_summary().find("pf_delta_retain=1") != std::string::npos);
    }
    set_env("LLAMA_MOE_PF_DELTA_RETAIN", "0");
    {
        const llama_moe_env_config off_cfg = llama_moe_env_config::from_env();
        EXPECT_TRUE(!off_cfg.pf_delta_retain);
    }
    clear_test_envs();
}

static void test_ownership_max_mib_env() {
    clear_test_envs();
    {
        const llama_moe_env_config def_cfg = llama_moe_env_config::from_env();
        EXPECT_EQ(def_cfg.ownership_max_mib, 0);
        EXPECT_TRUE(def_cfg.format_summary().find("ownership_max_mib=") == std::string::npos);
    }
    set_env("LLAMA_MOE_OWNERSHIP_MAX_MIB", "-10");
    {
        const llama_moe_env_config neg_cfg = llama_moe_env_config::from_env();
        EXPECT_EQ(neg_cfg.ownership_max_mib, 0);
        EXPECT_TRUE(neg_cfg.format_summary().find("ownership_max_mib=") == std::string::npos);
    }
    set_env("LLAMA_MOE_OWNERSHIP_MAX_MIB", "450");
    {
        const llama_moe_env_config mid_cfg = llama_moe_env_config::from_env();
        EXPECT_EQ(mid_cfg.ownership_max_mib, 450);
        EXPECT_TRUE(mid_cfg.format_summary().find("ownership_max_mib=450") != std::string::npos);
    }
    set_env("LLAMA_MOE_OWNERSHIP_MAX_MIB", "99999");
    {
        const llama_moe_env_config max_cfg = llama_moe_env_config::from_env();
        EXPECT_EQ(max_cfg.ownership_max_mib, 16384);
        EXPECT_TRUE(max_cfg.format_summary().find("ownership_max_mib=16384") != std::string::npos);
    }
    clear_test_envs();
}

int main() {
    test_primitives();
    test_per_instance_isolation();
    test_validators_and_parsers();
    test_live_hooks();
    test_case_insensitive_false_tokens();
    test_checked_int_parsing();
    test_pf_delta_retain_env();
    test_ownership_max_mib_env();

    if (g_failures == 0) {
        std::printf("test-moe-env: ALL PASSED\n");
        return 0;
    }
    std::printf("test-moe-env: %d FAILED\n", g_failures);
    return 1;
}
