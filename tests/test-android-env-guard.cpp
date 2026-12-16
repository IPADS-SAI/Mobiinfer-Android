#include "android_env_guard.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static bool env_equals(const char * name, const char * expected) {
    const char * v = std::getenv(name);
    if (expected == nullptr) {
        return v == nullptr;
    }
    return v != nullptr && std::strcmp(v, expected) == 0;
}

static void test_set_and_restore_absent_env() {
    const char * kVar = "MOBIINFER_TEST_ABSENT_VAR";
    ::unsetenv(kVar);
    CHECK(env_equals(kVar, nullptr), "precondition: var absent");

    {
        mobiinfer::ScopedEnvGuard guard;
        CHECK(guard.empty(), "fresh guard is empty");
        CHECK(guard.set(kVar, "42"), "set succeeds");
        CHECK(env_equals(kVar, "42"), "env visible inside scope");
        CHECK(guard.size() == 1, "guard tracks 1 entry");
        CHECK(guard.tracks(kVar), "guard tracks var");
    }

    CHECK(env_equals(kVar, nullptr), "absent var unset after scope exit");
}

static void test_overwrite_and_restore_existing_env() {
    const char * kVar = "MOBIINFER_TEST_EXISTING_VAR";
    ::setenv(kVar, "original_value", 1);

    {
        mobiinfer::ScopedEnvGuard guard;
        guard.set(kVar, "first_override");
        CHECK(env_equals(kVar, "first_override"), "first override applied");
        guard.set(kVar, "second_override");
        CHECK(env_equals(kVar, "second_override"), "second override applied");
        guard.unset(kVar);
        CHECK(env_equals(kVar, nullptr), "unset inside scope works");
        guard.set(kVar, "final_override");
        CHECK(env_equals(kVar, "final_override"), "final override applied");
        CHECK(guard.size() == 1, "multiple writes to same key keep single initial snapshot");
    }

    CHECK(env_equals(kVar, "original_value"), "original value restored exactly");
    ::unsetenv(kVar);
}

static void test_unset_existing_env_restores_value() {
    const char * kVar = "MOBIINFER_TEST_UNSET_VAR";
    ::setenv(kVar, "keep_me", 1);

    {
        mobiinfer::ScopedEnvGuard guard;
        CHECK(guard.unset(kVar), "unset succeeds");
        CHECK(env_equals(kVar, nullptr), "var removed inside scope");
    }

    CHECK(env_equals(kVar, "keep_me"), "original value restored after guarded unset");
    ::unsetenv(kVar);
}

static void test_set_if_unset_and_prewarm_pin_policy() {
    const char * kPin = "LLAMA_MOE_PREWARM_PIN";

    // Case 1: absent -> default "0" applied, restored to absent on teardown.
    ::unsetenv(kPin);
    {
        mobiinfer::ScopedEnvGuard guard;
        CHECK(guard.set_if_unset(kPin, "0"), "sets default 0 when absent");
        CHECK(env_equals(kPin, "0"), "LLAMA_MOE_PREWARM_PIN=0 active");
    }
    CHECK(env_equals(kPin, nullptr), "LLAMA_MOE_PREWARM_PIN unset after teardown");

    // Case 2: explicitly set to "1" before guard -> preserved, not overwritten.
    ::setenv(kPin, "1", 1);
    {
        mobiinfer::ScopedEnvGuard guard;
        CHECK(!guard.set_if_unset(kPin, "0"), "does not overwrite explicit env=1");
        CHECK(env_equals(kPin, "1"), "explicit LLAMA_MOE_PREWARM_PIN=1 kept");
    }
    CHECK(env_equals(kPin, "1"), "explicit env=1 still intact after teardown");

    // Case 3: default "0" then prop override "1" -> "1" active, restored to absent.
    ::unsetenv(kPin);
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.set_if_unset(kPin, "0");
        CHECK(mobiinfer::android_apply_prop_override_value(guard, kPin, "1"), "prop override=1 applied");
        CHECK(env_equals(kPin, "1"), "prop override beats default 0");
    }
    CHECK(env_equals(kPin, nullptr), "restored to absent after prop override");

    // Case 4: default "0" then prop override "unset" -> unset active, restored to absent.
    ::unsetenv(kPin);
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.set_if_unset(kPin, "0");
        CHECK(mobiinfer::android_apply_prop_override_value(guard, kPin, "unset"), "prop override=unset applied");
        CHECK(env_equals(kPin, nullptr), "prop unset removes default 0");
    }
    CHECK(env_equals(kPin, nullptr), "still absent after teardown");
}

static void test_nested_guards_and_track() {
    const char * kVar = "MOBIINFER_TEST_NESTED_VAR";
    const char * kExt = "MOBIINFER_TEST_EXTERNAL_VAR";
    ::setenv(kVar, "outer_orig", 1);
    ::unsetenv(kExt);

    {
        mobiinfer::ScopedEnvGuard outer;
        outer.set(kVar, "outer_val");
        outer.track(kExt);
        ::setenv(kExt, "set_by_helper", 1);
        CHECK(env_equals(kVar, "outer_val"), "outer value visible");
        CHECK(env_equals(kExt, "set_by_helper"), "tracked external helper value visible");

        {
            mobiinfer::ScopedEnvGuard inner;
            inner.set(kVar, "inner_val");
            inner.set(kExt, "inner_ext");
            CHECK(env_equals(kVar, "inner_val"), "inner value visible");
            CHECK(env_equals(kExt, "inner_ext"), "inner ext visible");
        }

        CHECK(env_equals(kVar, "outer_val"), "inner exit restores outer value");
        CHECK(env_equals(kExt, "set_by_helper"), "inner exit restores helper value");
    }

    CHECK(env_equals(kVar, "outer_orig"), "outer exit restores original value");
    CHECK(env_equals(kExt, nullptr), "outer exit removes tracked external var");
    ::unsetenv(kVar);
}

static void test_move_semantics_and_idempotent_restore() {
    const char * kVarA = "MOBIINFER_TEST_MOVE_A";
    const char * kVarB = "MOBIINFER_TEST_MOVE_B";
    ::unsetenv(kVarA);
    ::unsetenv(kVarB);

    {
        mobiinfer::ScopedEnvGuard g1;
        g1.set(kVarA, "A");
        mobiinfer::ScopedEnvGuard g2(std::move(g1));
        CHECK(g1.empty(), "moved-from guard is empty");
        CHECK(env_equals(kVarA, "A"), "move ctor does not restore prematurely");

        mobiinfer::ScopedEnvGuard g3;
        g3.set(kVarB, "B");
        g3 = std::move(g2);
        CHECK(env_equals(kVarB, nullptr), "move assign restores displaced target vars");
        CHECK(env_equals(kVarA, "A"), "move assign keeps transferred vars");

        g3.restore();
        CHECK(env_equals(kVarA, nullptr), "explicit restore cleans up");
        g3.restore();
        CHECK(g3.empty(), "repeated restore is idempotent");
    }

    CHECK(env_equals(kVarA, nullptr), "var A clean");
    CHECK(env_equals(kVarB, nullptr), "var B clean");
}

static void test_exception_unwinding_zero_leak() {
    const char * kVar = "MOBIINFER_TEST_THROW_VAR";
    ::unsetenv(kVar);

    bool caught = false;
    try {
        mobiinfer::ScopedEnvGuard guard;
        guard.set(kVar, "should_not_leak");
        throw std::runtime_error("simulated load failure");
    } catch (const std::runtime_error &) {
        caught = true;
    }

    CHECK(caught, "exception caught");
    CHECK(env_equals(kVar, nullptr), "env restored cleanly on exception unwind");
}

static void test_moe_full_env_matrix_zero_sticky_residue() {
    // All 40+ MoE runtime env vars (including the 34+ vars previously missed by
    // the manual 33-entry kManagedElasticEnvs blacklist) must leave zero residue
    // when MoeRuntime tears down or switches to a non-MoE model.
    const std::vector<const char *> kAllMoeEnvs = {
        "LLAMA_MOE_HTP_PACKED_DIR",
        "LLAMA_MOE_IO_POOL",
        "LLAMA_MOE_DYNAMIC_WINDOW",
        "LLAMA_MOE_OWNERSHIP_GROUP",
        "LLAMA_MOE_CHUNK_PAGING",
        "LLAMA_MOE_SHARED_PF_DEC_POOL",
        "LLAMA_MOE_CHUNK_SLOTS",
        "LLAMA_MOE_K8_BACKINGS",
        "LLAMA_MOE_CHUNK_BUDGET_CHUNKS",
        "LLAMA_MOE_CHUNK_PREALLOC",
        "LLAMA_MOE_PF_PROBATION",
        "LLAMA_MOE_CHUNK_EVICT_WEIGHTS",
        "LLAMA_ELASTIC_COMPUTE_UBATCH",
        "LLAMA_MOE_DECODE_WINDOW",
        "LLAMA_MOE_PHASE_REUSE",
        "LLAMA_MOE_LAYER_WINDOWS",
        "LLAMA_MOE_PREWARM",
        "LLAMA_MOE_PREWARM_PIN",
        "LLAMA_MOE_IO_THREADS",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
        "LLAMA_MOE_LOOKAHEAD_HORIZON",
        "LLAMA_MOE_PREFETCH_QUEUE",
        "LLAMA_MOE_WINDOW_MAX_ROWS",
        "LLAMA_MOE_EXPERT_READY",
        "LLAMA_MOE_PREFETCH_REFRESH",
        "LLAMA_MOE_PREFILL_WARM_ROWS",
        "LLAMA_MOE_PREFILL_WARM_RANK_FIRST",
        "LLAMA_MOE_PREFILL_WARM_THREADS",
        "LLAMA_MOE_PREFILL_WARM_PACE_US",
        "LLAMA_MOE_PREFILL_BANKS",
        "LLAMA_MOE_PREFILL_PREFETCH",
        "LLAMA_MOE_PREFILL_PREFETCH_TOPK",
        "LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS",
        "LLAMA_MOE_PREFILL_DEC_RAM_HIT",
        "LLAMA_MOE_PREFILL_SPLIT",
        "LLAMA_MOE_PREFETCH_MAX_ROWS",
        "LLAMA_MOE_PREFILL_SORT_READS",
        "LLAMA_Q4_HC_FUSED",
        "LLAMA_Q4_HC_GROUP_NORM",
        "LLAMA_Q4_DFLASH_SEL_CPU",
        "GGML_HEXAGON_MOE_HMX_PIPELINE",
        "GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS",
        "GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS",
        "MTMD_BACKEND_DEVICE",
        "MB_MEDIA_EMBD_BATCH",
        "LLAMA_DSPARK_MEDIA_FEATURES",
        "LLAMA_DSPARK_TARGET_POSITIONS",
        "LLAMA_QWEN4_RS",
        "LLAMA_Q4_DFLASH_SYNC_SCOPE",
        "LLAMA_Q4_FUSED_RS_VERIFY",
        "LLAMA_Q4_RS_HOST_BUFFER",
        "LLAMA_Q4_TARGET_SYNC_SCOPE",
    };

    for (const char * name : kAllMoeEnvs) {
        ::unsetenv(name);
    }

    {
        mobiinfer::ManagedEnvRegistry registry;
        for (size_t i = 0; i < kAllMoeEnvs.size(); ++i) {
            registry.set_int(kAllMoeEnvs[i], (int) (i + 1));
        }
        CHECK(registry.size() == kAllMoeEnvs.size(), "all %zu MoE envs tracked", kAllMoeEnvs.size());
        CHECK(mobiinfer::env_flag_enabled("LLAMA_MOE_CHUNK_PAGING"), "flag enabled inside scope");
    }

    int sticky_count = 0;
    for (const char * name : kAllMoeEnvs) {
        if (std::getenv(name) != nullptr) {
            std::fprintf(stderr, "STICKY ENV LEAKED: %s=%s\n", name, std::getenv(name));
            ++sticky_count;
        }
    }
    CHECK(sticky_count == 0, "0 sticky envs remain after MoE teardown (leaked=%d)", sticky_count);
}

static void test_prop_int_and_flag_helpers() {
    CHECK(mobiinfer::android_prop_parse_int("", 500) == 500, "empty returns fallback");
    CHECK(mobiinfer::android_prop_parse_int("1200", 500) == 1200, "positive parses");
    CHECK(mobiinfer::android_prop_parse_int("0", 500, false) == 500, "zero rejected when allow_zero=false");
    CHECK(mobiinfer::android_prop_parse_int("0", 500, true) == 0, "zero accepted when allow_zero=true");
    CHECK(mobiinfer::android_prop_parse_int("-5", 500, true) == 500, "negative rejected");
    CHECK(mobiinfer::android_prop_parse_int("abc", 500, false) == 500, "non-numeric rejected (allow_zero=false)");
    CHECK(mobiinfer::android_prop_parse_int("abc", 500, true) == 500, "non-numeric rejected (allow_zero=true)");
    CHECK(mobiinfer::android_prop_parse_int("   ", 500, true) == 500, "whitespace-only rejected");
    CHECK(mobiinfer::android_prop_parse_int("12abc", 500, true) == 500, "trailing non-space rejected");
    CHECK(mobiinfer::android_prop_parse_int("0xyz", 500, true) == 500, "zero with trailing junk rejected");
    CHECK(mobiinfer::android_prop_parse_int("12 34", 500, true) == 500, "multi-token rejected");
    CHECK(mobiinfer::android_prop_parse_int("0x10", 500, true) == 500, "hex prefix rejected");
    CHECK(mobiinfer::android_prop_parse_int("12.5", 500, true) == 500, "float rejected");
    CHECK(mobiinfer::android_prop_parse_int("+", 500, true) == 500, "bare plus rejected");
    CHECK(mobiinfer::android_prop_parse_int("-", 500, true) == 500, "bare minus rejected");
    CHECK(mobiinfer::android_prop_parse_int(" 42 \t\n", 500, false) == 42, "surrounding whitespace accepted");
    CHECK(mobiinfer::android_prop_parse_int("  0 \n", 500, true) == 0, "padded zero accepted when allow_zero=true");
    CHECK(mobiinfer::android_prop_parse_int("+42", 500, false) == 42, "leading plus accepted");
    CHECK(mobiinfer::android_prop_parse_int("2147483647", 500, false) == 2147483647, "INT_MAX accepted");
    CHECK(mobiinfer::android_prop_parse_int("2147483648", 500, true) == 500, "INT_MAX+1 overflow rejected");
    CHECK(mobiinfer::android_prop_parse_int("99999999999999999999999999", 500, true) == 500, "ERANGE overflow rejected");

    const char * kFlag = "MOBIINFER_TEST_FLAG";
    ::unsetenv(kFlag);
    CHECK(!mobiinfer::env_flag_enabled(kFlag), "unset flag is false");
    ::setenv(kFlag, "0", 1);
    CHECK(!mobiinfer::env_flag_enabled(kFlag), "0 flag is false");
    ::setenv(kFlag, "false", 1);
    CHECK(!mobiinfer::env_flag_enabled(kFlag), "false flag is false");
    ::setenv(kFlag, "off", 1);
    CHECK(!mobiinfer::env_flag_enabled(kFlag), "off flag is false");
    ::setenv(kFlag, "1", 1);
    CHECK(mobiinfer::env_flag_enabled(kFlag), "1 flag is true");
    ::unsetenv(kFlag);
}

int main() {
    {
        const char * key = "MOBIINFER_TEST_PLAN";
        mobiinfer::ScopedEnvGuard original;
        original.set(key, "before");
        mobiinfer::PendingEnv plan;
        plan.unset(key);
        CHECK(!plan.get(key) && env_equals(key, "before"), "unset visible only in plan");
        plan.apply_override(key, "1");
        CHECK(plan.enabled(key) && env_equals(key, "before"), "planning does not publish");
        {
            mobiinfer::ScopedEnvGuard load;
            plan.commit(load);
            CHECK(env_equals(key, "1"), "load publishes effective value");
        }
        CHECK(env_equals(key, "before"), "unload restores original value");
    }
    test_set_and_restore_absent_env();
    test_overwrite_and_restore_existing_env();
    test_unset_existing_env_restores_value();
    test_set_if_unset_and_prewarm_pin_policy();
    test_nested_guards_and_track();
    test_move_semantics_and_idempotent_restore();
    test_exception_unwinding_zero_leak();
    test_moe_full_env_matrix_zero_sticky_residue();
    test_prop_int_and_flag_helpers();

    std::printf("test-android-env-guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
