#include "android_backend_policy.h"
#include "android_env_guard.h"
#include "android_openmp.h"
#include "android_prop_bridge.h"
#include "local_api_status.h"
#include "local_api_telemetry.h"
#include "moe_config.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>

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

static void test_qwen4_target_sync_default() {
    constexpr const char * scope = "LLAMA_Q4_TARGET_SYNC_SCOPE";
    mobiinfer::ScopedEnvGuard outer;
    outer.unset(scope);
    using mobiinfer::HexagonHtpArch;
    using mobiinfer::use_gsq_v81_profile;
    using mobiinfer::use_gsq_sm8850_profile;
    CHECK(use_gsq_v81_profile(true, HexagonHtpArch::V81), "v81 enum enables GSQ profile");
    CHECK(use_gsq_v81_profile(true, 81), "v81 int enables GSQ profile");
    CHECK(!use_gsq_v81_profile(false, 81), "non-GSQ model on v81 keeps defaults");
    CHECK(!use_gsq_v81_profile(true, 79), "v79 keeps defaults");
    CHECK(!use_gsq_v81_profile(true, 85), "v85 keeps defaults");
    CHECK(!use_gsq_v81_profile(true, 0), "unknown arch keeps defaults");
    CHECK(use_gsq_sm8850_profile(true, "SM8850"), "phone GSQ profile");
    CHECK(use_gsq_sm8850_profile(true, "SM8850P"), "tablet GSQ profile");
    CHECK(use_gsq_sm8850_profile(true, "SM8850-AC"), "AC variant GSQ profile");
    CHECK(use_gsq_sm8850_profile(true, "QTI SM8850-AB"), "prefixed variant GSQ profile");
    CHECK(!use_gsq_sm8850_profile(false, "SM8850P"), "other tablet models keep their defaults");
    CHECK(!use_gsq_sm8850_profile(true, "SM8750P"), "older tablet keeps its defaults");
    CHECK(!use_gsq_sm8850_profile(true, "SM8975P"), "v85 device keeps its defaults");
    CHECK(!use_gsq_sm8850_profile(true, "SM88500"), "longer numeric token keeps its defaults");
    CHECK(!use_gsq_sm8850_profile(true, "XSM8850"), "alnum prefix keeps its defaults");
    for (bool gsq_v81 : {true, false}) {
        mobiinfer::ScopedEnvGuard runtime;
        mobiinfer::apply_qwen4_target_sync_default(runtime, gsq_v81);
        CHECK(env_equals(scope, gsq_v81 ? "0" : "3"), "target sync follows the device and model profile");
    }
    CHECK(env_equals(scope, nullptr), "target sync default ends with the runtime");
    outer.set(scope, "2");
    mobiinfer::ScopedEnvGuard runtime;
    mobiinfer::apply_qwen4_target_sync_default(runtime, true);
    CHECK(env_equals(scope, "2"), "honor explicit target sync override");
}

static void test_hexagon_htp_arch_detection() {
    using mobiinfer::HexagonHtpArch;
    using mobiinfer::decode_fastrpc_arch_ver;
    using mobiinfer::default_htp_sessions_for_arch;
    using mobiinfer::detect_hexagon_htp_arch;
    using mobiinfer::detect_hexagon_htp_arch_version;
    using mobiinfer::use_v81_16g_q2k_prefetch_profile;

    // 1. Hardware-probed DSP arch takes precedence over unknown or conflicting SoC strings.
    CHECK(detect_hexagon_htp_arch(81, "UNKNOWN_SOC") == HexagonHtpArch::V81,
          "probed v81 overrides unknown SoC");
    CHECK(detect_hexagon_htp_arch_version(81, "UNKNOWN_SOC") == 81,
          "probed v81 version overrides unknown SoC");
    CHECK(detect_hexagon_htp_arch(79, "SM8850") == HexagonHtpArch::V79,
          "probed v79 overrides conflicting SoC");
    CHECK(detect_hexagon_htp_arch(85, "") == HexagonHtpArch::V85,
          "probed v85 works with empty SoC");
    CHECK(detect_hexagon_htp_arch_version(87, "SM8850") == 87,
          "future probed DSP arch preserved without SoC fallback");

    // 2. Clean prefix/token fallback when probed_dsp_arch <= 0.
    CHECK(detect_hexagon_htp_arch(0, "SM8975") == HexagonHtpArch::V85, "SM8975 -> v85");
    CHECK(detect_hexagon_htp_arch(-1, "SM8975P") == HexagonHtpArch::V85, "SM8975P -> v85");
    CHECK(detect_hexagon_htp_arch(0, "SM8850") == HexagonHtpArch::V81, "SM8850 -> v81");
    CHECK(detect_hexagon_htp_arch(0, "SM8850P") == HexagonHtpArch::V81, "SM8850P -> v81");
    CHECK(detect_hexagon_htp_arch(0, "SM8850-AB") == HexagonHtpArch::V81, "SM8850-AB -> v81");
    CHECK(detect_hexagon_htp_arch(0, "SM8850-AC") == HexagonHtpArch::V81, "SM8850-AC -> v81");
    CHECK(detect_hexagon_htp_arch(0, "sm8850p") == HexagonHtpArch::V81, "lowercase sm8850p -> v81");
    CHECK(detect_hexagon_htp_arch(0, "QTI SM8850-AC") == HexagonHtpArch::V81, "QTI SM8850-AC -> v81");
    CHECK(detect_hexagon_htp_arch(0, "SM8750") == HexagonHtpArch::V79, "SM8750 -> v79");
    CHECK(detect_hexagon_htp_arch(0, "SM8750-AB") == HexagonHtpArch::V79, "SM8750-AB -> v79");
    CHECK(detect_hexagon_htp_arch(0, "SM8650-QRD") == HexagonHtpArch::V75, "SM8650-QRD -> v75");
    CHECK(detect_hexagon_htp_arch(0, "SM8635") == HexagonHtpArch::V75, "SM8635 -> v75");
    CHECK(detect_hexagon_htp_arch(0, "SM7675") == HexagonHtpArch::V75, "SM7675 -> v75");
    CHECK(detect_hexagon_htp_arch(0, "SM7550") == HexagonHtpArch::V75, "SM7550 -> v75");
    CHECK(detect_hexagon_htp_arch(0, "QTI SM8550-AC") == HexagonHtpArch::V73, "SM8550-AC -> v73");
    CHECK(detect_hexagon_htp_arch(0, "SM8475P") == HexagonHtpArch::UNKNOWN, "SM8475P -> unknown v69");
    CHECK(detect_hexagon_htp_arch(0, "sm8450-ab") == HexagonHtpArch::UNKNOWN, "sm8450-ab -> unknown v69");
    CHECK(detect_hexagon_htp_arch(0, "SM8845") == HexagonHtpArch::V81, "SM8845 -> v81");

    // 3. Non-Qualcomm and boundary-invalid tokens resolve cleanly to UNKNOWN (0).
    CHECK(detect_hexagon_htp_arch_version(0, "") == 0, "empty SoC -> 0");
    CHECK(detect_hexagon_htp_arch_version(0, "Exynos 2400") == 0, "Exynos -> 0");
    CHECK(detect_hexagon_htp_arch_version(0, "MT6991") == 0, "MediaTek -> 0");
    CHECK(detect_hexagon_htp_arch_version(0, "Tensor G4") == 0, "Tensor -> 0");
    CHECK(detect_hexagon_htp_arch_version(0, "SM85500") == 0, "SM85500 rejected");
    CHECK(detect_hexagon_htp_arch_version(0, "SM88500") == 0, "SM88500 rejected");
    CHECK(detect_hexagon_htp_arch_version(0, "XSM8650") == 0, "XSM8650 rejected");
    CHECK(mobiinfer::hexagon_htp_arch_from_version(68) == mobiinfer::HexagonHtpArch::UNKNOWN, "v68 remains unsupported");
    CHECK(mobiinfer::hexagon_htp_arch_from_version(69) == mobiinfer::HexagonHtpArch::UNKNOWN, "v69 remains unsupported");

    // 4. FastRPC ARCH_VER BCD decoder.
    CHECK(decode_fastrpc_arch_ver(0x73u) == 73, "BCD 0x73 -> 73");
    CHECK(decode_fastrpc_arch_ver(0x75u) == 75, "BCD 0x75 -> 75");
    CHECK(decode_fastrpc_arch_ver(0x79u) == 79, "BCD 0x79 -> 79");
    CHECK(decode_fastrpc_arch_ver(0x81u) == 81, "BCD 0x81 -> 81");
    CHECK(decode_fastrpc_arch_ver(0x85u) == 85, "BCD 0x85 -> 85");
    CHECK(decode_fastrpc_arch_ver(0x00000181u) == 81, "high bytes masked off");
    CHECK(decode_fastrpc_arch_ver(0x00u) == 0, "0x00 -> 0");
    CHECK(decode_fastrpc_arch_ver(0xABu) == 0, "non-BCD 0xAB -> 0");

    // 5. HTP session defaults by HTP arch: v79 dual-CDSP (2), >= v81 & legacy/unknown (1).
    CHECK(default_htp_sessions_for_arch(HexagonHtpArch::V79) == 2, "v79 defaults to 2 sessions");
    CHECK(default_htp_sessions_for_arch(79) == 2, "79 defaults to 2 sessions");
    CHECK(default_htp_sessions_for_arch(HexagonHtpArch::V81) == 1, "v81 defaults to 1 session");
    CHECK(default_htp_sessions_for_arch(HexagonHtpArch::V85) == 1, "v85 defaults to 1 session");
    CHECK(default_htp_sessions_for_arch(HexagonHtpArch::V75) == 1, "v75 defaults to 1 session");
    CHECK(default_htp_sessions_for_arch(HexagonHtpArch::V73) == 1, "v73 defaults to 1 session");
    CHECK(default_htp_sessions_for_arch(HexagonHtpArch::UNKNOWN) == 1, "unknown defaults to 1 session");

    // 6. v81 16 GB elastic Q2_K prefetch profile gating.
    CHECK(use_v81_16g_q2k_prefetch_profile(true, true, true, 11200, 4096, 81),
          "v81 16G Q2_K 11200/4096 enables prefetch=8 profile");
    CHECK(!use_v81_16g_q2k_prefetch_profile(true, true, true, 11200, 4096, 79),
          "v79 does not enable v81 prefetch profile");
    CHECK(!use_v81_16g_q2k_prefetch_profile(true, true, true, 11200, 4096, 85),
          "v85 does not enable v81 prefetch profile");
    CHECK(!use_v81_16g_q2k_prefetch_profile(true, true, true, 11200, 4096, 0),
          "unknown arch does not enable v81 prefetch profile");
}

static void test_backend_probe_policy() {
    using namespace mobiinfer;
    ScopedEnvGuard scoped;
    scoped.unset("GGML_DISABLE_VULKAN");
    scoped.unset("GGML_DISABLE_HEXAGON");
    constexpr int both = kProbeHtp | kProbeVulkan;
    CHECK(android_allowed_backends("") == both, "automatic mode may probe both");
    CHECK(android_allowed_backends("CpU") == 0, "explicit CPU prevents both probes");
    CHECK(android_allowed_backends("GPU") == kProbeVulkan, "forced GPU skips HTP");
    CHECK(android_allowed_backends("vulkan") == kProbeVulkan, "forced Vulkan skips HTP");
    CHECK(android_allowed_backends("htp") == both, "HTP preference retains GPU fallback");
    scoped.set("GGML_DISABLE_VULKAN", "");
    CHECK(android_allowed_backends("") == kProbeHtp, "an empty Vulkan disable flag still applies");
    CHECK(android_allowed_backends("GPU") == 0, "forced GPU respects a Vulkan disable flag");
    CHECK(android_restrict_backends(both) == kProbeHtp, "a ready result cannot undo a Vulkan opt-out");
    CHECK(env_equals("GGML_DISABLE_VULKAN", ""), "preserve original Vulkan flag");
    scoped.set("GGML_DISABLE_HEXAGON", "0");
    CHECK(android_restrict_backends(both) == 0, "a present Hexagon opt-out survives a ready result");
    CHECK(env_equals("GGML_DISABLE_HEXAGON", "0"), "preserve original Hexagon flag");
    scoped.unset("GGML_DISABLE_HEXAGON");
    scoped.unset("GGML_DISABLE_VULKAN");
    CHECK(android_restrict_backends(kProbeVulkan) == kProbeVulkan, "child process permits only its own backend");
    CHECK(android_restrict_backends(both) == kProbeVulkan, "registry restrictions are monotonic");
    CHECK(android_restrict_backends(0) == 0, "with no ready backend, only CPU remains");
    CHECK(android_env_is_set("GGML_DISABLE_HEXAGON") && android_env_is_set("GGML_DISABLE_VULKAN"),
          "both registries are gated before initialization");
}

static void test_idle_snapshot_precision() {
    constexpr const char * compact = "LLAMA_KV_OFFLOAD_IDLE_COMPACT";
    mobiinfer::ScopedEnvGuard outer;
    outer.unset(compact);
    {
        mobiinfer::ScopedEnvGuard runtime;
        mobiinfer::apply_idle_snapshot_default(runtime);
        CHECK(env_equals(compact, "0"), "preserve recurrent state precision on resume");
    }
    CHECK(env_equals(compact, nullptr), "precision default ends with the runtime");
    outer.set(compact, "1");
    mobiinfer::ScopedEnvGuard runtime;
    mobiinfer::apply_idle_snapshot_default(runtime);
    CHECK(env_equals(compact, "1"), "honor explicit compact snapshots");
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
        "LLAMA_MOE_PF_DELTA_RETAIN",
        "LLAMA_GRAPH_CACHE_SIZE",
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

    // Float parser hygiene
    CHECK(std::fabs(mobiinfer::android_prop_parse_float("0.35", -1.0f) - 0.35f) < 1e-6f, "valid float parses");
    CHECK(std::fabs(mobiinfer::android_prop_parse_float(" 0.0 ", -1.0f) - 0.0f) < 1e-6f, "padded zero float parses");
    CHECK(mobiinfer::android_prop_parse_float("", -1.0f) == -1.0f, "empty float returns fallback");
    CHECK(mobiinfer::android_prop_parse_float("abc", -1.0f) == -1.0f, "non-numeric float rejected");
    CHECK(mobiinfer::android_prop_parse_float("0.5xyz", -1.0f) == -1.0f, "trailing junk float rejected");
    CHECK(mobiinfer::android_prop_parse_float("nan", -1.0f) == -1.0f, "NaN float rejected");
    CHECK(mobiinfer::android_prop_parse_float("inf", -1.0f) == -1.0f, "Inf float rejected");
}

static void test_declarative_prop_bridge_tables_and_rollback() {
    auto verify_table = [](const mobiinfer::PropEnvMapping * entries, size_t count,
                           std::set<std::string> & seen_props, const char * label) {
        for (size_t i = 0; i < count; ++i) {
            CHECK(entries[i].prop != nullptr && std::strncmp(entries[i].prop, "debug.mobiinfer.", 16) == 0,
                  "%s[%zu] prop has debug.mobiinfer. prefix", label, i);
            CHECK(entries[i].env != nullptr && entries[i].env[0] != '\0',
                  "%s[%zu] env is non-empty", label, i);
            CHECK(seen_props.insert(entries[i].prop).second,
                  "%s[%zu] duplicate prop %s", label, i, entries[i].prop);
        }
    };

    std::set<std::string> jni_props;
    verify_table(mobiinfer::kJniInitDirectPropBridges,
                 std::size(mobiinfer::kJniInitDirectPropBridges), jni_props, "kJniInitDirectPropBridges");
    verify_table(mobiinfer::kJniInitQ4ProbePropBridges,
                 std::size(mobiinfer::kJniInitQ4ProbePropBridges), jni_props, "kJniInitQ4ProbePropBridges");
    verify_table(mobiinfer::kJniInitDmaPacePropBridges,
                 std::size(mobiinfer::kJniInitDmaPacePropBridges), jni_props, "kJniInitDmaPacePropBridges");
    for (size_t i = 0; i < std::size(mobiinfer::kJniInitQ4DebugFlagProps); ++i) {
        const auto & item = mobiinfer::kJniInitQ4DebugFlagProps[i];
        CHECK(item.prop != nullptr && std::strncmp(item.prop, "debug.mobiinfer.", 16) == 0,
              "kJniInitQ4DebugFlagProps[%zu] prop has debug.mobiinfer. prefix", i);
        CHECK(item.env != nullptr && item.env[0] != '\0',
              "kJniInitQ4DebugFlagProps[%zu] env is non-empty", i);
        CHECK(item.label != nullptr && item.label[0] != '\0',
              "kJniInitQ4DebugFlagProps[%zu] label is non-empty", i);
        CHECK(jni_props.insert(item.prop).second,
              "kJniInitQ4DebugFlagProps[%zu] duplicate prop %s", i, item.prop);
    }

    std::set<std::string> moe_props;
    verify_table(mobiinfer::kMoePreSlabPropOverrides,
                 std::size(mobiinfer::kMoePreSlabPropOverrides), moe_props, "kMoePreSlabPropOverrides");
    verify_table(mobiinfer::kMoeChunkPropOverrides,
                 std::size(mobiinfer::kMoeChunkPropOverrides), moe_props, "kMoeChunkPropOverrides");
    verify_table(mobiinfer::kMoeSpecAndRuntimePropOverrides,
                 std::size(mobiinfer::kMoeSpecAndRuntimePropOverrides), moe_props, "kMoeSpecAndRuntimePropOverrides");

    // 1. One-time init bridge sets non-empty props and unsets empty props.
    const mobiinfer::PropEnvMapping init_table[] = {
        { "debug.mobiinfer.test_a", "MOBIINFER_TEST_BRIDGE_A" },
        { "debug.mobiinfer.test_b", "MOBIINFER_TEST_BRIDGE_B" },
    };
    ::setenv("MOBIINFER_TEST_BRIDGE_B", "stale_value", 1);
    ::unsetenv("MOBIINFER_TEST_BRIDGE_A");
    const std::unordered_map<std::string, std::string> init_props = {
        { "debug.mobiinfer.test_a", "7" },
    };
    auto mock_reader = [&](const char * prop) -> std::string {
        const auto it = init_props.find(prop);
        return it != init_props.end() ? it->second : std::string();
    };
    const size_t bridged = mobiinfer::android_bridge_props_to_env(init_table, mock_reader);
    CHECK(bridged == 1, "one-time bridge reports 1 set prop");
    CHECK(env_equals("MOBIINFER_TEST_BRIDGE_A", "7"), "non-empty prop mirrored to env");
    CHECK(env_equals("MOBIINFER_TEST_BRIDGE_B", nullptr), "empty prop clears stale env");
    ::unsetenv("MOBIINFER_TEST_BRIDGE_A");

    // 2. Scoped table override + guarded moe_config helpers restore cleanly on MoE -> dense switch.
    ::unsetenv("LLAMA_MOE_CHUNK_PAGING");
    ::setenv("LLAMA_MOE_OWNERSHIP_GROUP", "keep_outer", 1);
    ::unsetenv("LLAMA_MOE_LAYER_WINDOWS");
    ::unsetenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
    const std::unordered_map<std::string, std::string> moe_override_props = {
        { "debug.mobiinfer.chunk_paging", "1" },
        { "debug.mobiinfer.ownership_group", "unset" },
    };
    auto moe_reader = [&](const char * prop) -> std::string {
        const auto it = moe_override_props.find(prop);
        return it != moe_override_props.end() ? it->second : std::string();
    };
    std::vector<std::string> applied_keys;
    {
        mobiinfer::ScopedEnvGuard guard;
        const size_t count = mobiinfer::android_apply_prop_overrides(
            guard, mobiinfer::kMoePreSlabPropOverrides, moe_reader,
            [&](const char * prop, const char *, const std::string &) {
                applied_keys.push_back(prop);
            });
        CHECK(count == 2, "2 scoped overrides applied");
        CHECK(applied_keys.size() == 2, "callback invoked twice");
        CHECK(env_equals("LLAMA_MOE_CHUNK_PAGING", "1"), "chunk_paging override active");
        CHECK(env_equals("LLAMA_MOE_OWNERSHIP_GROUP", nullptr), "ownership_group unset inside scope");

        CHECK(mobiinfer::apply_layer_windows(guard, "0:200,1:180", false), "guarded layer windows applied");
        CHECK(env_equals("LLAMA_MOE_LAYER_WINDOWS", "0:200,1:180"), "layer windows visible inside scope");
        mobiinfer::apply_prefetch_all_rows(guard, 256);
        CHECK(env_equals("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", "256"), "guarded prefetch_all_rows visible");
        mobiinfer::reset_vision_layer_windows(guard, false);
        CHECK(env_equals("LLAMA_MOE_LAYER_WINDOWS", nullptr), "guarded reset clears non-custom layer windows");
    }
    CHECK(env_equals("LLAMA_MOE_CHUNK_PAGING", nullptr), "chunk_paging restored to absent on unload");
    CHECK(env_equals("LLAMA_MOE_OWNERSHIP_GROUP", "keep_outer"), "ownership_group restored to prior value");
    CHECK(env_equals("LLAMA_MOE_LAYER_WINDOWS", nullptr), "layer windows restored to absent");
    CHECK(env_equals("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", nullptr), "prefetch_all_rows restored to absent");
    ::unsetenv("LLAMA_MOE_OWNERSHIP_GROUP");
}

static void test_unified_runtime_json_kv_paged_and_summary() {
    using nlohmann::json;

    // 1. parse_json_bool_or_int & parse_runtime_kv_paged_json
    {
        const json obj = {
            { "kv_paged", true },
            { "kv_page_size", 512 },
            { "kv_paged_init_pages", 4 },
        };
        const auto cfg = mobiinfer::parse_runtime_kv_paged_json(obj);
        CHECK(cfg.has_kv_paged && cfg.kv_paged, "boolean kv_paged=true parsed");
        CHECK(cfg.page_size == 512, "kv_page_size=512 parsed");
        CHECK(cfg.init_pages == 4, "kv_paged_init_pages=4 parsed");

        const auto pol = mobiinfer::resolve_runtime_kv_paged_policy(
            4096, cfg, /*low_vmem=*/false, /*budget_mb=*/10200, nullptr, nullptr, nullptr);
        CHECK(pol.enabled && pol.page_size == 512 && pol.init_pages == 4,
              "resolved policy honors runtime.json kv_paged settings");
    }
    {
        const json obj = {
            { "kv_paged", 0 },
            { "kv_page_size", -16 },
            { "kv_paged_init_pages", 0 },
        };
        const auto cfg = mobiinfer::parse_runtime_kv_paged_json(obj);
        CHECK(cfg.has_kv_paged && !cfg.kv_paged, "integer kv_paged=0 parsed as false");
        CHECK(cfg.page_size == 0 && cfg.init_pages == 0, "non-positive page sizes ignored");
    }
    {
        const auto cfg = mobiinfer::parse_runtime_kv_paged_json(json::array({1, 2, 3}));
        CHECK(!cfg.has_kv_paged && cfg.page_size == 0 && cfg.init_pages == 0,
              "non-object JSON safely ignored");
    }

    // 2. load_runtime_kv_paged_config from real temp directory (valid, malformed, missing)
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("mobiinfer_env_guard_test_" + std::to_string(getpid()));
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    {
        std::string err;
        const auto missing = mobiinfer::load_runtime_kv_paged_config(tmp_dir.string(), &err);
        CHECK(!missing.has_kv_paged && err.empty(), "missing runtime.json returns empty config with no error");
    }
    {
        std::ofstream f(tmp_dir / "runtime.json", std::ios::trunc);
        f << R"({"kv_paged": 1, "kv_page_size": 256, "kv_paged_init_pages": 3})";
        f.close();
        std::string err;
        const auto loaded = mobiinfer::load_runtime_kv_paged_config(tmp_dir.string(), &err);
        CHECK(err.empty() && loaded.has_kv_paged && loaded.kv_paged &&
              loaded.page_size == 256 && loaded.init_pages == 3,
              "valid runtime.json loaded identically");
    }
    {
        std::ofstream f(tmp_dir / "runtime.json", std::ios::trunc);
        f << "{not valid json";
        f.close();
        std::string err;
        const auto bad = mobiinfer::load_runtime_kv_paged_config(tmp_dir.string(), &err);
        CHECK(!bad.has_kv_paged && !err.empty(), "malformed runtime.json returns empty config + error");
    }
    {
        std::ofstream f(tmp_dir / "runtime.json", std::ios::trunc);
        f << "{\"kv_paged\": true, \"pad\": \"" << std::string(mobiinfer::kMaxRuntimeJsonBytes + 32, 'a') << "\"}";
        f.close();
        std::string err;
        const auto huge = mobiinfer::load_runtime_kv_paged_config(tmp_dir.string(), &err);
        CHECK(!huge.has_kv_paged && err.find("256 KiB") != std::string::npos,
              "oversized (> 256 KiB) runtime.json rejected cleanly");
    }
    std::filesystem::remove_all(tmp_dir, ec);

    // 3. Deterministic [android-cfg] summary formatting
    {
        mobiinfer::AndroidEffectiveConfigSummary s{};
        s.runtime_mode  = "moe";
        s.backend       = "hexagon";
        s.budget_mb     = 10200;
        s.context_size  = 16384;
        s.kv_type_k     = "q8_0";
        s.kv_type_v     = "q8_0";
        s.kv_paged      = true;
        s.kv_page_size  = 256;
        s.kv_init_pages = 2;
        s.kv_streaming  = false;
        s.thinking      = true;
        s.elastic       = true;
        s.chunk_paging  = true;
        s.cache_slots   = 164;
        s.prefetch      = 8;
        s.ubatch        = 1024;
        s.draft_n_max   = 5;
        s.guarded_envs  = 38;
        const std::string line = mobiinfer::format_android_effective_config(s);
        CHECK(line == "[android-cfg] mode=moe backend=hexagon budget_mb=10200 ctx=16384 kv=q8_0/q8_0 "
                      "kv_paged=1(256/2) kv_stream=0 thinking=1 elastic=1 chunk_paging=1 "
                      "cache=164 prefetch=8 ubatch=1024 draft_n_max=5 guarded_envs=38",
              "deterministic MoE [android-cfg] summary matches exact format");
    }
    {
        mobiinfer::AndroidEffectiveConfigSummary s{};
        s.runtime_mode = nullptr;
        s.backend = nullptr;
        s.kv_type_k = nullptr;
        s.kv_type_v = nullptr;
        const std::string line = mobiinfer::format_android_effective_config(s);
        CHECK(line.rfind("[android-cfg] mode=unknown backend=unknown", 0) == 0,
              "null strings handled safely in [android-cfg] formatter");
    }
}

static void test_single_point_android_env_helpers_and_isolation() {
    // 1. Hermetic injectable lookup tests (zero process environment mutation)
    const std::unordered_map<std::string, std::string> env = {
        { "EMPTY_VAR", "" },
        { "ZERO_VAR", "0" },
        { "FALSE_VAR", "false" },
        { "OFF_VAR", "off" },
        { "ONE_VAR", "1" },
        { "LEADING_ONE_VAR", "1x" },
        { "TWO_VAR", "2" },
        { "STR_VAR", "/data/cache/kvsnap" },
        { "INT_OK", "1600" },
        { "INT_ZERO", "0" },
        { "INT_NEG", "-5" },
        { "INT_BIG", "99999999999999999999999" },
        { "INT_JUNK", "1600mb" },
    };
    mobiinfer::EnvLookupFn lookup = [&env](const char * name) -> const char * {
        if (!name) return nullptr;
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    };

    // Presence vs non-empty distinction (matches !std::getenv vs env && *env)
    CHECK(!mobiinfer::android_env_is_set("MISSING_VAR", lookup), "missing var is not set");
    CHECK(mobiinfer::android_env_is_set("EMPTY_VAR", lookup), "empty var is still set");
    CHECK(!mobiinfer::android_env_is_nonempty("MISSING_VAR", lookup), "missing var is empty");
    CHECK(!mobiinfer::android_env_is_nonempty("EMPTY_VAR", lookup), "empty var is not nonempty");
    CHECK(mobiinfer::android_env_is_nonempty("STR_VAR", lookup), "non-empty string var detected");
    CHECK(mobiinfer::android_env_get_string("MISSING_VAR", lookup).empty(), "missing string returns empty");
    CHECK(mobiinfer::android_env_get_string("STR_VAR", lookup) == "/data/cache/kvsnap", "string value returned");

    // Exact "1" vs leading '1' vs leading nonzero
    CHECK(mobiinfer::android_env_is_one("ONE_VAR", lookup), "exact 1 matches");
    CHECK(!mobiinfer::android_env_is_one("LEADING_ONE_VAR", lookup), "1x rejected by exact 1");
    CHECK(!mobiinfer::android_env_is_one("TWO_VAR", lookup), "2 rejected by exact 1");
    CHECK(mobiinfer::android_env_leading_one("ONE_VAR", lookup), "1 matches leading_one");
    CHECK(mobiinfer::android_env_leading_one("LEADING_ONE_VAR", lookup), "1x matches leading_one");
    CHECK(!mobiinfer::android_env_leading_one("TWO_VAR", lookup), "2 fails leading_one");

    CHECK(mobiinfer::android_env_leading_nonzero("MISSING_VAR", lookup) == -1, "missing -> -1");
    CHECK(mobiinfer::android_env_leading_nonzero("EMPTY_VAR", lookup) == -1, "empty -> -1");
    CHECK(mobiinfer::android_env_leading_nonzero("ZERO_VAR", lookup) == 0, "0 -> 0");
    CHECK(mobiinfer::android_env_leading_nonzero("ONE_VAR", lookup) == 1, "1 -> 1");
    CHECK(mobiinfer::android_env_leading_nonzero("TWO_VAR", lookup) == 1, "2 -> 1");

    // Tribool + default-true + env_flag_enabled
    CHECK(mobiinfer::android_env_tribool("MISSING_VAR", lookup) == -1, "tribool missing -> -1");
    CHECK(mobiinfer::android_env_tribool("EMPTY_VAR", lookup) == -1, "tribool empty -> -1");
    CHECK(mobiinfer::android_env_tribool("ZERO_VAR", lookup) == 0, "tribool 0 -> 0");
    CHECK(mobiinfer::android_env_tribool("FALSE_VAR", lookup) == 0, "tribool false -> 0");
    CHECK(mobiinfer::android_env_tribool("OFF_VAR", lookup) == 0, "tribool off -> 0");
    CHECK(mobiinfer::android_env_tribool("ONE_VAR", lookup) == 1, "tribool 1 -> 1");
    CHECK(mobiinfer::android_env_tribool("TWO_VAR", lookup) == 1, "tribool 2 -> 1");

    CHECK(mobiinfer::android_env_flag_default_true("MISSING_VAR", lookup), "default-true missing -> true");
    CHECK(mobiinfer::android_env_flag_default_true("EMPTY_VAR", lookup), "default-true empty -> true");
    CHECK(!mobiinfer::android_env_flag_default_true("ZERO_VAR", lookup), "default-true 0 -> false");
    CHECK(!mobiinfer::android_env_flag_default_true("FALSE_VAR", lookup), "default-true false -> false");
    CHECK(!mobiinfer::android_env_flag_default_true("OFF_VAR", lookup), "default-true off -> false");
    CHECK(mobiinfer::android_env_flag_default_true("ONE_VAR", lookup), "default-true 1 -> true");

    CHECK(!mobiinfer::env_flag_enabled("MISSING_VAR", lookup), "env_flag_enabled missing -> false");
    CHECK(!mobiinfer::env_flag_enabled("OFF_VAR", lookup), "env_flag_enabled off -> false");
    CHECK(mobiinfer::env_flag_enabled("ONE_VAR", lookup), "env_flag_enabled 1 -> true");

    // Bounded integer parsing (exact, range-checked, overflow-safe)
    CHECK(mobiinfer::android_env_get_int_bounded("ONE_VAR", 0, 1, 2, lookup) == 1, "htp_sessions=1 accepted");
    CHECK(mobiinfer::android_env_get_int_bounded("TWO_VAR", 0, 1, 2, lookup) == 2, "htp_sessions=2 accepted");
    CHECK(mobiinfer::android_env_get_int_bounded("ZERO_VAR", 0, 1, 2, lookup) == 0, "htp_sessions=0 rejected");
    CHECK(mobiinfer::android_env_get_int_bounded("INT_OK", -1, 1, 65536, lookup) == 1600, "pressure int=1600 accepted");
    CHECK(mobiinfer::android_env_get_int_bounded("INT_ZERO", -1, 1, 65536, lookup) == -1, "pressure int=0 rejected when min=1");
    CHECK(mobiinfer::android_env_get_int_bounded("INT_ZERO", -1, 0, 65536, lookup) == 0, "pressure int=0 accepted when min=0");
    CHECK(mobiinfer::android_env_get_int_bounded("INT_NEG", -1, 0, 65536, lookup) == -1, "negative rejected");
    CHECK(mobiinfer::android_env_get_int_bounded("INT_BIG", -1, 0, 65536, lookup) == -1, "ERANGE overflow rejected");
    CHECK(mobiinfer::android_env_get_int_bounded("INT_JUNK", -1, 0, 65536, lookup) == -1, "trailing junk rejected");
    CHECK(mobiinfer::android_env_get_int_bounded("MISSING_VAR", -1, 0, 65536, lookup) == -1, "missing returns fallback");

    // 2. Dynamic re-read isolation with ScopedEnvGuard (zero static cache)
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.unset("MOBIINFER_HTP_SESSIONS");
        guard.unset("MOBIINFER_TIGHT_VMEM");
        guard.unset("MOBIINFER_LOW_VMEM");
        guard.unset("LLAMA_MOE_DEFAULT_LAYER_WINDOWS");
        guard.unset("LLAMA_MOE_PIN_NON_PRIME");
        guard.unset("LLAMA_Q4_TRACE");
        CHECK(mobiinfer::android_env_get_int_bounded("MOBIINFER_HTP_SESSIONS", 0, 1, 2) == 0, "unset sessions -> 0");
        CHECK(mobiinfer::android_env_leading_nonzero("MOBIINFER_TIGHT_VMEM") == -1, "unset tight_vmem -> -1");
        CHECK(mobiinfer::android_env_leading_nonzero("MOBIINFER_LOW_VMEM") == -1, "unset low_vmem -> -1");
        CHECK(!mobiinfer::android_env_leading_one("LLAMA_MOE_DEFAULT_LAYER_WINDOWS"), "unset default_layer_windows -> false");
        CHECK(mobiinfer::android_env_flag_default_true("LLAMA_MOE_PIN_NON_PRIME"), "unset pin_non_prime -> true");
        CHECK(!mobiinfer::android_env_is_one("LLAMA_Q4_TRACE"), "unset q4_trace -> false");

        guard.set("MOBIINFER_HTP_SESSIONS", "2");
        guard.set("MOBIINFER_TIGHT_VMEM", "1");
        guard.set("MOBIINFER_LOW_VMEM", "0");
        guard.set("LLAMA_MOE_DEFAULT_LAYER_WINDOWS", "1");
        guard.set("LLAMA_MOE_PIN_NON_PRIME", "0");
        guard.set("LLAMA_Q4_TRACE", "1");
        CHECK(mobiinfer::android_env_get_int_bounded("MOBIINFER_HTP_SESSIONS", 0, 1, 2) == 2, "live sessions=2 reflected");
        CHECK(mobiinfer::android_env_leading_nonzero("MOBIINFER_TIGHT_VMEM") == 1, "live tight_vmem=1 reflected");
        CHECK(mobiinfer::android_env_leading_nonzero("MOBIINFER_LOW_VMEM") == 0, "live low_vmem=0 reflected");
        CHECK(mobiinfer::android_env_leading_one("LLAMA_MOE_DEFAULT_LAYER_WINDOWS"), "live default_layer_windows=1 reflected");
        CHECK(!mobiinfer::android_env_flag_default_true("LLAMA_MOE_PIN_NON_PRIME"), "live pin_non_prime=0 reflected");
        CHECK(mobiinfer::android_env_is_one("LLAMA_Q4_TRACE"), "live q4_trace=1 reflected");
    }
    CHECK(mobiinfer::android_env_get_int_bounded("MOBIINFER_HTP_SESSIONS", 0, 1, 2) == 0, "restored after guard exit");
    CHECK(mobiinfer::android_env_leading_nonzero("MOBIINFER_TIGHT_VMEM") == -1, "tight_vmem restored");
    CHECK(mobiinfer::android_env_leading_nonzero("MOBIINFER_LOW_VMEM") == -1, "low_vmem restored");
    CHECK(!mobiinfer::android_env_leading_one("LLAMA_MOE_DEFAULT_LAYER_WINDOWS"), "default_layer_windows restored");
    CHECK(mobiinfer::android_env_flag_default_true("LLAMA_MOE_PIN_NON_PRIME"), "pin_non_prime restored");
    CHECK(!mobiinfer::android_env_is_one("LLAMA_Q4_TRACE"), "q4_trace restored");
}

static void test_local_api_status_auth_and_mobi_progress() {
    // 1. Per-runtime internal token generation: 64 lowercase hex chars, unique across calls.
    const std::string tok1 = mobiinfer::generate_internal_token();
    const std::string tok2 = mobiinfer::generate_internal_token();
    CHECK(tok1.size() == 64, "internal token must be 64 hex chars (got %zu)", tok1.size());
    CHECK(tok2.size() == 64, "second internal token must be 64 hex chars");
    CHECK(tok1 != tok2, "consecutive internal tokens must differ");
    bool all_hex = true;
    for (char c : tok1) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) all_hex = false;
    }
    CHECK(all_hex, "internal token must contain lowercase hex only");

    // 2. Constant-time comparison, loopback Host, and kernel-verified remote_addr validation.
    CHECK(mobiinfer::constant_time_equals("abc123", "abc123"), "ct_eq equal");
    CHECK(!mobiinfer::constant_time_equals("abc123", "abc124"), "ct_eq diff byte");
    CHECK(!mobiinfer::constant_time_equals("abc123", "abc12"), "ct_eq diff len");
    CHECK(mobiinfer::is_loopback_host_header("127.0.0.1:8080"), "127.0.0.1:8080 loopback");
    CHECK(mobiinfer::is_loopback_host_header("LOCALHOST:8080"), "LOCALHOST:8080 loopback");
    CHECK(mobiinfer::is_loopback_host_header("[::1]:8080"), "[::1]:8080 loopback");
    CHECK(!mobiinfer::is_loopback_host_header("203.0.113.42:8080"), "non-loopback IPv4 Host rejected");
    CHECK(!mobiinfer::is_loopback_host_header(""), "empty Host rejected");

    CHECK(mobiinfer::is_loopback_remote_addr("127.0.0.1"), "127.0.0.1 remote_addr loopback");
    CHECK(mobiinfer::is_loopback_remote_addr("127.1.2.3"), "127.1.2.3 remote_addr loopback");
    CHECK(mobiinfer::is_loopback_remote_addr("::1"), "::1 remote_addr loopback");
    CHECK(mobiinfer::is_loopback_remote_addr("::ffff:127.0.0.1"), "::ffff:127.0.0.1 remote_addr loopback");
    CHECK(mobiinfer::is_loopback_remote_addr("::FFFF:127.0.0.42"), "::FFFF:127.0.0.42 remote_addr loopback");
    CHECK(!mobiinfer::is_loopback_remote_addr(""), "empty remote_addr rejected");
    CHECK(!mobiinfer::is_loopback_remote_addr("203.0.113.42"), "LAN remote_addr rejected");
    CHECK(!mobiinfer::is_loopback_remote_addr("::ffff:203.0.113.42"), "v4-mapped LAN remote_addr rejected");
    CHECK(!mobiinfer::is_loopback_remote_addr("127.0.0.999"), "malformed IPv4 octet rejected");
    CHECK(!mobiinfer::is_loopback_remote_addr("127.0.0.1.5"), "extra IPv4 octet rejected");
    CHECK(!mobiinfer::is_loopback_remote_addr("127.01.0.1"), "leading-zero IPv4 octet rejected");
    CHECK(!mobiinfer::is_loopback_remote_addr("fe80::1"), "link-local IPv6 rejected");

    // 3. Fail-closed auth & active_source classification using kernel-verified remote_addr.
    const std::string user_secret = "user-configured-token-value";
    const mobiinfer::LocalApiKeyVerifier verifier(user_secret);
    {
        const mobiinfer::LocalApiKeyVerifier no_auth("");
        CHECK(no_auth.empty() && no_auth == mobiinfer::LocalApiKeyVerifier{},
              "empty and omitted keys keep the same no-auth binding");
        CHECK(!verifier.empty() && verifier == mobiinfer::LocalApiKeyVerifier(user_secret),
              "the same configured key yields an idempotent rebind");
        CHECK(!(verifier == no_auth) && !(verifier == mobiinfer::LocalApiKeyVerifier("rotated")),
              "clearing or rotating the configured key requires a rebind");
        CHECK(!mobiinfer::classify_http_request_auth({}, "127.0.0.1", verifier, tok1, true).authorized,
              "missing credentials rejected when a key is set");

        std::map<std::string, std::string> h = {{"Authorization", "Bearer " + user_secret}};
        const auto user = mobiinfer::classify_http_request_auth(h, "203.0.113.42", verifier, tok1, false);
        CHECK(user.authorized && !user.is_internal_app, "user bearer accepted only as external");
        h["Authorization"] = "Bearer " + q4::sha256_hex(user_secret);
        CHECK(!mobiinfer::classify_http_request_auth(h, "203.0.113.42", verifier, tok1, false).authorized,
              "stored verifier is not a usable bearer credential");
    }
    {
        const std::map<std::string, std::string> h = {
            {"Host", "127.0.0.1:8080"},
            {"Authorization", "Bearer " + tok1},
        };
        const auto v4 = mobiinfer::classify_http_request_auth(h, "127.0.0.1", verifier, tok1, /*loopback_only=*/false);
        CHECK(v4.authorized && v4.is_internal_app, "internal token from 127.0.0.1 allowed as app");
        const auto v6 = mobiinfer::classify_http_request_auth(h, "::1", verifier, tok1, /*loopback_only=*/false);
        CHECK(v6.authorized && v6.is_internal_app, "internal token from ::1 allowed as app");
        const auto v4m = mobiinfer::classify_http_request_auth(h, "::ffff:127.0.0.1", verifier, tok1, /*loopback_only=*/false);
        CHECK(v4m.authorized && v4m.is_internal_app, "internal token from ::ffff:127.0.0.1 allowed as app");
    }
    {
        // Spoofed Host: 127.0.0.1:8080 from a remote LAN peer with valid internal_token MUST fail closed!
        const std::map<std::string, std::string> h = {
            {"Host", "127.0.0.1:8080"},
            {"Authorization", "Bearer " + tok1},
        };
        const auto spoofed = mobiinfer::classify_http_request_auth(h, "203.0.113.42", verifier, tok1, /*loopback_only=*/false);
        CHECK(!spoofed.authorized && !spoofed.is_internal_app, "internal token from non-loopback peer with spoofed Host MUST fail closed");
        const auto empty_peer = mobiinfer::classify_http_request_auth(h, "", verifier, tok1, /*loopback_only=*/false);
        CHECK(!empty_peer.authorized && !empty_peer.is_internal_app, "internal token with empty remote_addr MUST fail closed");
    }
    {
        const std::map<std::string, std::string> h = {
            {"Host", "203.0.113.42:8080"},
            {"Authorization", "Bearer " + tok1},
        };
        const auto v = mobiinfer::classify_http_request_auth(h, "127.0.0.1", verifier, tok1, /*loopback_only=*/false);
        CHECK(!v.authorized && !v.is_internal_app, "internal token on non-loopback Host MUST fail closed");
    }
    {
        const std::map<std::string, std::string> h = {
            {"Host", "203.0.113.42:8080"},
            {"x-api-key", user_secret},
        };
        const auto v = mobiinfer::classify_http_request_auth(h, "203.0.113.42", verifier, tok1, /*loopback_only=*/false);
        CHECK(v.authorized && !v.is_internal_app, "valid external key on LAN allowed as external");
    }
    {
        const std::map<std::string, std::string> h = {
            {"Host", "203.0.113.42:8080"},
            {"Authorization", "Bearer wrong"},
        };
        const auto v = mobiinfer::classify_http_request_auth(h, "203.0.113.42", verifier, tok1, /*loopback_only=*/false);
        CHECK(!v.authorized, "wrong external key rejected");
    }
    {
        const std::map<std::string, std::string> h = {
            {"Host", "127.0.0.1:8080"},
            {"X-MobiInfer-Client", "app"},
        };
        const auto v_lo = mobiinfer::classify_http_request_auth(h, "127.0.0.1", {}, tok1, /*loopback_only=*/true);
        CHECK(v_lo.authorized && v_lo.is_internal_app, "no-auth loopback from loopback peer with app header classified as app");
        const auto v_lan = mobiinfer::classify_http_request_auth(h, "203.0.113.42", {}, tok1, /*loopback_only=*/false);
        CHECK(v_lan.authorized && !v_lan.is_internal_app, "no-auth LAN cannot spoof app source via header alone");

        // Strict internal-token endpoint gate (e.g. POST /v1/internal/vision/prewarm):
        // Spoofed X-MobiInfer-Client: app on loopback without internal_token MUST be rejected (401).
        CHECK(!mobiinfer::is_authorized_internal_token_request(h, "127.0.0.1", tok1, /*loopback_only=*/true),
              "spoofed X-MobiInfer-Client: app without internal_token rejected on loopback");
        CHECK(!mobiinfer::is_authorized_internal_token_request(h, "127.0.0.1", "", /*loopback_only=*/true),
              "empty internal_token always rejected");
    }
    {
        const std::map<std::string, std::string> h_user = {
            {"Host", "127.0.0.1:8080"},
            {"Authorization", "Bearer " + user_secret},
            {"X-MobiInfer-Client", "app"},
        };
        CHECK(!mobiinfer::is_authorized_internal_token_request(h_user, "127.0.0.1", tok1, /*loopback_only=*/true),
              "user API key + spoofed app header rejected on internal-token-only endpoint");

        const std::map<std::string, std::string> h_tok = {
            {"Host", "127.0.0.1:8080"},
            {"Authorization", "Bearer " + tok1},
        };
        CHECK(mobiinfer::is_authorized_internal_token_request(h_tok, "127.0.0.1", tok1, /*loopback_only=*/true),
              "valid internal_token on loopback IPv4 accepted");
        CHECK(mobiinfer::is_authorized_internal_token_request(h_tok, "::1", tok1, /*loopback_only=*/false),
              "valid internal_token on loopback IPv6 with loopback Host accepted");
        CHECK(mobiinfer::is_authorized_internal_token_request(h_tok, "::ffff:127.0.0.1", tok1, /*loopback_only=*/false),
              "valid internal_token on IPv4-mapped loopback accepted");
        CHECK(!mobiinfer::is_authorized_internal_token_request(h_tok, "203.0.113.42", tok1, /*loopback_only=*/false),
              "internal_token from non-loopback peer rejected");

        const std::map<std::string, std::string> h_bad_host = {
            {"Host", "203.0.113.42:8080"},
            {"Authorization", "Bearer " + tok1},
        };
        CHECK(!mobiinfer::is_authorized_internal_token_request(h_bad_host, "127.0.0.1", tok1, /*loopback_only=*/false),
              "internal_token with non-loopback Host header rejected when LAN bound");
    }

    // 4. GET /v1/status JSON formatting (idle, busy/app, busy/external, JSON escaping).
    {
        mobiinfer::LocalApiStatusSnapshot snap;
        snap.ready = true;
        snap.bound_host = "127.0.0.1";
        snap.bound_port = 8080;
        snap.lan_enabled = false;
        snap.thinking = true;
        snap.model_id = "qwen4-35b-a3b-q2k";
        snap.moe_slots_cur = 40;
        snap.moe_slots_max = 64;
        snap.moe_window_width = 64;
        snap.pressure_tier = 1;
        snap.total_external_requests = 12;
        snap.total_external_errors = 1;
        snap.last_status_code = 200;
        snap.last_decode_tps = 64.9;
        snap.uptime_sec = 320;

        const auto parsed = nlohmann::json::parse(mobiinfer::build_local_api_status_json(snap));
        CHECK(parsed.at("ready") == true, "status ready=true");
        CHECK(parsed.at("state") == "idle", "status state=idle");
        CHECK(parsed.at("active_source") == "none", "status active_source=none");
        CHECK(parsed.at("bound_host") == "127.0.0.1", "status bound_host");
        CHECK(parsed.at("bound_port") == 8080, "status bound_port");
        CHECK(parsed.at("lan_enabled") == false, "status lan_enabled=false");
        CHECK(parsed.at("thinking") == true, "status thinking=true");
        CHECK(parsed.at("model_id") == "qwen4-35b-a3b-q2k", "status model_id");
        CHECK(parsed.at("moe_slots").at("cur") == 40, "status moe_slots.cur");
        CHECK(parsed.at("moe_slots").at("max") == 64, "status moe_slots.max");
        CHECK(parsed.at("moe_slots").at("width") == 64, "status moe_slots.width");
        CHECK(parsed.at("moe_slots").at("pressure_tier") == 1, "status moe_slots.pressure_tier");
        CHECK(parsed.at("total_external_requests") == 12, "status total_external_requests");
        CHECK(parsed.at("total_external_errors") == 1, "status total_external_errors");
        CHECK(parsed.at("last_status_code") == 200, "status last_status_code");
        CHECK(std::fabs(parsed.at("last_decode_tps").get<double>() - 64.9) < 1e-6, "status last_decode_tps");
        CHECK(parsed.at("uptime_sec") == 320, "status uptime_sec");

        snap.app_request_active = true;
        const auto app_busy = nlohmann::json::parse(mobiinfer::build_local_api_status_json(snap));
        CHECK(app_busy.at("state") == "busy" && app_busy.at("active_source") == "app", "status app busy");

        snap.app_request_active = false;
        snap.http_external_active = 1;
        snap.bound_host = "0.0.0.0";
        snap.lan_enabled = true;
        const auto ext_busy = nlohmann::json::parse(mobiinfer::build_local_api_status_json(snap));
        CHECK(ext_busy.at("state") == "busy" && ext_busy.at("active_source") == "external", "status external busy");
        CHECK(ext_busy.at("lan_enabled") == true, "status lan_enabled=true");
    }

    // 5. Opt-in `"mobi_progress": true` translation without affecting standard OpenAI requests.
    {
        std::string out;
        bool mobi_progress = true;
        const std::string std_req = R"({"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hi"}]})";
        const bool patched = mobiinfer::patch_chat_completions_body(std_req, false, false, out, mobi_progress);
        CHECK(!patched && !mobi_progress, "standard OpenAI request bypassed without modification");
    }
    {
        std::string out;
        bool mobi_progress = false;
        const std::string opt_req = R"({"model":"qwen4","stream":true,"mobi_progress":true,"messages":[{"role":"user","content":"hi"}]})";
        const bool patched = mobiinfer::patch_chat_completions_body(opt_req, true, true, out, mobi_progress);
        CHECK(patched && mobi_progress, "mobi_progress=true triggers patch");
        const auto j = nlohmann::json::parse(out);
        CHECK(!j.contains("mobi_progress"), "mobi_progress stripped from forwarded payload");
        CHECK(j.at("return_progress") == true, "return_progress=true injected");
        CHECK(j.at("chat_template_kwargs").at("enable_thinking") == true, "thinking toggle injected");
    }
    {
        std::string out;
        bool mobi_progress = false;
        const std::string explicit_req = R"({"model":"qwen4","mobi_progress":true,"return_progress":false,"chat_template_kwargs":{"enable_thinking":false}})";
        const bool patched = mobiinfer::patch_chat_completions_body(explicit_req, true, true, out, mobi_progress);
        CHECK(patched && mobi_progress, "explicit return_progress preserved when mobi_progress stripped");
        const auto j = nlohmann::json::parse(out);
        CHECK(j.at("return_progress") == false, "explicit return_progress=false not overwritten");
        CHECK(j.at("chat_template_kwargs").at("enable_thinking") == false, "explicit enable_thinking=false not overwritten");
    }
}

static void test_greedy_spec_io_policy() {
    using namespace mobiinfer;
    constexpr const char * key = "LLAMA_SPEC_IO_ADAPTIVE";
    ScopedEnvGuard outer;
    outer.unset(key);
    outer.unset("LLAMA_SPEC_IO_ADAPTIVE_MIN");
    const auto greedy = parse_runtime_sampling_override({{"temperature", 0.0}});
    {
        ScopedEnvGuard runtime;
        apply_greedy_spec_io_default(runtime, greedy);
        CHECK(env_equals(key, "0"), "explicit greedy avoids timing-dependent draft depth");
    }
    CHECK(env_equals(key, nullptr), "greedy policy does not leak into the next session");
    {
        ScopedEnvGuard runtime;
        apply_greedy_spec_io_default(runtime, {});
        CHECK(env_equals(key, nullptr), "live chat retains adaptive default");
        apply_greedy_spec_io_default(runtime, parse_runtime_sampling_override({{"temp", 0.6}}));
        CHECK(env_equals(key, nullptr), "non-greedy runtime retains adaptive default");
        runtime.set("LLAMA_SPEC_IO_ADAPTIVE_MIN", "2");
        apply_greedy_spec_io_default(runtime, greedy);
        CHECK(env_equals(key, nullptr), "configured adaptive floor keeps the adaptive default");
        runtime.set("LLAMA_SPEC_IO_ADAPTIVE_MIN", "");
        apply_greedy_spec_io_default(runtime, greedy);
        CHECK(env_equals(key, "0"), "empty floor does not select an adaptive policy");
    }
    for (const char * value : {"0", "1"}) {
        ScopedEnvGuard runtime;
        runtime.set(key, value);
        apply_greedy_spec_io_default(runtime, greedy);
        CHECK(env_equals(key, value), "honor explicit adaptive policy");
    }
}

static void test_sampling_temperature_policy_and_runtime_override() {
    // 1. UI sanitization: NaN / +/-Inf -> 0.6, clamping [0.0, 1.5], 0.1 grid snapping, -0.0 -> +0.0.
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(0.6f) - 0.6f) < 1e-6f, "default 0.6 preserved");
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(std::numeric_limits<float>::quiet_NaN()) - 0.6f) < 1e-6f,
          "NaN falls back to 0.6");
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(std::numeric_limits<float>::infinity()) - 0.6f) < 1e-6f,
          "+Inf falls back to 0.6");
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(-std::numeric_limits<float>::infinity()) - 0.6f) < 1e-6f,
          "-Inf falls back to 0.6");
    CHECK(mobiinfer::sanitize_ui_sampling_temperature(-0.5f) == 0.0f &&
              !std::signbit(mobiinfer::sanitize_ui_sampling_temperature(-0.0f)),
          "negative and -0.0 clamp to positive +0.0");
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(2.4f) - 1.5f) < 1e-6f, "above max clamps to 1.5");
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(0.64f) - 0.6f) < 1e-6f, "0.64 snaps to 0.6");
    CHECK(std::fabs(mobiinfer::sanitize_ui_sampling_temperature(0.66f) - 0.7f) < 1e-6f, "0.66 snaps to 0.7");

    // 2. Interactive sampling (default 0.6, no runtime.json override) -> fast NEON top-k=40, top_p=0.95, repeat=1.1, random seed.
    {
        const mobiinfer::RuntimeSamplingOverride none{};
        const auto eff = mobiinfer::resolve_effective_sampling(0.6f, none);
        CHECK(!eff.greedy, "0.6 is interactive (non-greedy)");
        CHECK(std::fabs(eff.temp - 0.6f) < 1e-6f, "interactive temp=0.6");
        CHECK(eff.top_k == 40, "interactive top_k=40 for NEON 248K fast sampler");
        CHECK(std::fabs(eff.top_p - 0.95f) < 1e-6f, "interactive top_p=0.95");
        CHECK(std::fabs(eff.penalty_repeat - 1.1f) < 1e-6f, "interactive repeat_penalty=1.1");
        CHECK(eff.seed == mobiinfer::kSamplingRandomSeed, "interactive uses random seed");
    }

    // 3. Greedy sampling (UI 0.0, no runtime.json override) -> exact deterministic argmax (top_k=1, repeat=1.0, seed=42).
    {
        const mobiinfer::RuntimeSamplingOverride none{};
        const auto eff = mobiinfer::resolve_effective_sampling(0.0f, none);
        CHECK(eff.greedy, "0.0 is greedy");
        CHECK(eff.temp == 0.0f, "greedy temp=0.0");
        CHECK(eff.top_k == 1, "greedy top_k=1");
        CHECK(std::fabs(eff.top_p - 1.0f) < 1e-6f, "greedy top_p=1.0");
        CHECK(std::fabs(eff.penalty_repeat - 1.0f) < 1e-6f, "greedy repeat_penalty=1.0");
        CHECK(eff.seed == 42u, "greedy seed=42");
    }

    // 4. Explicit runtime.json "temperature": 0.0, "seed": 42 (benchmark format) beats UI temp 0.6!
    {
        const auto cfg = nlohmann::json::parse(R"({"temperature": 0.0, "seed": 42, "max_tokens": 128})");
        const auto rt = mobiinfer::parse_runtime_sampling_override(cfg);
        CHECK(rt.has_temp && rt.temp == 0.0f, "runtime.json temperature=0.0 parsed");
        CHECK(rt.has_seed && rt.seed == 42u, "runtime.json seed=42 parsed");
        const auto eff = mobiinfer::resolve_effective_sampling(0.6f, rt);
        CHECK(eff.greedy && eff.temp == 0.0f && eff.top_k == 1 && eff.seed == 42u,
              "runtime.json temperature=0.0 overrides UI 0.6 for bit-exact benchmarks");
    }

    // 5. Explicit runtime.json "temp" key takes precedence over UI 0.0 (and over "temperature" if both present).
    {
        const auto cfg = nlohmann::json::parse(R"({"temp": 0.8, "temperature": 0.0, "seed": 777})");
        const auto rt = mobiinfer::parse_runtime_sampling_override(cfg);
        CHECK(rt.has_temp && std::fabs(rt.temp - 0.8f) < 1e-6f, "runtime.json temp takes precedence over temperature");
        CHECK(rt.has_seed && rt.seed == 777u, "runtime.json explicit seed=777 parsed");
        const auto eff = mobiinfer::resolve_effective_sampling(0.0f, rt);
        CHECK(!eff.greedy && std::fabs(eff.temp - 0.8f) < 1e-6f && eff.top_k == 40 && eff.seed == 777u,
              "runtime.json temp=0.8 overrides UI 0.0 with explicit seed");
    }

    // 6. runtime.json without temp leaves UI temperature active (while honoring seed=-1 -> random if set).
    {
        const auto cfg = nlohmann::json::parse(R"({"max_tokens": 256, "label": "smoke"})");
        const auto rt = mobiinfer::parse_runtime_sampling_override(cfg);
        CHECK(!rt.has_temp && !rt.has_seed, "runtime.json without temp/seed has no override");
        const auto eff = mobiinfer::resolve_effective_sampling(1.2f, rt);
        CHECK(!eff.greedy && std::fabs(eff.temp - 1.2f) < 1e-6f && eff.seed == mobiinfer::kSamplingRandomSeed,
              "UI temp 1.2 applies when runtime.json omits temp");
    }

    // 7. File-based load_runtime_sampling_override round-trip + malformed JSON graceful fallback.
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() /
            ("mobiinfer_sampling_override_" + std::to_string(::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::filesystem::create_directories(tmp_dir, ec);
        {
            std::ofstream ofs(tmp_dir / "runtime.json");
            ofs << R"({"temperature": 0.0, "seed": 42})";
        }
        std::string err;
        const auto rt = mobiinfer::load_runtime_sampling_override(tmp_dir.string(), &err);
        CHECK(err.empty() && rt.has_temp && rt.temp == 0.0f && rt.has_seed && rt.seed == 42u,
              "load_runtime_sampling_override reads runtime.json cleanly");
        {
            std::ofstream ofs(tmp_dir / "runtime.json");
            ofs << "{broken json";
        }
        const auto bad = mobiinfer::load_runtime_sampling_override(tmp_dir.string(), &err);
        CHECK(!err.empty() && !bad.has_temp && !bad.has_seed,
              "malformed runtime.json returns empty override and error string");
        {
            std::ofstream ofs(tmp_dir / "runtime.json", std::ios::binary);
            std::string oversized(mobiinfer::kMaxSamplingRuntimeJsonBytes + 32, ' ');
            ofs.write(oversized.data(), static_cast<std::streamsize>(oversized.size()));
        }
        const auto huge = mobiinfer::load_runtime_sampling_override(tmp_dir.string(), &err);
        CHECK(!err.empty() && !huge.has_temp && !huge.has_seed,
              "oversized runtime.json rejected by 256 KiB streaming cap");
        std::filesystem::remove_all(tmp_dir, ec);
    }

    // 8. Neutral OpenAI Local API server baseline never pins top_k=1 or repeat_penalty=1.1.
    {
        const mobiinfer::RuntimeSamplingOverride none{};
        const auto base_greedy = mobiinfer::resolve_server_baseline_sampling(0.0f, none);
        CHECK(base_greedy.temp == 0.0f, "server baseline keeps temp=0.0 when UI is 0.0");
        CHECK(base_greedy.top_k == 40, "server baseline never stamps top_k=1 onto OpenAI clients");
        CHECK(std::fabs(base_greedy.top_p - 0.95f) < 1e-6f, "server baseline keeps top_p=0.95");
        CHECK(std::fabs(base_greedy.penalty_repeat - 1.0f) < 1e-6f,
              "server baseline keeps repeat_penalty=1.0 so external temp=0 hits fast_greedy");
        CHECK(base_greedy.seed == mobiinfer::kSamplingRandomSeed,
              "server baseline uses random seed when runtime.json omits seed");

        const auto base_default = mobiinfer::resolve_server_baseline_sampling(0.6f, none);
        CHECK(std::fabs(base_default.temp - 0.6f) < 1e-6f, "server baseline keeps temp=0.6 when UI is 0.6");
        CHECK(base_default.top_k == 40 && std::fabs(base_default.penalty_repeat - 1.0f) < 1e-6f,
              "server baseline keeps top_k=40 and neutral repeat_penalty=1.0");
        CHECK(base_default.seed == mobiinfer::kSamplingRandomSeed,
              "server baseline keeps random seed for default 0.6");

        const auto rt = mobiinfer::parse_runtime_sampling_override(
            nlohmann::json::parse(R"({"temperature": 0.0, "seed": 42})"));
        const auto base_rt = mobiinfer::resolve_server_baseline_sampling(0.6f, rt);
        CHECK(base_rt.temp == 0.0f && base_rt.top_k == 40 &&
                  std::fabs(base_rt.penalty_repeat - 1.0f) < 1e-6f && base_rt.seed == 42u,
              "server baseline honors explicit runtime.json temp/seed while remaining OpenAI-neutral");
    }
}

static void test_pf_probation_default_gating() {
    // PF_PROBATION is default-enabled only when BOTH EXPERT_READY=1 and prefetch > 0.
    CHECK(!mobiinfer::should_default_enable_pf_probation(false, 0),
          "pf_probation off when ready=0, prefetch=0");
    CHECK(!mobiinfer::should_default_enable_pf_probation(false, 16),
          "pf_probation off when ready=0, prefetch=16");
    CHECK(!mobiinfer::should_default_enable_pf_probation(true, 0),
          "pf_probation off by default when ready=1, prefetch=0");
    CHECK(!mobiinfer::should_default_enable_pf_probation(true, -1),
          "pf_probation off by default when ready=1, prefetch<0");
    CHECK(mobiinfer::should_default_enable_pf_probation(true, 8),
          "pf_probation on by default when ready=1, prefetch=8");
    CHECK(mobiinfer::should_default_enable_pf_probation(true, 16),
          "pf_probation on by default when ready=1, prefetch=16");
}

static void test_local_api_telemetry_ring_timings_and_reset() {
    mobiinfer::LocalApiTelemetry tel;
    tel.mark_started(1'000'000);

    // 1. Fast-path timings extraction (skips normal chunks, extracts non-stream & SSE final chunk).
    {
        mobiinfer::LocalApiTimings t;
        CHECK(!mobiinfer::extract_timings_from_json_payload(
            R"(data: {"choices":[{"delta":{"content":"hello"}}]})" "\n\n", t),
            "normal SSE token chunk bypasses timings parse");
        CHECK(!t.present, "timings not set on token chunk");

        CHECK(mobiinfer::extract_timings_from_json_payload(
            R"({"id":"cmpl-1","timings":{"cache_n":256,"prompt_n":128,"prompt_ms":410.5,"predicted_n":64,"predicted_ms":985.8,"prompt_per_second":312.45,"predicted_per_second":64.92}})", t),
            "non-stream JSON timings extracted");
        CHECK(t.present && t.cached_tokens == 256 && t.prompt_tokens == 128 && t.gen_tokens == 64, "non-stream token counts");
        CHECK(std::fabs(t.prompt_ms - 410.5) < 1e-6 && std::fabs(t.decode_ms - 985.8) < 1e-6, "non-stream wall-clock ms");
        CHECK(std::fabs(t.prefill_tps - 312.45) < 1e-6 && std::fabs(t.decode_tps - 64.92) < 1e-6, "non-stream rates");

        mobiinfer::LocalApiTimings sse_t;
        const std::string sse_chunk =
            "data: {\"choices\":[],\"timings\":{\"cache_n\":4095,\"prompt_n\":1,\"prompt_ms\":220.0,\"predicted_n\":200,"
            "\"predicted_ms\":2764.7,\"prompt_per_second\":4.55,\"predicted_per_second\":72.34}}\n\n"
            "data: [DONE]\n\n";
        CHECK(mobiinfer::extract_timings_from_json_payload(sse_chunk, sse_t), "SSE final chunk timings extracted");
        CHECK(sse_t.present && sse_t.cached_tokens == 4095 && sse_t.prompt_tokens == 1 && sse_t.gen_tokens == 200, "SSE token counts");
        CHECK(std::fabs(sse_t.prompt_ms - 220.0) < 1e-6 && std::fabs(sse_t.decode_ms - 2764.7) < 1e-6, "SSE wall-clock ms");
        CHECK(std::fabs(sse_t.decode_tps - 72.34) < 1e-6, "SSE decode_tps");
    }

    // 2. 401 tracking + ring buffer wrap-around beyond 16 entries (newest-first).
    {
        mobiinfer::LocalApiRequestRecord unauth;
        unauth.timestamp_ms = 1'001'000;
        unauth.method = "POST";
        unauth.path = "/v1/chat/completions";
        unauth.remote_addr = "192.0.2.50";
        unauth.status_code = 401;
        unauth.duration_ms = 1;
        tel.record_request(unauth);

        for (int i = 1; i <= 18; ++i) {
            mobiinfer::LocalApiRequestRecord rec;
            rec.timestamp_ms = 1'001'000 + i * 1000;
            rec.method = (i == 18) ? "GET" : "POST";
            rec.path = (i == 18) ? "/v1/models" : "/v1/chat/completions";
            rec.remote_addr = "127.0.0.1";
            rec.status_code = 200;
            rec.duration_ms = 500 + i;
            if (i != 18) {
                rec.cached_tokens = 200 + i;
                rec.prompt_tokens = 100 + i;
                rec.gen_tokens = 50 + i;
                rec.prefill_tps = 300.0 + i;
                rec.decode_tps = 60.0 + i * 0.5;
            }
            tel.record_request(rec);
        }

        mobiinfer::LocalApiTelemetryContext ctx;
        ctx.ready = true;
        ctx.moe_slots_cur = 160;
        ctx.moe_slots_max = 160;
        ctx.mem_available_mb = 4096;
        ctx.model_id = "minicpm5-15b";
        ctx.endpoint = "http://127.0.0.1:8080/v1";
        ctx.lan_enabled = false;

        const auto parsed = nlohmann::json::parse(tel.to_json(ctx, 1'045'000));
        CHECK(parsed.at("total_requests") == 19, "total_requests counts all 19 external requests");
        CHECK(parsed.at("total_errors") == 1, "total_errors counts 401 rejection");
        CHECK(parsed.at("uptime_sec") == 45, "uptime_sec computed from started_epoch_ms");
        CHECK(parsed.at("last_status_code") == 200, "last_status_code from latest request");
        // Latest request #18 was GET /v1/models (0 tokens): last decode_tps must preserve #17 (68.5 tok/s).
        CHECK(std::fabs(parsed.at("last_decode_tps").get<double>() - 68.5) < 1e-6,
            "metadata poll preserves last inference decode_tps");
        CHECK(parsed.at("moe_slots_cur") == 160 && parsed.at("moe_slots_max") == 160, "moe slots serialized");
        CHECK(parsed.at("mem_available_mb") == 4096, "mem_available_mb serialized");
        const auto & recent = parsed.at("recent");
        CHECK(recent.size() == mobiinfer::LocalApiTelemetry::kMaxRecentRecords, "ring buffer capped at 16 entries");
        CHECK(recent.at(0).at("path") == "/v1/models", "ring newest-first index 0 is #18");
        CHECK(recent.at(1).at("path") == "/v1/chat/completions" &&
              recent.at(1).at("cached_tokens") == 217 &&
              recent.at(1).at("gen_tokens") == 67,
            "ring newest-first index 1 is #17 with cached_tokens");
        CHECK(recent.at(15).at("duration_ms") == 503, "oldest retained entry is #3 after 19 total");
    }

    // 3. Reset clears counters & ring buffer while keeping active_external_requests & uptime intact.
    {
        tel.on_external_request_begin();
        tel.reset();
        const auto sum_during = tel.read_summary_atomics(1'050'000);
        CHECK(sum_during.active_external == 1, "reset preserves live active_external");
        CHECK(sum_during.total_requests == 0 && sum_during.total_errors == 0, "reset clears totals");
        CHECK(sum_during.last_status_code == 0 && sum_during.uptime_sec == 50, "reset clears last status, keeps uptime");
        CHECK(tel.recent_records_newest_first().empty(), "reset clears ring buffer");

        tel.on_external_request_end();
        tel.on_external_request_end(); // extra end clamps safely at 0
        CHECK(tel.read_summary_atomics(1'050'000).active_external == 0, "active_external clamps at 0");
    }

    // 4. End-to-end external 401 auth rejection flow preserves last decode_tps
    //    and records an error row in recent history (regression for wrong-key diagnostics).
    {
        mobiinfer::LocalApiTelemetry auth_tel;
        auth_tel.mark_started(2'000'000);

        mobiinfer::LocalApiRequestRecord ok_chat;
        ok_chat.timestamp_ms = 2'001'000;
        ok_chat.method = "POST";
        ok_chat.path = "/v1/chat/completions";
        ok_chat.remote_addr = "127.0.0.1";
        ok_chat.status_code = 200;
        ok_chat.duration_ms = 1200;
        ok_chat.prompt_tokens = 128;
        ok_chat.gen_tokens = 64;
        ok_chat.prefill_tps = 210.5;
        ok_chat.decode_tps = 55.2;
        auth_tel.record_request(ok_chat);

        const std::map<std::string, std::string> bad_headers = {
            {"Authorization", "Bearer wrong-key"},
            {"Host", "127.0.0.1:8080"},
        };
        const auto verdict = mobiinfer::classify_http_request_auth(
            bad_headers, "127.0.0.1", mobiinfer::LocalApiKeyVerifier("secret-key"), "internal-tok", /*loopback_only=*/true);
        CHECK(!verdict.authorized && !verdict.is_internal_app, "wrong API key rejected as external 401");
        if (!verdict.authorized) {
            mobiinfer::LocalApiRequestRecord unauth;
            unauth.timestamp_ms = 2'002'000;
            unauth.method = "POST";
            unauth.path = "/v1/chat/completions";
            unauth.remote_addr = "127.0.0.1";
            unauth.status_code = 401;
            unauth.duration_ms = 0;
            auth_tel.record_request(unauth);
        }

        mobiinfer::LocalApiTelemetryContext ctx;
        ctx.ready = true;
        const auto parsed = nlohmann::json::parse(auth_tel.to_json(ctx, 2'005'000));
        CHECK(parsed.at("total_requests") == 2, "401 rejection increments total_requests");
        CHECK(parsed.at("total_errors") == 1, "401 rejection increments total_errors");
        CHECK(parsed.at("last_status_code") == 401, "401 becomes last_status_code");
        CHECK(std::fabs(parsed.at("last_decode_tps").get<double>() - 55.2) < 1e-6,
            "401 rejection preserves prior decode_tps");
        CHECK(parsed.at("recent").size() == 2, "recent contains both 401 and prior 200");
        CHECK(parsed.at("recent").at(0).at("status") == 401 &&
              parsed.at("recent").at(0).at("path") == "/v1/chat/completions",
            "newest recent entry is the 401 rejection");
    }
}

static void test_android_cache_ram_mib_policy() {
    // Default on Android disables the unbounded 8 GiB server_prompt_cache.
    CHECK(mobiinfer::resolve_android_cache_ram_mib(false, 0, -1) == 0,
          "Android default cache_ram_mib is 0");
    // Explicit runtime.json override enables bounded RAM prompt cache.
    CHECK(mobiinfer::resolve_android_cache_ram_mib(true, 256, -1) == 256,
          "runtime.json cache_ram_mib=256 honored");
    CHECK(mobiinfer::resolve_android_cache_ram_mib(true, -128, -1) == 0,
          "negative runtime.json cache_ram_mib clamped to 0");
    // Android debug property overrides runtime.json (including disabling via 0).
    CHECK(mobiinfer::resolve_android_cache_ram_mib(true, 256, 0) == 0,
          "debug.mobiinfer.cache_ram_mib=0 overrides runtime.json");
    CHECK(mobiinfer::resolve_android_cache_ram_mib(false, 0, 512) == 512,
          "debug.mobiinfer.cache_ram_mib=512 enables RAM prompt cache");
}

static void test_kmp_affinity_init_policy() {
    mobiinfer::ScopedEnvGuard restore;
    restore.track("KMP_AFFINITY");

    // 1. Unset env + empty property -> defaults to "disabled" on all Android SoCs.
    ::unsetenv("KMP_AFFINITY");
    CHECK(mobiinfer::android_apply_kmp_affinity_init_value("") == "disabled",
          "KMP_AFFINITY defaults to disabled when unset");
    CHECK(mobiinfer::android_env_get_string("KMP_AFFINITY") == "disabled",
          "KMP_AFFINITY env set to disabled");

    // 2. Pre-existing env preserved when property is empty.
    ::setenv("KMP_AFFINITY", "compact", 1);
    CHECK(mobiinfer::android_apply_kmp_affinity_init_value("") == "compact",
          "pre-existing KMP_AFFINITY preserved when property empty");
    CHECK(mobiinfer::android_env_get_string("KMP_AFFINITY") == "compact",
          "pre-existing KMP_AFFINITY unchanged");

    // 3. Explicit property overrides both default and pre-existing env.
    CHECK(mobiinfer::android_apply_kmp_affinity_init_value("none") == "none",
          "debug.mobiinfer.kmp_affinity overrides existing env");
    CHECK(mobiinfer::android_env_get_string("KMP_AFFINITY") == "none",
          "KMP_AFFINITY updated to property value");

    // 4. Literal "unset" clears KMP_AFFINITY to restore libomp default probing.
    CHECK(mobiinfer::android_apply_kmp_affinity_init_value("unset") == "(unset)",
          "debug.mobiinfer.kmp_affinity=unset clears KMP_AFFINITY");
    CHECK(!mobiinfer::android_env_is_set("KMP_AFFINITY"),
          "KMP_AFFINITY is unset after literal unset override");
}

static void test_dense_server_first_flag_policy() {
    // Default off when neither Kotlin flag nor debug property opts in.
    CHECK(!mobiinfer::resolve_dense_server_first_enabled(false, ""),
          "dense_server_first defaults to false");
    // Kotlin opt-in enables when property is unset.
    CHECK(mobiinfer::resolve_dense_server_first_enabled(true, ""),
          "dense_server_first honors Kotlin opt-in when property unset");
    // Truthy debug property overrides Kotlin false.
    CHECK(mobiinfer::resolve_dense_server_first_enabled(false, "1"),
          "debug.mobiinfer.dense_server_first=1 enables dense server-first");
    CHECK(mobiinfer::resolve_dense_server_first_enabled(false, "true"),
          "debug.mobiinfer.dense_server_first=true enables dense server-first");
    // Explicit falsy debug property overrides Kotlin true.
    CHECK(!mobiinfer::resolve_dense_server_first_enabled(true, "0"),
          "debug.mobiinfer.dense_server_first=0 forces dense server-first off");
    CHECK(!mobiinfer::resolve_dense_server_first_enabled(true, "false"),
          "debug.mobiinfer.dense_server_first=false forces dense server-first off");
    CHECK(!mobiinfer::resolve_dense_server_first_enabled(true, "off"),
          "debug.mobiinfer.dense_server_first=off forces dense server-first off");
}

static void test_normalize_dense_backend_code() {
    CHECK(mobiinfer::normalize_dense_backend_code("NPU_HEXAGON") == "hexagon",
          "NPU_HEXAGON normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("npu_hexagon") == "hexagon",
          "npu_hexagon normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("Npu_Hexagon") == "hexagon",
          "Npu_Hexagon normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("hexagon") == "hexagon",
          "hexagon normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("HEXAGON") == "hexagon",
          "HEXAGON normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code(" hexagon ") == "hexagon",
          "whitespace-padded hexagon normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("NPU_HEXAGON\n") == "hexagon",
          "newline-padded NPU_HEXAGON normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("htp") == "hexagon",
          "htp normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("HTP") == "hexagon",
          "HTP normalizes to hexagon");
    CHECK(mobiinfer::normalize_dense_backend_code("GPU_VULKAN") == "vulkan",
          "GPU_VULKAN normalizes to vulkan");
    CHECK(mobiinfer::normalize_dense_backend_code("gpu_vulkan") == "vulkan",
          "gpu_vulkan normalizes to vulkan");
    CHECK(mobiinfer::normalize_dense_backend_code("vulkan") == "vulkan",
          "vulkan normalizes to vulkan");
    CHECK(mobiinfer::normalize_dense_backend_code("VULKAN") == "vulkan",
          "VULKAN normalizes to vulkan");
    CHECK(mobiinfer::normalize_dense_backend_code(" vulkan\t") == "vulkan",
          "tab-padded vulkan normalizes to vulkan");
    CHECK(mobiinfer::normalize_dense_backend_code("CPU") == "cpu",
          "CPU normalizes to cpu");
    CHECK(mobiinfer::normalize_dense_backend_code("cpu") == "cpu",
          "cpu normalizes to cpu");
    CHECK(mobiinfer::normalize_dense_backend_code("") == "cpu",
          "empty backend code normalizes to cpu");
    CHECK(mobiinfer::normalize_dense_backend_code("   ") == "cpu",
          "whitespace-only backend code normalizes to cpu");
    CHECK(mobiinfer::normalize_dense_backend_code("\x80\xff") == "cpu",
          "high-bit bytes normalize safely to cpu");
    CHECK(mobiinfer::normalize_dense_backend_code("unknown") == "cpu",
          "unknown backend code normalizes to cpu");
}

static void test_adsp_search_path_merge() {
    // Empty existing path gets prepend_dir first + default fallbacks.
    const std::string m1 = mobiinfer::android_merge_search_path("/app/lib/arm64", "");
    CHECK(m1 == "/app/lib/arm64;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp",
          "fresh ADSP merge places app dir first followed by defaults");

    // Re-merging with the same dir is idempotent (no duplicates).
    const std::string m2 = mobiinfer::android_merge_search_path("/app/lib/arm64", m1);
    CHECK(m2 == m1, "idempotent ADSP merge produces identical string");

    // Merging preserves custom vendor/OEM dirs while moving prepend_dir to front.
    const std::string m3 = mobiinfer::android_merge_search_path(
        "/app/lib/arm64", "/custom/dsp;/vendor/lib/rfsa/adsp;/app/lib/arm64;; ");
    CHECK(m3 == "/app/lib/arm64;/custom/dsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp",
          "merge deduplicates and keeps custom dir");

    // Process env roundtrip via ScopedEnvGuard does not leak, and repeated calls
    // with the same prepend_dir are strictly idempotent (no environ mutation).
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.set("ADSP_LIBRARY_PATH", "/oem/adsp;/vendor/lib/rfsa/adsp");
        const std::string merged = mobiinfer::android_ensure_adsp_library_path("/data/app/lib64");
        CHECK(merged.rfind("/data/app/lib64;/oem/adsp;/vendor/lib/rfsa/adsp", 0) == 0,
              "android_ensure_adsp_library_path prepends and preserves existing");
        CHECK(env_equals("ADSP_LIBRARY_PATH", merged.c_str()),
              "ADSP_LIBRARY_PATH updated in process env");

        const char * ptr_before = std::getenv("ADSP_LIBRARY_PATH");
        const std::string merged_again = mobiinfer::android_ensure_adsp_library_path("/data/app/lib64");
        const char * ptr_after = std::getenv("ADSP_LIBRARY_PATH");
        CHECK(merged_again == merged,
              "repeated android_ensure_adsp_library_path returns identical string");
        CHECK(ptr_before != nullptr && ptr_after == ptr_before,
              "repeated android_ensure_adsp_library_path skips setenv when unchanged");
    }
}

static int g_mock_kmp_bt = 0;
static std::vector<int> g_mock_kmp_bt_log;
static void mock_kmp_set_bt(int ms) {
    g_mock_kmp_bt = ms;
    g_mock_kmp_bt_log.push_back(ms);
}
static int mock_kmp_get_bt() {
    return g_mock_kmp_bt;
}

static void test_openmp_blocktime_and_dense_cpu_policy() {
    // 1. Process-init KMP_BLOCKTIME policy:
    //    Default (unset) sets KMP_BLOCKTIME=0 WITHOUT OMP_WAIT_POLICY=PASSIVE so
    //    pure-CPU compute scopes and poll>0 threadpools can engage bounded spinning.
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.unset("KMP_BLOCKTIME");
        guard.unset("OMP_WAIT_POLICY");
        const auto pol = mobiinfer::android_apply_kmp_blocktime_init_value("");
        CHECK(pol.blocktime_env == "0" && pol.blocktime_ms == 0, "default KMP_BLOCKTIME is 0");
        CHECK(!pol.set_passive_wait_policy, "default init does not lock OMP_WAIT_POLICY=PASSIVE");
        CHECK(!pol.explicit_override, "default init is not marked explicit override");
        CHECK(env_equals("KMP_BLOCKTIME", "0"), "KMP_BLOCKTIME=0 set in env");
        CHECK(env_equals("OMP_WAIT_POLICY", nullptr), "OMP_WAIT_POLICY left unset by default");
    }
    // Explicit "0" override keeps legacy strict PASSIVE mode.
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.unset("KMP_BLOCKTIME");
        guard.unset("OMP_WAIT_POLICY");
        const auto pol = mobiinfer::android_apply_kmp_blocktime_init_value("0");
        CHECK(pol.explicit_override && pol.blocktime_ms == 0 && pol.set_passive_wait_policy,
              "explicit 0 override enables strict PASSIVE mode");
        CHECK(env_equals("KMP_BLOCKTIME", "0"), "KMP_BLOCKTIME=0 set");
        CHECK(env_equals("OMP_WAIT_POLICY", "PASSIVE"), "OMP_WAIT_POLICY=PASSIVE set on explicit 0");
    }
    // Explicit positive override sets custom blocktime without PASSIVE.
    {
        mobiinfer::ScopedEnvGuard guard;
        guard.unset("KMP_BLOCKTIME");
        guard.unset("OMP_WAIT_POLICY");
        const auto pol = mobiinfer::android_apply_kmp_blocktime_init_value("50");
        CHECK(pol.explicit_override && pol.blocktime_ms == 50 && !pol.set_passive_wait_policy,
              "explicit 50 override keeps non-passive mode");
        CHECK(env_equals("KMP_BLOCKTIME", "50"), "KMP_BLOCKTIME=50 set");
        CHECK(env_equals("OMP_WAIT_POLICY", nullptr), "OMP_WAIT_POLICY stays unset for 50");
    }

    // 2. Dense embedded-server CPU threadpool policy:
    //    Pure CPU gets poll=3 and NEVER pins off Prime cores; HTP/Vulkan stay poll=0 + non-prime.
    {
        const auto cpu_pol = mobiinfer::android_resolve_dense_cpu_thread_policy("cpu", "");
        CHECK(cpu_pol.n_threads == 4 && cpu_pol.poll == 3 && !cpu_pol.pin_non_prime,
              "dense CPU defaults to poll=3 and allows Prime cores");

        const auto htp_pol = mobiinfer::android_resolve_dense_cpu_thread_policy("hexagon", "");
        CHECK(htp_pol.n_threads == 4 && htp_pol.poll == 0 && htp_pol.pin_non_prime,
              "dense Hexagon keeps poll=0 and non-prime pinning");

        const auto vk_pol = mobiinfer::android_resolve_dense_cpu_thread_policy("vulkan", "");
        CHECK(vk_pol.n_threads == 4 && vk_pol.poll == 0 && vk_pol.pin_non_prime,
              "dense Vulkan keeps poll=0 and non-prime pinning");

        const auto cpu_override = mobiinfer::android_resolve_dense_cpu_thread_policy("cpu", "0");
        CHECK(cpu_override.poll == 0 && !cpu_override.pin_non_prime,
              "explicit debug.mobiinfer.cpu_poll=0 overrides CPU poll");

        using mobiinfer::android_worker_blocktime_ms;
        using mobiinfer::kAndroidCpuActiveKmpBlocktimeMs;
        CHECK(android_worker_blocktime_ms(cpu_pol, false, nullptr) == 1,
              "the embedded CPU worker uses a one millisecond wait");
        CHECK(android_worker_blocktime_ms(cpu_override, false, nullptr) == 0,
              "explicit cpu_poll=0 disables the embedded worker override");
        CHECK(android_worker_blocktime_ms(cpu_pol, true, nullptr) == 0,
              "an explicit process blocktime is preserved");
        CHECK(android_worker_blocktime_ms(cpu_pol, false, "  pASsIVe\t") == 0 &&
              !mobiinfer::android_openmp_can_spin(false, "PASSIVE"),
              "passive policy disables the worker and legacy guards");
        CHECK(android_worker_blocktime_ms(cpu_pol, false, nullptr) == kAndroidCpuActiveKmpBlocktimeMs &&
              kAndroidCpuActiveKmpBlocktimeMs == 1,
              "dense worker and JNI share a 1 ms default spin limit");
        CHECK(android_worker_blocktime_ms(cpu_pol, false, "ACTIVE") == 1 &&
              !ggml_openmp_wait_is_passive("passive-extra"),
              "only a complete passive value disables the wait");
        CHECK(android_worker_blocktime_ms(htp_pol, false, nullptr) == 0 &&
              android_worker_blocktime_ms(vk_pol, false, nullptr) == 0 &&
              android_worker_blocktime_ms(mobiinfer::android_resolve_dense_cpu_thread_policy(
                  "hexagon", "50"), false, nullptr) == 0,
              "co-resident workers do not opt in, even with a positive poll override");
        CHECK(ggml_openmp_poll_to_blocktime_ms(0) == 0 &&
              ggml_openmp_poll_to_blocktime_ms(1) == 1 &&
              ggml_openmp_poll_to_blocktime_ms(50) == 20 &&
              ggml_openmp_poll_to_blocktime_ms(UINT32_MAX) == 40,
              "attached and embedded workers share a bounded poll conversion");

        const auto clamped_hi = mobiinfer::android_resolve_dense_cpu_thread_policy("cpu", "250");
        CHECK(clamped_hi.poll == 100, "cpu_poll clamped to 100");
    }

    // 3. RAII ScopedOpenmpBlocktime: active raises to 20ms and restores 0ms on exit / unwind;
    //    inactive (HTP/Vulkan or explicit override) is a strict no-op.
    g_mock_kmp_bt = 0;
    g_mock_kmp_bt_log.clear();
    {
        mobiinfer::ScopedOpenmpBlocktime inactive(
            /*active=*/false, mobiinfer::kAndroidCpuActiveKmpBlocktimeMs, 0,
            mock_kmp_set_bt, mock_kmp_get_bt);
        CHECK(!inactive.engaged() && g_mock_kmp_bt == 0 && g_mock_kmp_bt_log.empty(),
              "inactive ScopedOpenmpBlocktime does not touch blocktime");
    }
    {
        mobiinfer::ScopedOpenmpBlocktime active(
            /*active=*/true, mobiinfer::kAndroidCpuActiveKmpBlocktimeMs, 0,
            mock_kmp_set_bt, mock_kmp_get_bt);
        CHECK(active.engaged() && g_mock_kmp_bt == mobiinfer::kAndroidCpuActiveKmpBlocktimeMs,
              "active ScopedOpenmpBlocktime raises blocktime to 20ms");
        // Nested guard sees blocktime is already 20ms and avoids redundant setter calls.
        mobiinfer::ScopedOpenmpBlocktime nested(
            /*active=*/true, mobiinfer::kAndroidCpuActiveKmpBlocktimeMs, 0,
            mock_kmp_set_bt, mock_kmp_get_bt);
        CHECK(!nested.engaged(), "nested ScopedOpenmpBlocktime is a no-op when already active");
    }
    CHECK(g_mock_kmp_bt == 0, "ScopedOpenmpBlocktime restores 0ms idle blocktime on exit");
    CHECK(g_mock_kmp_bt_log.size() == 2 &&
          g_mock_kmp_bt_log[0] == mobiinfer::kAndroidCpuActiveKmpBlocktimeMs &&
          g_mock_kmp_bt_log[1] == 0,
          "ScopedOpenmpBlocktime makes exactly one raise + one restore call");

    // The server worker can inherit an existing per-thread override even
    // when there is no Android system property or attached ggml threadpool.
    g_mock_kmp_bt = 7;
    g_mock_kmp_bt_log.clear();
    {
        mobiinfer::ScopedOpenmpBlocktime worker(true, 1, 0, mock_kmp_set_bt, mock_kmp_get_bt);
        CHECK(!worker.engaged() && g_mock_kmp_bt == 7, "preserve inherited worker blocktime");
    }
    CHECK(g_mock_kmp_bt_log.empty(), "an inherited override needs no setter or restore");

    // Exception unwind also restores 0ms cleanly.
    g_mock_kmp_bt = 0;
    bool caught = false;
    try {
        mobiinfer::ScopedOpenmpBlocktime active(
            /*active=*/true, mobiinfer::kAndroidCpuActiveKmpBlocktimeMs, 0,
            mock_kmp_set_bt, mock_kmp_get_bt);
        CHECK(g_mock_kmp_bt == mobiinfer::kAndroidCpuActiveKmpBlocktimeMs,
              "active inside throwing scope");
        throw std::runtime_error("simulated decode error");
    } catch (const std::runtime_error &) {
        caught = true;
    }
    CHECK(caught && g_mock_kmp_bt == 0, "ScopedOpenmpBlocktime restores 0ms on exception unwind");
}

static void test_unified_prop_registry_snapshots() {
    auto make_reader = [](const std::unordered_map<std::string, std::string> & kv) {
        return [&kv](const char * prop) -> std::string {
            const auto it = kv.find(prop);
            return it != kv.end() ? it->second : std::string();
        };
    };

    // 1. Common & MoE runtime overrides: valid values, bounds clamping/rejection, tri-bools.
    {
        const std::unordered_map<std::string, std::string> props = {
            { mobiinfer::prop_keys::kUbatch,           "256" },
            { mobiinfer::prop_keys::kKvType,           "q8_0" },
            { mobiinfer::prop_keys::kKvsnap,           "false" },
            { mobiinfer::prop_keys::kCacheRamMib,      "0" },
            { mobiinfer::prop_keys::kDraftNMax,        "5" },
            { mobiinfer::prop_keys::kDraftPMin,        "0.25" },
            { mobiinfer::prop_keys::kCacheSlots,       "128" },
            { mobiinfer::prop_keys::kDraftKvType,      "f16" },
            { mobiinfer::prop_keys::kKvsnapMaxEntries, "6" },
            { mobiinfer::prop_keys::kKvsnapMaxMb,      "512" },
            { mobiinfer::prop_keys::kKvsnapDir,        "/tmp/snap" },
            { mobiinfer::prop_keys::kDynamicWindow,    "unset" },
        };
        const auto moe = mobiinfer::read_android_moe_runtime_props(make_reader(props));
        CHECK(moe.common.ubatch == 256, "registry ubatch=256 parsed");
        CHECK(moe.common.kv_type == "q8_0", "registry kv_type parsed");
        CHECK(moe.common.has_kvsnap && !moe.common.kvsnap, "registry kvsnap=false parsed");
        CHECK(moe.common.cache_ram_mib == 0, "registry cache_ram_mib=0 accepted");
        CHECK(moe.draft_n_max == 5, "registry draft_n_max=5 parsed");
        CHECK(std::fabs(moe.draft_p_min - 0.25f) < 1e-6f, "registry draft_p_min=0.25 parsed");
        CHECK(moe.cache_slots == 128, "registry cache_slots=128 parsed");
        CHECK(moe.draft_kv_type == "f16", "registry draft_kv_type parsed");
        CHECK(moe.kvsnap_max_entries == 6, "registry kvsnap_max_entries=6 parsed");
        CHECK(moe.kvsnap_max_mb == 512, "registry kvsnap_max_mb=512 parsed");
        CHECK(moe.kvsnap_dir == "/tmp/snap", "registry kvsnap_dir parsed");
        CHECK(moe.has_dynamic_window && !moe.dynamic_window, "registry dynamic_window=unset disables");
    }
    // Out-of-range values fall back cleanly.
    {
        const std::unordered_map<std::string, std::string> props = {
            { mobiinfer::prop_keys::kUbatch,           "4" },
            { mobiinfer::prop_keys::kCacheRamMib,      "99999" },
            { mobiinfer::prop_keys::kDraftNMax,        "99" },
            { mobiinfer::prop_keys::kDraftPMin,        "-0.5" },
            { mobiinfer::prop_keys::kCacheSlots,       "2" },
            { mobiinfer::prop_keys::kKvsnapMaxEntries, "0" },
            { mobiinfer::prop_keys::kKvsnapMaxMb,      "2048" },
        };
        const auto moe = mobiinfer::read_android_moe_runtime_props(make_reader(props));
        CHECK(moe.common.ubatch == -1, "out-of-range ubatch ignored");
        CHECK(moe.common.cache_ram_mib == -1, "out-of-range cache_ram_mib ignored");
        CHECK(moe.draft_n_max == -1, "out-of-range draft_n_max ignored");
        CHECK(moe.draft_p_min < 0.0f, "negative draft_p_min ignored");
        CHECK(moe.cache_slots == -1, "out-of-range cache_slots ignored");
        CHECK(moe.kvsnap_max_entries == 0, "out-of-range kvsnap_max_entries ignored");
        CHECK(moe.kvsnap_max_mb == 0, "out-of-range kvsnap_max_mb ignored");
    }

    // 2. ImageGen init & VAE overrides: sd_hexagon_mbuf takes precedence over img_mbuf.
    {
        const std::unordered_map<std::string, std::string> both = {
            { mobiinfer::prop_keys::kSdHexagonMbuf, "512M,1G,4G" },
            { mobiinfer::prop_keys::kImgMbuf,       "256M,512M,2G" },
            { mobiinfer::prop_keys::kImgOppoll,     "1" },
            { mobiinfer::prop_keys::kImgProfile,    "2" },
        };
        const auto ig = mobiinfer::read_android_imagegen_init_props(make_reader(both));
        CHECK(ig.mbuf == "512M,1G,4G", "sd_hexagon_mbuf wins over img_mbuf");
        CHECK(ig.oppoll_raw == "1" && ig.profile_raw == "2", "img oppoll/profile read");

        const std::unordered_map<std::string, std::string> fallback = {
            { mobiinfer::prop_keys::kImgMbuf,          "256M,512M,2G" },
            { mobiinfer::prop_keys::kImgVaeTiling,     "on" },
            { mobiinfer::prop_keys::kImgVaeTileSize,   "384" },
            { mobiinfer::prop_keys::kImgVaeTileOverlap,"0.25" },
            { mobiinfer::prop_keys::kImgCutStride,     "16" },
        };
        const auto r = make_reader(fallback);
        CHECK(mobiinfer::read_android_imagegen_init_props(r).mbuf == "256M,512M,2G",
              "img_mbuf used when sd_hexagon_mbuf absent");
        const auto vae = mobiinfer::read_android_imagegen_vae_props(r);
        CHECK(vae.tiling_raw == "on" && vae.tile_size == 384 && vae.tile_overlap_raw == "0.25",
              "imagegen VAE props parsed");
        CHECK(mobiinfer::read_android_imagegen_cut_stride_prop(r) == "16",
              "imagegen cut_stride prop read");
    }

    // 3. Pressure watermark prop overrides.
    {
        const std::unordered_map<std::string, std::string> props = {
            { mobiinfer::prop_keys::kPressureLowMb,      "1800" },
            { mobiinfer::prop_keys::kPressureHighMb,     "3200" },
            { mobiinfer::prop_keys::kPressureNeedMb,     "0" },
            { mobiinfer::prop_keys::kPressureCooldownMs, "750" },
        };
        const auto pw = mobiinfer::read_android_pressure_props(2500, 3800, 600, 500, make_reader(props));
        CHECK(pw.low_mb == 1800 && pw.high_mb == 3200 && pw.need_mb == 0 && pw.cooldown_ms == 750,
              "pressure watermark props parsed cleanly");
    }
}

static void test_decode_split_and_hybrid_stage2_defaults() {
    // Exact 65% boundary for n_expert=256: 166/256 = 64.84% (<=65% ON) vs 167/256 = 65.23% (>65% hybrid Stage-2)
    CHECK(mobiinfer::should_default_decode_split_io_overlap(true, 1, 166, 256, 8), "E=256 W=166 (64.8%%) enables decode split");
    CHECK(!mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 166, 256, 8), "E=256 W=166 keeps Stage-2 off");
    CHECK(!mobiinfer::should_default_decode_split_io_overlap(true, 1, 167, 256, 8), "E=256 W=167 (65.2%%) disables partial decode split");
    CHECK(mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 167, 256, 8), "E=256 W=167 enables hybrid Stage-2");

    // Partial-resident (W/E <= 65%, e.g. 16 GB SM8750 W=120..160)
    CHECK(mobiinfer::should_default_decode_split_io_overlap(true, 1, 120, 256, 8), "W=120 enables decode split");
    CHECK(mobiinfer::should_default_decode_split_io_overlap(true, 1, 160, 256, 8), "W=160 enables decode split");
    CHECK(!mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 120, 256, 8), "W=120 keeps Stage-2 off");

    // High-residency (65% < W/E < 100%, e.g. 24 GB phones W=180..224)
    CHECK(!mobiinfer::should_default_decode_split_io_overlap(true, 1, 180, 256, 8), "W=180 disables partial decode split");
    CHECK(mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 180, 256, 8), "W=180 enables hybrid Stage-2");
    CHECK(mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 224, 256, 8), "W=224 enables hybrid Stage-2");

    // All-resident (W + prefetch >= E): neither
    CHECK(!mobiinfer::should_default_decode_split_io_overlap(true, 1, 248, 256, 8), "all-resident disables decode split");
    CHECK(!mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 248, 256, 8), "all-resident disables hybrid Stage-2");

    // Non-Qwen4 control, dual-HTP (n_htp=2), and prefetch=0: strictly disabled
    CHECK(!mobiinfer::should_default_decode_split_io_overlap(false, 1, 166, 256, 8), "non-Qwen4 disables decode split");
    CHECK(!mobiinfer::should_default_hybrid_stage2_overlap(false, 1, 167, 256, 8), "non-Qwen4 disables hybrid Stage-2");
    CHECK(!mobiinfer::should_default_decode_split_io_overlap(true, 2, 166, 256, 8), "n_htp=2 disables decode split");
    CHECK(!mobiinfer::should_default_hybrid_stage2_overlap(true, 2, 167, 256, 8), "n_htp=2 disables hybrid Stage-2");
    CHECK(!mobiinfer::should_default_decode_split_io_overlap(true, 1, 166, 256, 0), "prefetch=0 disables decode split");
    CHECK(!mobiinfer::should_default_hybrid_stage2_overlap(true, 1, 167, 256, 0), "prefetch=0 disables hybrid Stage-2");
}

static void test_htp_sessions_property() {
    const auto read = [](const char * value) {
        return mobiinfer::read_android_htp_sessions_prop([value](const char * key) {
            return std::string(std::strcmp(key, "debug.mobiinfer.htp_sessions") == 0 ? value : "");
        });
    };
    CHECK(read("1") == 1, "HTP property selects one session");
    CHECK(read("2") == 2, "HTP property selects two sessions");
    for (const char * raw : { "", "0", "-1", "3", "garbage", "1x", "2.0", "2147483648", "999999999999999999999999" }) {
        CHECK(read(raw) == 0, "HTP property '%s' leaves session count on automatic", raw);
    }
}

static void test_dspine_draft_upper_htp_pin_policy() {
    // Pin compact DFlashSpine and DFlash2 drafts to HTP1 when running a dual/multi-HTP split
    // with a valid HTP1 device, while keeping oversized or non-pin drafts on the default device list.
    CHECK(mobiinfer::should_pin_dspine_draft_to_upper_htp(/*is_dspine=*/true,  /*n_htp=*/2, /*has_htp1=*/true),
          "dspine on 2-HTP with valid HTP1 pins draft to HTP1");
    CHECK(!mobiinfer::should_pin_dspine_draft_to_upper_htp(/*is_dspine=*/true,  /*n_htp=*/1, /*has_htp1=*/true),
          "dspine on 1-HTP stays on default device list");
    CHECK(!mobiinfer::should_pin_dspine_draft_to_upper_htp(/*is_dspine=*/true,  /*n_htp=*/2, /*has_htp1=*/false),
          "dspine without HTP1 stays on default device list");
    CHECK(!mobiinfer::should_pin_dspine_draft_to_upper_htp(/*is_dspine=*/false, /*n_htp=*/2, /*has_htp1=*/true),
          "dspine wrapper returns false when is_dspine=false");

    // Unified pin helper covers both DRAFT_DSPINE (~226 MiB) and DRAFT_DFLASH (~233-431 MiB).
    CHECK(mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/false, /*is_dflash=*/true, /*n_htp=*/2, /*has_htp1=*/true, 233599104LL),
          "DFlash2 Q4_0 on 2-HTP with valid HTP1 pins draft to HTP1");
    CHECK(mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/false, /*is_dflash=*/true, /*n_htp=*/2, /*has_htp1=*/true, 431124608LL),
          "DFlash2 Q8_0 on 2-HTP with valid HTP1 pins draft to HTP1");
    CHECK(mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/true,  /*is_dflash=*/false, /*n_htp=*/2, /*has_htp1=*/true, 236978176LL),
          "DFlashSpine on 2-HTP with valid HTP1 pins draft to HTP1");
    CHECK(!mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/false, /*is_dflash=*/true, /*n_htp=*/1, /*has_htp1=*/true, 233599104LL),
          "DFlash2 on 1-HTP stays on default device list");
    CHECK(!mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/false, /*is_dflash=*/true, /*n_htp=*/2, /*has_htp1=*/false, 233599104LL),
          "DFlash2 without HTP1 stays on default device list");
    CHECK(!mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/false, /*is_dflash=*/false, /*n_htp=*/2, /*has_htp1=*/true, 233599104LL),
          "non-dspine/non-dflash draft (DSpark/EAGLE3) stays on default device list");
    CHECK(!mobiinfer::should_pin_draft_to_upper_htp(/*is_dspine=*/false, /*is_dflash=*/true, /*n_htp=*/2, /*has_htp1=*/true, 900LL * 1024 * 1024),
          "oversized draft > 768 MiB stays on default dual-HTP device list");
}

static void test_hyperos_dmabuf_cap_vision_policy() {
    using namespace mobiinfer;

    // 1. Property > environment precedence matrix.
    CHECK(!resolve_hyperos_dmabuf_cap("", -1), "unset prop + unset env -> false");
    CHECK(!resolve_hyperos_dmabuf_cap("", 0), "unset prop + env=0 -> false");
    CHECK(resolve_hyperos_dmabuf_cap("", 1), "unset prop + env=1 -> true");
    CHECK(resolve_hyperos_dmabuf_cap("1", -1), "prop=1 overrides unset env");
    CHECK(resolve_hyperos_dmabuf_cap("true", 0), "prop=true overrides env=0");
    CHECK(resolve_hyperos_dmabuf_cap(" ON ", 0), "trimmed/uppercase prop=ON overrides env=0");
    CHECK(!resolve_hyperos_dmabuf_cap("0", 1), "prop=0 overrides env=1");
    CHECK(!resolve_hyperos_dmabuf_cap("false", 1), "prop=false overrides env=1");
    CHECK(!resolve_hyperos_dmabuf_cap(" off ", 1), "prop=off overrides env=1");
    CHECK(!resolve_hyperos_dmabuf_cap("unset", 1), "prop=unset overrides env=1");
    CHECK(resolve_hyperos_dmabuf_cap("maybe", 1), "malformed prop falls through to env=1");
    CHECK(!resolve_hyperos_dmabuf_cap("maybe", 0), "malformed prop falls through to env=0");

    // 2. Live env reader + injectable prop reader.
    {
        ScopedEnvGuard env;
        env.unset(kHyperOsDmaBufCapEnv);
        const auto no_prop = [](const char *) { return std::string(); };
        const auto prop_one = [](const char * key) {
            return std::string(std::strcmp(key, prop_keys::kHyperOsDmaBufCap) == 0 ? "1" : "");
        };
        const auto prop_zero = [](const char * key) {
            return std::string(std::strcmp(key, prop_keys::kHyperOsDmaBufCap) == 0 ? "0" : "");
        };
        CHECK(!is_hyperos_dmabuf_capped(no_prop), "default non-HyperOS is false");
        CHECK(is_hyperos_dmabuf_capped(prop_one), "prop=1 enables HyperOS cap when env unset");

        env.set(kHyperOsDmaBufCapEnv, "1");
        CHECK(is_hyperos_dmabuf_capped(no_prop), "env=1 enables HyperOS cap");
        CHECK(!is_hyperos_dmabuf_capped(prop_zero), "prop=0 disables HyperOS cap despite env=1");

        env.set(kHyperOsDmaBufCapEnv, "0");
        CHECK(!is_hyperos_dmabuf_capped(no_prop), "env=0 disables HyperOS cap");
    }
    CHECK(env_equals(kHyperOsDmaBufCapEnv, nullptr), "ScopedEnvGuard restores MOBI_HYPEROS_DMABUF_CAP");

    // 3. Vision HTP default and slice cap resolution.
    CHECK(resolve_default_vision_htp(/*low_vmem=*/false, /*hyperos_dmabuf_cap=*/false),
          "non-HyperOS non-low-VMEM keeps HTP0 vision enabled");
    CHECK(!resolve_default_vision_htp(/*low_vmem=*/false, /*hyperos_dmabuf_cap=*/true),
          "HyperOS disables HTP0 vision by default even when low_vmem=false");
    CHECK(!resolve_default_vision_htp(/*low_vmem=*/true, /*hyperos_dmabuf_cap=*/false),
          "low_vmem keeps HTP0 vision disabled");
    CHECK(!resolve_default_vision_htp(/*low_vmem=*/true, /*hyperos_dmabuf_cap=*/true),
          "low_vmem + HyperOS keeps HTP0 vision disabled");

    CHECK(resolve_hyperos_image_max_slice_nums(-1, true) == 2, "HyperOS unset slice cap tightens to 2");
    CHECK(resolve_hyperos_image_max_slice_nums(0, true) == 2, "HyperOS zero slice cap tightens to 2");
    CHECK(resolve_hyperos_image_max_slice_nums(-1, false) == -1, "non-HyperOS unset slice cap stays -1");
    CHECK(resolve_hyperos_image_max_slice_nums(5, true) == 5, "explicit slice override preserved on HyperOS");
    CHECK(resolve_hyperos_image_max_slice_nums(99, true) == 9, "excessive slice override clamped to 9");

    // 4. ScopedEnvGuard MTMD_BACKEND_DEVICE & MOBI_MMPROJ_UNLOAD_AFTER_ENCODE hygiene.
    {
        ScopedEnvGuard outer;
        outer.unset("MTMD_BACKEND_DEVICE");
        outer.unset("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE");
        {
            ScopedEnvGuard rt;
            const bool use_htp = resolve_default_vision_htp(/*low_vmem=*/false, /*hyperos_dmabuf_cap=*/true);
            rt.set_or_unset("MTMD_BACKEND_DEVICE", use_htp, "HTP0");
            rt.set_if_unset("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1");
            CHECK(env_equals("MTMD_BACKEND_DEVICE", nullptr), "HyperOS leaves MTMD_BACKEND_DEVICE unset");
            CHECK(env_equals("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1"), "HyperOS enables post-encode mmproj unload");
        }
        CHECK(env_equals("MTMD_BACKEND_DEVICE", nullptr), "MTMD_BACKEND_DEVICE clean after teardown");
        CHECK(env_equals("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", nullptr), "unload flag clean after teardown");

        // Explicit opt-out MOBI_MMPROJ_UNLOAD_AFTER_ENCODE=0 is respected.
        outer.set("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "0");
        {
            ScopedEnvGuard rt;
            const int unload_env = android_env_tribool("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE");
            const bool unload_active = (unload_env == 0) ? false : true;
            if (unload_active) {
                rt.set_if_unset("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1");
            }
            CHECK(!unload_active, "explicit MOBI_MMPROJ_UNLOAD_AFTER_ENCODE=0 opts out cleanly");
            CHECK(env_equals("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "0"), "opt-out value preserved");
        }
    }
}

static void test_app_kv_cache_pref_lowbit_and_mixed() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("mobiinfer_kv_pref_test_" + std::to_string(getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    auto write_pref = [&](const std::string & content) {
        std::ofstream f(tmp_dir / "kv_cache_type.pref", std::ios::binary | std::ios::trunc);
        f.write(content.data(), static_cast<std::streamsize>(content.size()));
    };

    // Absent file returns empty string.
    CHECK(mobiinfer::read_app_kv_cache_pref(tmp_dir.string()).empty(),
          "missing kv_cache_type.pref returns empty");

    // Legacy & newly supported low-bit / mixed K/V preferences pass validation.
    for (const auto & [raw, expected] : std::vector<std::pair<std::string, std::string>>{
             { "f16",            "f16" },
             { "q8_0\n",         "q8_0" },
             { "  Q4_0 \t",      "q4_0" },
             { "tq4_0",          "tq4_0" },
             { "TQ3_0\r\n",      "tq3_0" },
             { "tq4_0/tq3_0",    "tq4_0/tq3_0" },
             { "Q8_0/Q4_0\n",    "q8_0/q4_0" },
             { "k8v4",           "k8v4" },
             { "tq4+tq3",        "tq4+tq3" },
         }) {
        write_pref(raw);
        const std::string got = mobiinfer::read_app_kv_cache_pref(tmp_dir.string());
        CHECK(got == expected, "kv_cache_type.pref '%s' -> '%s' (got '%s')",
              raw.c_str(), expected.c_str(), got.c_str());
    }

    // "auto", malformed strings, extra delimiters, and oversized (>= 32 bytes) payloads return empty.
    for (const std::string & bad : {
             std::string("auto"),
             std::string("AUTO\n"),
             std::string("   "),
             std::string("q4_k"),
             std::string("tq4_0/tq3_0/q8_0"),
             std::string(40, 'a'),
         }) {
        write_pref(bad);
        const std::string got = mobiinfer::read_app_kv_cache_pref(tmp_dir.string());
        CHECK(got.empty(), "kv_cache_type.pref rejects invalid/auto payload '%s' (got '%s')",
              bad.c_str(), got.c_str());
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

int main() {
    test_qwen4_target_sync_default();
    test_hexagon_htp_arch_detection();
    test_backend_probe_policy();
    test_idle_snapshot_precision();
    test_set_and_restore_absent_env();
    test_overwrite_and_restore_existing_env();
    test_unset_existing_env_restores_value();
    test_set_if_unset_and_prewarm_pin_policy();
    test_nested_guards_and_track();
    test_move_semantics_and_idempotent_restore();
    test_exception_unwinding_zero_leak();
    test_moe_full_env_matrix_zero_sticky_residue();
    test_prop_int_and_flag_helpers();
    test_declarative_prop_bridge_tables_and_rollback();
    test_unified_runtime_json_kv_paged_and_summary();
    test_single_point_android_env_helpers_and_isolation();
    test_local_api_status_auth_and_mobi_progress();
    test_local_api_telemetry_ring_timings_and_reset();
    test_greedy_spec_io_policy();
    test_sampling_temperature_policy_and_runtime_override();
    test_pf_probation_default_gating();
    test_android_cache_ram_mib_policy();
    test_kmp_affinity_init_policy();
    test_dense_server_first_flag_policy();
    test_normalize_dense_backend_code();
    test_adsp_search_path_merge();
    test_openmp_blocktime_and_dense_cpu_policy();
    test_unified_prop_registry_snapshots();
    test_htp_sessions_property();
    test_dspine_draft_upper_htp_pin_policy();
    test_hyperos_dmabuf_cap_vision_policy();
    test_app_kv_cache_pref_lowbit_and_mixed();

    test_decode_split_and_hybrid_stage2_defaults();

    std::printf("test-android-env-guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
