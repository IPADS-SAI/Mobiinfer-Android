// Host-only unit tests for ggml-hexagon-mem-policy.h (vendored sdcpp backend).
// Verifies architecture-generation defaults, override precedence, partial
// overrides, cross-engine GGML_HEXAGON_MBUF isolation, and malformed input
// fallback without requiring a Hexagon SDK or Android device.

#include "ggml-hexagon-mem-policy.h"
#include "ggml-hexagon-sd-config.h"
#include "ggml-hexagon-wait.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>

namespace {

constexpr size_t kKiB = static_cast<size_t>(1024);
constexpr size_t kMiB = kKiB * static_cast<size_t>(1024);
constexpr size_t kGiB = kMiB * static_cast<size_t>(1024);

constexpr size_t mib(size_t n) {
    return n * kMiB;
}

int g_failures = 0;

void check_eq_size(const char * label, size_t actual, size_t expected) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL [%s]: actual=%zu expected=%zu\n", label, actual, expected);
        ++g_failures;
    }
}

void check_eq_bool(const char * label, bool actual, bool expected) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL [%s]: actual=%d expected=%d\n", label, (int) actual, (int) expected);
        ++g_failures;
    }
}

void check_eq_str(const char * label, const std::string & actual, const std::string & expected) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL [%s]: actual='%s' expected='%s'\n", label, actual.c_str(), expected.c_str());
        ++g_failures;
    }
}

void test_arch_profiles() {
    // arch < 75 (v68, v73)
    for (int arch : { 68, 73, 74 }) {
        const auto p = ggml_hexagon_get_arch_memory_profile(arch);
        check_eq_size("v73.mbuf_dyn", p.mbuf_dyn, mib(256));
        check_eq_size("v73.mbuf_static", p.mbuf_static, mib(128));
        check_eq_size("v73.reported_total", p.default_reported_total, mib(2304));
        check_eq_size("v73.vmem", p.default_vmem, mib(3000));
        check_eq_bool("v73.dma64", p.default_dma64, false);
    }

    // 75 <= arch < 79 (v75)
    for (int arch : { 75, 78 }) {
        const auto p = ggml_hexagon_get_arch_memory_profile(arch);
        check_eq_size("v75.mbuf_dyn", p.mbuf_dyn, mib(256));
        check_eq_size("v75.mbuf_static", p.mbuf_static, mib(128));
        check_eq_size("v75.reported_total", p.default_reported_total, mib(2560));
        check_eq_size("v75.vmem", p.default_vmem, mib(3200));
        check_eq_bool("v75.dma64", p.default_dma64, false);
    }

    // 79 <= arch < 81 (v79)
    for (int arch : { 79, 80 }) {
        const auto p = ggml_hexagon_get_arch_memory_profile(arch);
        check_eq_size("v79.mbuf_dyn", p.mbuf_dyn, mib(512));
        check_eq_size("v79.mbuf_static", p.mbuf_static, mib(512));
        check_eq_size("v79.reported_total", p.default_reported_total, mib(4096));
        check_eq_size("v79.vmem", p.default_vmem, mib(3200));
        check_eq_bool("v79.dma64", p.default_dma64, false);
    }

    // arch >= 81 (v81, v85) — preserves existing defaults (zero regression)
    for (int arch : { 81, 85, 89 }) {
        const auto p = ggml_hexagon_get_arch_memory_profile(arch);
        check_eq_size("v81+.mbuf_dyn", p.mbuf_dyn, mib(512));
        check_eq_size("v81+.mbuf_static", p.mbuf_static, mib(1024));
        check_eq_size("v81+.reported_total", p.default_reported_total, mib(4608));
        check_eq_size("v81+.vmem", p.default_vmem, mib(3200));
        check_eq_bool("v81+.dma64", p.default_dma64, true);
    }
}

void test_precedence_and_partial_overrides() {
    // 1. Default when both param and env are empty / whitespace
    {
        const auto r = ggml_hexagon_resolve_memory_policy(75, "  ", "");
        check_eq_size("def.dyn", r.mbuf_dyn, 256ul * kMiB);
        check_eq_size("def.static", r.mbuf_static, 128ul * kMiB);
        check_eq_size("def.total", r.mbuf_total, 0);
        check_eq_size("def.reported", r.reported_total, 2560ul * kMiB);
        check_eq_str("def.source", r.source, "arch_default");
        check_eq_size("def.warnings", r.warnings.size(), 0);
    }

    // 2. param_override wins over SD_HEXAGON_MBUF
    {
        const auto r = ggml_hexagon_resolve_memory_policy(75, "384M,192M,3G", "512M,512M,4G");
        check_eq_size("param.dyn", r.mbuf_dyn, 384ul * kMiB);
        check_eq_size("param.static", r.mbuf_static, 192ul * kMiB);
        check_eq_size("param.total", r.mbuf_total, 3ul * kGiB);
        check_eq_size("param.reported", r.reported_total, 3ul * kGiB);
        check_eq_str("param.source", r.source, "param_override");
        check_eq_size("param.warnings", r.warnings.size(), 0);
    }

    // 3. SD_HEXAGON_MBUF applies when param_override is absent
    {
        const auto r = ggml_hexagon_resolve_memory_policy(79, nullptr, "256, 128m, 2.5G");
        check_eq_size("env.dyn", r.mbuf_dyn, 256ul * kMiB);
        check_eq_size("env.static", r.mbuf_static, 128ul * kMiB);
        check_eq_size("env.total", r.mbuf_total, 2560ul * kMiB);
        check_eq_size("env.reported", r.reported_total, 2560ul * kMiB);
        check_eq_str("env.source", r.source, "env:SD_HEXAGON_MBUF");
        check_eq_size("env.warnings", r.warnings.size(), 0);
    }

    // 4. Partial overrides preserve unspecified arch defaults
    {
        const auto r = ggml_hexagon_resolve_memory_policy(75, ",256M,", nullptr);
        check_eq_size("partial1.dyn", r.mbuf_dyn, 256ul * kMiB);
        check_eq_size("partial1.static", r.mbuf_static, 256ul * kMiB);
        check_eq_size("partial1.total", r.mbuf_total, 0);
        check_eq_size("partial1.reported", r.reported_total, 2560ul * kMiB);
        check_eq_str("partial1.source", r.source, "param_override");
        check_eq_size("partial1.warnings", r.warnings.size(), 0);
    }
    {
        const auto r = ggml_hexagon_resolve_memory_policy(85, ",,0", nullptr);
        check_eq_size("partial2.dyn", r.mbuf_dyn, 512ul * kMiB);
        check_eq_size("partial2.static", r.mbuf_static, 1024ul * kMiB);
        check_eq_size("partial2.total", r.mbuf_total, 0);
        check_eq_size("partial2.reported", r.reported_total, 4608ul * kMiB);
        check_eq_str("partial2.source", r.source, "param_override");
        check_eq_size("partial2.warnings", r.warnings.size(), 0);
    }

    // 5. KiB / byte suffixes
    {
        const auto r = ggml_hexagon_resolve_memory_policy(73, "32768K, 134217728B, 2048MiB", nullptr);
        check_eq_size("units.dyn", r.mbuf_dyn, 32768ul * kKiB);
        check_eq_size("units.static", r.mbuf_static, 128ul * kMiB);
        check_eq_size("units.total", r.mbuf_total, 2048ul * kMiB);
        check_eq_size("units.warnings", r.warnings.size(), 0);
    }
}

void test_cross_engine_env_isolation() {
    // Simulate main llama engine setting process-global GGML_HEXAGON_MBUF.
#if !defined(_WIN32)
    setenv("GGML_HEXAGON_MBUF", "512M,1536M,4G", 1);
    unsetenv("SD_HEXAGON_MBUF");
#endif
    const char * sd_env = std::getenv("SD_HEXAGON_MBUF");

    // v75 must stay at v75 defaults (128M static, 2560M reported), not 1536M / 4G.
    {
        const auto r = ggml_hexagon_resolve_memory_policy(75, nullptr, sd_env);
        check_eq_size("iso.v75.dyn", r.mbuf_dyn, 256ul * kMiB);
        check_eq_size("iso.v75.static", r.mbuf_static, 128ul * kMiB);
        check_eq_size("iso.v75.total", r.mbuf_total, 0);
        check_eq_size("iso.v75.reported", r.reported_total, 2560ul * kMiB);
        check_eq_str("iso.v75.source", r.source, "arch_default");
    }

    // v85 must stay at 4608M reported (not shrunk to 4G by llama's GGML_HEXAGON_MBUF).
    {
        const auto r = ggml_hexagon_resolve_memory_policy(85, nullptr, sd_env);
        check_eq_size("iso.v85.dyn", r.mbuf_dyn, 512ul * kMiB);
        check_eq_size("iso.v85.static", r.mbuf_static, 1024ul * kMiB);
        check_eq_size("iso.v85.reported", r.reported_total, 4608ul * kMiB);
        check_eq_str("iso.v85.source", r.source, "arch_default");
    }
}

void test_malformed_inputs_fallback() {
    // Mixed invalid + valid tokens: valid field kept, invalid fields fall back with warnings.
    {
        const auto r = ggml_hexagon_resolve_memory_policy(75, "abc, 192M, -1G", nullptr);
        check_eq_size("bad1.dyn", r.mbuf_dyn, 256ul * kMiB);
        check_eq_size("bad1.static", r.mbuf_static, 192ul * kMiB);
        check_eq_size("bad1.total", r.mbuf_total, 0);
        check_eq_size("bad1.reported", r.reported_total, 2560ul * kMiB);
        check_eq_str("bad1.source", r.source, "param_override+fallback");
        check_eq_size("bad1.warnings", r.warnings.size(), 2);
    }

    // Below minimum (16 MiB) and zero for dyn/static rejected.
    {
        const auto r = ggml_hexagon_resolve_memory_policy(79, nullptr, "0, 8M, 4M");
        check_eq_size("bad2.dyn", r.mbuf_dyn, 512ul * kMiB);
        check_eq_size("bad2.static", r.mbuf_static, 512ul * kMiB);
        check_eq_size("bad2.total", r.mbuf_total, 0);
        check_eq_size("bad2.reported", r.reported_total, 4096ul * kMiB);
        check_eq_str("bad2.source", r.source, "env:SD_HEXAGON_MBUF+fallback");
        check_eq_size("bad2.warnings", r.warnings.size(), 3);
    }

    // Trailing garbage, bad suffix, NaN/Inf, overflow, extra 4th field.
    {
        const auto r = ggml_hexagon_resolve_memory_policy(81, "256Mx, 128T, inf, 999M", nullptr);
        check_eq_size("bad3.dyn", r.mbuf_dyn, 512ul * kMiB);
        check_eq_size("bad3.static", r.mbuf_static, 1024ul * kMiB);
        check_eq_size("bad3.total", r.mbuf_total, 0);
        check_eq_size("bad3.reported", r.reported_total, 4608ul * kMiB);
        check_eq_str("bad3.source", r.source, "param_override+fallback");
        check_eq_size("bad3.warnings", r.warnings.size(), 4);
    }
    {
        const auto r = ggml_hexagon_resolve_memory_policy(75, "1e300G, +256M, nan", nullptr);
        check_eq_size("bad4.dyn", r.mbuf_dyn, mib(256));
        check_eq_size("bad4.static", r.mbuf_static, mib(128));
        check_eq_size("bad4.total", r.mbuf_total, 0);
        check_eq_str("bad4.source", r.source, "param_override+fallback");
        check_eq_size("bad4.warnings", r.warnings.size(), 3);
    }

    // A double rounds SIZE_MAX to 2^64 on LP64. Reject it before conversion.
    for (const char * spec : { "18446744073709551616B", "17592186044416M", "0x20M", ",,0.5B" }) {
        const auto r = ggml_hexagon_resolve_memory_policy(75, spec, nullptr);
        check_eq_size("boundary.dyn", r.mbuf_dyn, mib(256));
        check_eq_size("boundary.total", r.reported_total, mib(2560));
        check_eq_size("boundary.warnings", r.warnings.size(), 1);
    }

    // Cross-field consistency: when mbuf_total > 0, dyn/static exceeding total are clamped with warnings.
    {
        const auto r = ggml_hexagon_resolve_memory_policy(81, "512M, 1024M, 256M", nullptr);
        check_eq_size("clamp1.dyn", r.mbuf_dyn, mib(256));
        check_eq_size("clamp1.static", r.mbuf_static, mib(256));
        check_eq_size("clamp1.total", r.mbuf_total, mib(256));
        check_eq_size("clamp1.reported", r.reported_total, mib(256));
        check_eq_str("clamp1.source", r.source, "param_override+fallback");
        check_eq_size("clamp1.warnings", r.warnings.size(), 2);
    }
    {
        // Partial override setting total=128M on v75 (default dyn=256M, static=128M) clamps only dyn.
        const auto r = ggml_hexagon_resolve_memory_policy(75, nullptr, ",,128M");
        check_eq_size("clamp2.dyn", r.mbuf_dyn, mib(128));
        check_eq_size("clamp2.static", r.mbuf_static, mib(128));
        check_eq_size("clamp2.total", r.mbuf_total, mib(128));
        check_eq_size("clamp2.reported", r.reported_total, mib(128));
        check_eq_str("clamp2.source", r.source, "env:SD_HEXAGON_MBUF+fallback");
        check_eq_size("clamp2.warnings", r.warnings.size(), 1);
    }
}

void test_sd_config_full_isolation_and_validation() {
    auto make_lookup = [](const std::unordered_map<std::string, std::string> & table) {
        return [&table](const char * name) -> const char * {
            if (!name) return nullptr;
            auto it = table.find(name);
            return it != table.end() ? it->second.c_str() : nullptr;
        };
    };

    // 1. Co-resident process-global GGML_HEXAGON_* variables must NEVER affect sdcpp config.
    {
        const std::unordered_map<std::string, std::string> env = {
            {"GGML_HEXAGON_ARCH", "v85"},
            {"GGML_HEXAGON_MBUF", "512M,1536M,4G"},
            {"GGML_HEXAGON_VMEM", "1024M"},
            {"GGML_HEXAGON_DMA64", "1"},
            {"GGML_HEXAGON_HOSTBUF", "1"},
            {"GGML_HEXAGON_CONV2D", "1"},
            {"GGML_HEXAGON_DEVICES", "4"},
            {"GGML_HEXAGON_VERBOSE", "3"},
            {"GGML_HEXAGON_OPTRACE", "4096"},
            {"GGML_HEXAGON_OPPOLL", "50000"},
            {"GGML_HEXAGON_WAIT_TIMEOUT_MS", "5000"},
            {"GGML_HEXAGON_OPFUSION", "0"},
            {"GGML_HEXAGON_BATCHSTATS", "1"},
            {"GGML_HEXAGON_PROFILE", "2"},
            {"GGML_HEXAGON_FA_BC", "64"},
            {"GGML_HEXAGON_MM_DEBUG", "1"},
            {"GGML_HEXAGON_NO_ROPE_APPLY", "1"},
            {"GGML_HEXAGON_ROPE_DEBUG", "1"},
            {"GGML_HEXAGON_IM2COL_DEBUG", "1"},
        };
        const ggml_hexagon_sd_runtime_overrides none{};
        const auto cfg = ggml_hexagon_sd_resolve_config(75, none, make_lookup(env));
        check_eq_size("iso.vmem", cfg.vmem, mib(3200));
        check_eq_bool("iso.dma64", cfg.dma64, false);
        check_eq_bool("iso.hostbuf", cfg.hostbuf, false);
        check_eq_bool("iso.conv2d", cfg.conv2d, false);
        check_eq_str("iso.devices", cfg.devices_spec, "");
        check_eq_size("iso.verbose", static_cast<size_t>(cfg.verbose), 0);
        check_eq_size("iso.optrace", cfg.optrace, 0);
        check_eq_size("iso.oppoll", cfg.oppoll, 0);
        check_eq_size("iso.wait_timeout_ms", static_cast<size_t>(cfg.wait_timeout_ms), 30000);
        check_eq_size("iso.opfusion", static_cast<size_t>(cfg.opfusion), 1);
        check_eq_bool("iso.batch_stats", cfg.batch_stats, false);
        check_eq_size("iso.profile", static_cast<size_t>(cfg.profile), 0);
        check_eq_size("iso.fa_bc", cfg.fa_bc, 0);
        check_eq_bool("iso.mm_debug", cfg.mm_debug, false);
        check_eq_bool("iso.no_rope_apply", cfg.no_rope_apply, false);
        check_eq_bool("iso.rope_debug", cfg.rope_debug, false);
        check_eq_bool("iso.im2col_debug", cfg.im2col_debug, false);
        check_eq_size("iso.ignored_count", cfg.ignored_legacy_envs.size(), 19);
        check_eq_size("iso.warnings", cfg.warnings.size(), 0);
    }

    // 2. Runtime API overrides take precedence over SD_HEXAGON_* env vars.
    {
        const std::unordered_map<std::string, std::string> env = {
            {"SD_HEXAGON_HOSTBUF", "0"},
            {"SD_HEXAGON_CONV2D", "0"},
            {"SD_HEXAGON_PARALLEL_LOAD", "0"},
            {"SD_HEXAGON_OPPOLL", "123"},
            {"SD_HEXAGON_PROFILE", "2"},
            {"SD_HEXAGON_BATCHSTATS", "1"},
            {"SD_HEXAGON_DEVICES", "2"},
        };
        ggml_hexagon_sd_runtime_overrides ov{};
        ov.hostbuf       = 1;
        ov.conv2d        = 1;
        ov.parallel_load = 1;
        ov.oppoll        = 0;
        ov.profile       = 1;
        ov.batch_stats   = 0;
        const auto cfg = ggml_hexagon_sd_resolve_config(79, ov, make_lookup(env));
        check_eq_bool("ov.hostbuf", cfg.hostbuf, true);
        check_eq_bool("ov.conv2d", cfg.conv2d, true);
        check_eq_bool("ov.parallel_load", cfg.parallel_load, true);
        check_eq_size("ov.oppoll", cfg.oppoll, 0);
        check_eq_size("ov.profile", static_cast<size_t>(cfg.profile), 1);
        check_eq_bool("ov.batch_stats", cfg.batch_stats, false);
        check_eq_str("ov.devices", cfg.devices_spec, "2");
        check_eq_size("ov.warnings", cfg.warnings.size(), 0);
    }

    // 2b. Unset runtime overrides (-1) fall through cleanly to SD_HEXAGON_* env vars.
    {
        const std::unordered_map<std::string, std::string> env = {
            {"SD_HEXAGON_OPPOLL", "123"},
            {"SD_HEXAGON_PROFILE", "2"},
            {"SD_HEXAGON_BATCHSTATS", "true"},
        };
        const ggml_hexagon_sd_runtime_overrides none{};
        const auto cfg = ggml_hexagon_sd_resolve_config(79, none, make_lookup(env));
        check_eq_size("env.oppoll", cfg.oppoll, 123);
        check_eq_size("env.profile", static_cast<size_t>(cfg.profile), 2);
        check_eq_bool("env.batch_stats", cfg.batch_stats, true);
        check_eq_size("env.warnings", cfg.warnings.size(), 0);
    }

    // 3. SD_HEXAGON_NO_CONV2D=1 disables conv2d even if override enabled it.
    {
        const std::unordered_map<std::string, std::string> env = {
            {"SD_HEXAGON_NO_CONV2D", "1"},
        };
        ggml_hexagon_sd_runtime_overrides ov{};
        ov.conv2d = 1;
        const auto cfg = ggml_hexagon_sd_resolve_config(81, ov, make_lookup(env));
        check_eq_bool("noconv2d.conv2d", cfg.conv2d, false);
    }

    // 4. Malformed / out-of-range values never zero vmem or wrap negative ints to huge size_t,
    //    and invalid SD_HEXAGON_BATCHSTATS / SD_HEXAGON_PROFILE stay false / 0 with warnings.
    {
        const std::unordered_map<std::string, std::string> env = {
            {"SD_HEXAGON_VMEM", "abc"},
            {"SD_HEXAGON_DMA64", "1"},        // unsupported on v75
            {"SD_HEXAGON_FA_BC", "-16"},      // negative must not wrap
            {"SD_HEXAGON_OPBATCH", "0"},      // below min=1
            {"SD_HEXAGON_OPPOLL", "-5"},      // negative
            {"SD_HEXAGON_CONV2D_DUMP", "99999"},
            {"SD_HEXAGON_OPFUSION", "9"},
            {"SD_HEXAGON_BATCHSTATS", "garbage"},
            {"SD_HEXAGON_PROFILE", "9"},
        };
        const ggml_hexagon_sd_runtime_overrides none{};
        const auto cfg = ggml_hexagon_sd_resolve_config(75, none, make_lookup(env));
        check_eq_size("bad.vmem_kept", cfg.vmem, mib(3200));
        check_eq_bool("bad.dma64_kept_off", cfg.dma64, false);
        check_eq_size("bad.fa_bc_kept_auto", cfg.fa_bc, 0);
        check_eq_size("bad.opbatch_kept", cfg.opbatch, 1024);
        check_eq_size("bad.oppoll_kept", cfg.oppoll, 0);
        check_eq_size("bad.conv2d_dump_kept", cfg.conv2d_dump, 0);
        check_eq_size("bad.opfusion_kept", static_cast<size_t>(cfg.opfusion), 1);
        check_eq_bool("bad.batch_stats_kept_false", cfg.batch_stats, false);
        check_eq_size("bad.profile_kept_zero", static_cast<size_t>(cfg.profile), 0);
        check_eq_size("bad.warnings_count", cfg.warnings.size(), 9);
    }

    // 5. Sub-512M SD_HEXAGON_VMEM is rejected (kMinVmemBytes guard); valid v81 and v85 DMA64=0 honored.
    for (int arch : { 81, 85 }) {
        const std::unordered_map<std::string, std::string> env_def = {};
        const ggml_hexagon_sd_runtime_overrides none{};
        const auto cfg_def = ggml_hexagon_sd_resolve_config(arch, none, make_lookup(env_def));
        check_eq_bool("v81plus.dma64_default_on", cfg_def.dma64, true);

        const std::unordered_map<std::string, std::string> env_off = {
            {"SD_HEXAGON_VMEM", "128M"},
            {"SD_HEXAGON_DMA64", "0"},
        };
        const auto cfg_off = ggml_hexagon_sd_resolve_config(arch, none, make_lookup(env_off));
        check_eq_size("minvmem.kept", cfg_off.vmem, mib(3200));
        check_eq_bool("v81plus.dma64_off", cfg_off.dma64, false);
        check_eq_size("minvmem.warnings", cfg_off.warnings.size(), 1);
    }

    // 6. SD_HEXAGON_WAIT_TIMEOUT_MS bounded parsing [1000..600000], invalid falls back to 30000.
    {
        const std::unordered_map<std::string, std::string> env_ok = {
            {"SD_HEXAGON_WAIT_TIMEOUT_MS", "45000"},
        };
        const ggml_hexagon_sd_runtime_overrides none{};
        const auto cfg_ok = ggml_hexagon_sd_resolve_config(73, none, make_lookup(env_ok));
        check_eq_size("wait_timeout.valid", static_cast<size_t>(cfg_ok.wait_timeout_ms), 45000);
        check_eq_size("wait_timeout.valid_warnings", cfg_ok.warnings.size(), 0);

        const std::unordered_map<std::string, std::string> env_low = {
            {"SD_HEXAGON_WAIT_TIMEOUT_MS", "500"},
        };
        const auto cfg_low = ggml_hexagon_sd_resolve_config(73, none, make_lookup(env_low));
        check_eq_size("wait_timeout.low_fallback", static_cast<size_t>(cfg_low.wait_timeout_ms), 30000);
        check_eq_size("wait_timeout.low_warnings", cfg_low.warnings.size(), 1);

        const std::unordered_map<std::string, std::string> env_neg = {
            {"SD_HEXAGON_WAIT_TIMEOUT_MS", "-1"},
        };
        const auto cfg_neg = ggml_hexagon_sd_resolve_config(73, none, make_lookup(env_neg));
        check_eq_size("wait_timeout.neg_fallback", static_cast<size_t>(cfg_neg.wait_timeout_ms), 30000);
        check_eq_size("wait_timeout.neg_warnings", cfg_neg.warnings.size(), 1);
    }
}

void test_sd_hexagon_wait_watchdog_and_recovery() {
    // 1. Both HLOS (0x0000000C) and DSP (0x8000040C) AEE_EEXPIRED codes are retryable;
    //    fatal FastRPC transport errors are NOT retryable.
    check_eq_bool("wait.retry_hlos_0xc", ggml_hexagon_is_retryable_read_err(0x0000000C), true);
    check_eq_bool("wait.retry_dsp_0x8000040c", ggml_hexagon_is_retryable_read_err(static_cast<int>(0x8000040Cu)), true);
    check_eq_bool("wait.retry_ewouldblock", ggml_hexagon_is_retryable_read_err(516), true);
    check_eq_bool("wait.no_retry_ebadstate", ggml_hexagon_is_retryable_read_err(static_cast<int>(0x8000040Du)), false);

    check_eq_bool("wait.fatal_ebadstate_dsp", ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x8000040Du)), true);
    check_eq_bool("wait.fatal_ebadstate_hlos", ggml_hexagon_is_fatal_fastrpc_err(0x0000000D), true);
    check_eq_bool("wait.fatal_erpc_dsp", ggml_hexagon_is_fatal_fastrpc_err(static_cast<int>(0x80000600u)), true);
    check_eq_bool("wait.fatal_erpc_hlos", ggml_hexagon_is_fatal_fastrpc_err(0x00000200), true);
    check_eq_bool("wait.fatal_econnreset", ggml_hexagon_is_fatal_fastrpc_err(104), true);
    check_eq_bool("wait.nonfatal_0xc", ggml_hexagon_is_fatal_fastrpc_err(0x0000000C), false);

    // 2. Repeated HLOS 0xc (GitHub #436 adsprpc dspqueue timeout) terminates cleanly
    //    at wait_timeout_ms instead of looping forever, preserving error code 0xc.
    {
        ggml_hexagon_wait_policy pol{};
        pol.spin_escalate_ms  = 50;
        pol.wait_timeout_ms   = 3000;
        pol.spin_check_stride = 1;
        uint64_t now_ms       = 0;
        const auto res = ggml_hexagon_run_poll_loop(
            /*all=*/true, pol,
            []() { return true; },
            []() { return false; },
            []() { return false; },
            [](bool blocking) -> int {
                return blocking ? static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_HLOS)
                                : static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
            },
            []() {},
            [&]() -> uint64_t {
                const uint64_t cur = now_ms;
                now_ms += 1000;
                return cur;
            });
        check_eq_bool("wait.0xc_timeout", res.status == ggml_hexagon_poll_status::TIMEOUT, true);
        check_eq_size("wait.0xc_err", static_cast<size_t>(static_cast<uint32_t>(res.err)), 0x0000000Cu);
    }

    // 3. Transient 0xc timeouts on a legitimately slow v73 batch (< wait_timeout_ms)
    //    succeed cleanly without false-positive failure.
    {
        ggml_hexagon_wait_policy pol{};
        pol.wait_timeout_ms = 5000;
        uint64_t now_ms     = 0;
        int      calls      = 0;
        uint64_t rsp        = 0;
        const auto res = ggml_hexagon_run_poll_loop(
            /*all=*/true, pol,
            [&]() { return rsp < 1; },
            []() { return false; },
            []() { return false; },
            [&](bool) -> int {
                ++calls;
                return calls <= 3 ? static_cast<int>(GGML_HEXAGON_AEE_EEXPIRED_HLOS) : 0;
            },
            [&]() { ++rsp; },
            [&]() -> uint64_t {
                const uint64_t cur = now_ms;
                now_ms += 1000;
                return cur;
            });
        check_eq_bool("wait.slow_batch_ok", res.status == ggml_hexagon_poll_status::OK, true);
        check_eq_size("wait.slow_batch_packets", static_cast<size_t>(res.packets_read), 1);
    }

    // 4. Async fatal callback exits poll loop immediately.
    {
        std::atomic<bool> dsp_fatal{false};
        std::atomic<bool> started{false};
        ggml_hexagon_wait_policy pol{};
        pol.wait_timeout_ms   = 30000;
        pol.spin_check_stride = 16;
        std::thread killer([&]() {
            while (!started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            dsp_fatal.store(true, std::memory_order_release);
        });
        const auto res = ggml_hexagon_run_poll_loop(
            /*all=*/true, pol,
            []() { return true; },
            []() { return true; },
            [&]() { return dsp_fatal.load(std::memory_order_acquire); },
            [&](bool) -> int {
                started.store(true, std::memory_order_release);
                return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
            },
            []() {},
            []() -> uint64_t {
                return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            });
        killer.join();
        check_eq_bool("wait.async_fatal", res.status == ggml_hexagon_poll_status::FATAL_SESSION, true);
    }

    // 5. Session recovery state machine (PR #544 invariants).
    check_eq_bool("rec.sticky_active",
                  ggml_hexagon_plan_session_recovery(true, false, 1, 2, 0) ==
                      ggml_hexagon_session_recovery_action::keep_sticky_active,
                  true);
    check_eq_bool("rec.drain_nonfatal",
                  ggml_hexagon_plan_session_recovery(true, false, 0, 2, 0) ==
                      ggml_hexagon_session_recovery_action::drain_and_clear_error,
                  true);
    check_eq_bool("rec.fatal_ref_held",
                  ggml_hexagon_plan_session_recovery(true, true, 0, 1, 0, 0, true) ==
                      ggml_hexagon_session_recovery_action::keep_fatal_referenced,
                  true);
    check_eq_bool("rec.fatal_borrow_held",
                  ggml_hexagon_plan_session_recovery(false, true, 0, 0, 0, 1, true) ==
                      ggml_hexagon_session_recovery_action::keep_fatal_referenced,
                  true);
    check_eq_bool("rec.fatal_non_quiescent",
                  ggml_hexagon_plan_session_recovery(true, true, 0, 0, 0, 0, false) ==
                      ggml_hexagon_session_recovery_action::keep_fatal_referenced,
                  true);
    check_eq_bool("rec.fatal_recreate",
                  ggml_hexagon_plan_session_recovery(true, true, 0, 0, 0, 0, true) ==
                      ggml_hexagon_session_recovery_action::recreate_session,
                  true);

    // 6. Blocking #1 regression: fatal 0xc teardown MUST still call htp_iface_stop
    //    (avoiding AEE_EITEMBUSY and permanent VTCM/ctx leak) and retain any
    //    quarantined rpcmem whose DSP unmap is unconfirmed by vendored htp/main.c.
    {
        const auto healthy = ggml_hexagon_plan_session_teardown(
            /*valid_iface=*/true, /*dsp_fatal=*/false, /*stop_err=*/0, /*quarantined_count=*/0);
        check_eq_bool("teardown.healthy.stop", healthy.call_iface_stop, true);
        check_eq_bool("teardown.healthy.pre_unmap", healthy.pre_unmap_before_stop, true);
        check_eq_bool("teardown.healthy.q_opqueue", healthy.quarantine_opqueue_shm, false);
        check_eq_bool("teardown.healthy.retain", healthy.retain_quarantine, false);

        const auto fatal_timeout = ggml_hexagon_plan_session_teardown(
            /*valid_iface=*/true, /*dsp_fatal=*/true, /*stop_err=*/0, /*quarantined_count=*/3);
        check_eq_bool("teardown.fatal_0xc.stop", fatal_timeout.call_iface_stop, true);
        check_eq_bool("teardown.fatal_0xc.no_pre_unmap", fatal_timeout.pre_unmap_before_stop, false);
        check_eq_bool("teardown.fatal_0xc.q_opqueue_ok", fatal_timeout.quarantine_opqueue_shm, false);
        check_eq_bool("teardown.fatal_0xc.retain", fatal_timeout.retain_quarantine, true);

        const auto fatal_stop_fail = ggml_hexagon_plan_session_teardown(
            /*valid_iface=*/true, /*dsp_fatal=*/true,
            /*stop_err=*/static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE_DSP), /*quarantined_count=*/0);
        check_eq_bool("teardown.stop_fail.stop", fatal_stop_fail.call_iface_stop, true);
        check_eq_bool("teardown.stop_fail.q_opqueue", fatal_stop_fail.quarantine_opqueue_shm, true);
        check_eq_bool("teardown.stop_fail.retain", fatal_stop_fail.retain_quarantine, true);

        const auto partial_init = ggml_hexagon_plan_session_teardown(
            /*valid_iface=*/false, /*dsp_fatal=*/false, /*stop_err=*/0, /*quarantined_count=*/0);
        check_eq_bool("teardown.partial_init.no_stop", partial_init.call_iface_stop, false);
        check_eq_bool("teardown.partial_init.no_pre_unmap", partial_init.pre_unmap_before_stop, false);
        check_eq_bool("teardown.partial_init.no_q_opqueue", partial_init.quarantine_opqueue_shm, false);
        check_eq_bool("teardown.partial_init.no_retain", partial_init.retain_quarantine, false);
    }

    // 7. Blocking #2 regression: ggml_hexagon_event_synchronize() fence wait with
    //    DEFAULT spin_check_stride (4096) must pass was_blocking=wait_state.escalated
    //    so post-escalation 1 ms sleeps check the timeout on EVERY iteration rather
    //    than overshooting by 4096+ ms.
    {
        ggml_hexagon_wait_policy pol{};
        pol.wait_timeout_ms  = 1000;
        pol.spin_escalate_ms = 50;
        // Explicitly keep default spin_check_stride == 4096.
        check_eq_size("fence.default_stride", static_cast<size_t>(pol.spin_check_stride), 4096u);

        ggml_hexagon_wait_state ws(pol);
        uint64_t now_ms          = 0;
        uint32_t spin_iters      = 0;
        uint32_t escalated_iters = 0;
        bool     timed_out       = false;

        // First advance through spin phase until escalation at 50 ms.
        for (; spin_iters < 200000; ++spin_iters) {
            const auto dec = ws.on_empty(/*want_spin=*/true, /*was_blocking=*/ws.escalated, [&]() {
                return now_ms;
            });
            if (dec.use_blocking_read) {
                break;
            }
            if ((spin_iters + 1) % pol.spin_check_stride == 0) {
                now_ms += 25;  // reaches 50 ms after 2 stride checks
            }
        }
        check_eq_bool("fence.escalated", ws.escalated, true);
        check_eq_size("fence.escalated_at_ms", static_cast<size_t>(now_ms), 50u);

        // Once escalated, each 1 ms sleep passes was_blocking=ws.escalated (true);
        // timeout MUST fire promptly at 1000 ms (950 sleep iterations, << 4096).
        for (; escalated_iters < 2000; ++escalated_iters) {
            now_ms += 1;
            const auto dec = ws.on_empty(/*want_spin=*/true, /*was_blocking=*/ws.escalated, [&]() {
                return now_ms;
            });
            if (dec.timed_out) {
                timed_out = true;
                break;
            }
        }
        check_eq_bool("fence.timed_out_promptly", timed_out, true);
        check_eq_size("fence.timeout_elapsed_ms", static_cast<size_t>(now_ms), 1000u);
        check_eq_bool("fence.no_4096_overshoot", escalated_iters < 1000u, true);

        // Contrast: demonstrate that hardcoding was_blocking=false would fail to
        // observe timeout even after 1500 ms (1500 < 4096 stride).
        ggml_hexagon_wait_state buggy_ws(pol);
        uint64_t buggy_ms = 0;
        for (uint32_t i = 0; i < pol.spin_check_stride * 3; ++i) {
            if ((i + 1) % pol.spin_check_stride == 0) {
                buggy_ms += 25;
            }
            const auto dec = buggy_ws.on_empty(/*want_spin=*/true, /*was_blocking=*/false, [&]() {
                return buggy_ms;
            });
            if (dec.use_blocking_read) {
                break;
            }
        }
        bool buggy_timed_out_at_1500 = false;
        for (uint32_t i = 0; i < 1500; ++i) {
            buggy_ms += 1;
            if (buggy_ws.on_empty(/*want_spin=*/true, /*was_blocking=*/false, [&]() {
                    return buggy_ms;
                }).timed_out) {
                buggy_timed_out_at_1500 = true;
                break;
            }
        }
        check_eq_bool("fence.bug_repro_would_overshoot", buggy_timed_out_at_1500, false);
    }

    // 8. Blocking #3 regression: response packet shape & sequence validation MUST
    //    precede op_queue->pop() so corrupt/out-of-order seq never indexes op_cache
    //    or triggers GGML_ASSERT inside pop().
    {
        constexpr uint32_t kRspSize = 32u;
        check_eq_bool("rsp.valid",
                      ggml_hexagon_validate_opbatch_rsp(kRspSize, kRspSize, 1u, 7u, 7u) ==
                          ggml_hexagon_rsp_check_status::ok,
                      true);
        check_eq_bool("rsp.bad_size",
                      ggml_hexagon_validate_opbatch_rsp(kRspSize - 8u, kRspSize, 1u, 7u, 7u) ==
                          ggml_hexagon_rsp_check_status::bad_packet_shape,
                      true);
        check_eq_bool("rsp.bad_ndbufs_0",
                      ggml_hexagon_validate_opbatch_rsp(kRspSize, kRspSize, 0u, 7u, 7u) ==
                          ggml_hexagon_rsp_check_status::bad_packet_shape,
                      true);
        check_eq_bool("rsp.bad_ndbufs_2",
                      ggml_hexagon_validate_opbatch_rsp(kRspSize, kRspSize, 2u, 7u, 7u) ==
                          ggml_hexagon_rsp_check_status::bad_packet_shape,
                      true);

        // Simulate flush_pending() guard order: bad seq must never reach pop().
        uint32_t pop_calls = 0;
        const uint64_t bad_seqs[] = { 0u, 6u, 8u, 0xDEADBEEFu };
        for (uint64_t bad_seq : bad_seqs) {
            const auto st = ggml_hexagon_validate_opbatch_rsp(kRspSize, kRspSize, 1u, bad_seq, 7u);
            check_eq_bool("rsp.seq_mismatch", st == ggml_hexagon_rsp_check_status::seq_mismatch, true);
            if (st == ggml_hexagon_rsp_check_status::ok) {
                ++pop_calls;
            }
        }
        check_eq_size("rsp.pop_not_called_on_bad_seq", static_cast<size_t>(pop_calls), 0u);
    }

    // 9. PR #627 Item 2 regression: stale or errored producer event MUST be
    //    rejected BEFORE submitting a cross-device wait.
    {
        check_eq_bool("evwait.ok",
                      ggml_hexagon_check_event_wait(5u, false, false, 2u, 2u) ==
                          ggml_hexagon_event_wait_status::ok,
                      true);
        check_eq_bool("evwait.unrecorded",
                      ggml_hexagon_check_event_wait(0u, false, false, 2u, 99u) ==
                          ggml_hexagon_event_wait_status::noop_unrecorded,
                      true);
        check_eq_bool("evwait.consumer_err",
                      ggml_hexagon_check_event_wait(0u, true, false, 2u, 2u) ==
                          ggml_hexagon_event_wait_status::consumer_in_error,
                      true);
        check_eq_bool("evwait.producer_err",
                      ggml_hexagon_check_event_wait(5u, false, true, 2u, 2u) ==
                          ggml_hexagon_event_wait_status::producer_in_error,
                      true);
        // Errored producer event_record() zeroes seq; healthy consumer MUST still
        // see producer_in_error rather than treating seq==0 as noop_unrecorded.
        check_eq_bool("evwait.producer_err_zero_seq",
                      ggml_hexagon_check_event_wait(0u, false, true, 0u, 0u) ==
                          ggml_hexagon_event_wait_status::producer_in_error,
                      true);
        check_eq_bool("evwait.producer_err_zero_seq_same_gen",
                      ggml_hexagon_check_event_wait(0u, false, true, 2u, 2u) ==
                          ggml_hexagon_event_wait_status::producer_in_error,
                      true);
        check_eq_bool("evwait.stale_producer",
                      ggml_hexagon_check_event_wait(5u, false, false, 2u, 3u) ==
                          ggml_hexagon_event_wait_status::stale_producer_event,
                      true);

        uint32_t cross_device_waits_submitted = 0;
        if (ggml_hexagon_check_event_wait(5u, false, false, 2u, 3u) ==
            ggml_hexagon_event_wait_status::ok) {
            ++cross_device_waits_submitted;
        }
        check_eq_size("evwait.stale_skips_cross_device_wait",
                      static_cast<size_t>(cross_device_waits_submitted), 0u);
    }

    // 10. PR #627 Item 3 regression: BOTH response-drain paths (flush_pending
    //     and drain_and_clear_nonfatal_error) MUST zero-initialize the response
    //     buffer and validate byte count BEFORE reading `rsp.seq`.
    {
        struct MockRsp {
            uint64_t seq;
            uint32_t status;
            uint32_t n_ops;
            uint64_t reserved;
        };
        struct MockDbuf {
            int    fd;
            size_t size;
        };

        auto run_short_rsp_suite = [&](const char * label, bool want_spin, bool invoke_pop) {
            const uint32_t short_sizes[] = { 0u, 4u, 8u, static_cast<uint32_t>(sizeof(MockRsp) - 1u) };
            for (uint32_t short_sz : short_sizes) {
                uint64_t req_seq            = 1;
                uint64_t rsp_seq            = 0;
                uint32_t expected_seq_calls = 0;
                uint32_t pop_calls          = 0;
                bool     saw_zero_init      = false;

                ggml_hexagon_wait_policy pol{};
                pol.wait_timeout_ms = 1000;

                const auto res = ggml_hexagon_drain_opbatch_responses<MockRsp, MockDbuf>(
                    /*all=*/true,
                    want_spin,
                    pol,
                    [&]() { return rsp_seq < req_seq; },
                    []() { return false; },
                    [&](bool /*blocking*/, uint32_t * flags, uint32_t * n_dbufs, MockDbuf * dbuf,
                        uint32_t /*max_rsp_size*/, uint32_t * rsp_size, MockRsp * rsp) -> int {
                        saw_zero_init = (*flags == 0u && *n_dbufs == 0u && *rsp_size == 0u &&
                                         dbuf->fd == 0 && dbuf->size == 0u &&
                                         rsp->seq == 0u && rsp->status == 0u &&
                                         rsp->n_ops == 0u && rsp->reserved == 0u);
                        // Write ONLY `short_sz` bytes (leaving trailing bytes untouched).
                        // Even if the first 8 bytes happen to match expected_seq=1,
                        // byte-count validation must fail with BAD_RESPONSE before seq is read.
                        uint8_t partial[sizeof(MockRsp)] = {};
                        const uint64_t fake_seq = 1u;
                        std::memcpy(partial, &fake_seq, sizeof(fake_seq));
                        if (short_sz > 0u) {
                            std::memcpy(rsp, partial, short_sz);
                        }
                        *rsp_size = short_sz;
                        *n_dbufs  = 1u;
                        return 0;
                    },
                    [&]() {
                        ++expected_seq_calls;
                        return rsp_seq + 1;
                    },
                    [&](const MockRsp & r, const MockDbuf &) {
                        if (invoke_pop) {
                            ++pop_calls;
                        }
                        rsp_seq = r.seq;
                    },
                    []() -> uint64_t { return 0u; });

                check_eq_bool(label, saw_zero_init, true);
                check_eq_bool(label, res.status == ggml_hexagon_drain_status::BAD_RESPONSE, true);
                check_eq_size(label, static_cast<size_t>(res.last_rsp_size), static_cast<size_t>(short_sz));
                check_eq_size(label, static_cast<size_t>(expected_seq_calls), 0u);
                check_eq_size(label, static_cast<size_t>(pop_calls), 0u);
                check_eq_size(label, static_cast<size_t>(rsp_seq), 0u);
            }

            // Also verify n_dbufs == 0 rejects before seq read.
            {
                uint64_t req_seq            = 1;
                uint64_t rsp_seq            = 0;
                uint32_t expected_seq_calls = 0;
                ggml_hexagon_wait_policy pol{};
                const auto res = ggml_hexagon_drain_opbatch_responses<MockRsp, MockDbuf>(
                    /*all=*/true, want_spin, pol,
                    [&]() { return rsp_seq < req_seq; },
                    []() { return false; },
                    [&](bool, uint32_t *, uint32_t * n_dbufs, MockDbuf *, uint32_t max_sz,
                        uint32_t * rsp_size, MockRsp * rsp) -> int {
                        rsp->seq  = 1u;
                        *rsp_size = max_sz;
                        *n_dbufs  = 0u;
                        return 0;
                    },
                    [&]() { ++expected_seq_calls; return rsp_seq + 1; },
                    [&](const MockRsp & r, const MockDbuf &) { rsp_seq = r.seq; },
                    []() -> uint64_t { return 0u; });
                check_eq_bool(label, res.status == ggml_hexagon_drain_status::BAD_RESPONSE, true);
                check_eq_size(label, static_cast<size_t>(expected_seq_calls), 0u);
            }

            // Full-size valid packet succeeds, and full-size bad seq yields SEQ_MISMATCH without pop.
            {
                uint64_t req_seq   = 2;
                uint64_t rsp_seq   = 0;
                uint32_t pop_calls = 0;
                int      reads     = 0;
                ggml_hexagon_wait_policy pol{};
                const auto res = ggml_hexagon_drain_opbatch_responses<MockRsp, MockDbuf>(
                    /*all=*/true, want_spin, pol,
                    [&]() { return rsp_seq < req_seq; },
                    []() { return false; },
                    [&](bool, uint32_t *, uint32_t * n_dbufs, MockDbuf *, uint32_t max_sz,
                        uint32_t * rsp_size, MockRsp * rsp) -> int {
                        ++reads;
                        rsp->seq  = (reads == 1) ? 1u : 99u;
                        *rsp_size = max_sz;
                        *n_dbufs  = 1u;
                        return 0;
                    },
                    [&]() { return rsp_seq + 1; },
                    [&](const MockRsp & r, const MockDbuf &) {
                        if (invoke_pop) {
                            ++pop_calls;
                        }
                        rsp_seq = r.seq;
                    },
                    []() -> uint64_t { return 0u; });
                check_eq_bool(label, res.status == ggml_hexagon_drain_status::SEQ_MISMATCH, true);
                check_eq_size(label, static_cast<size_t>(res.got_seq), 99u);
                check_eq_size(label, static_cast<size_t>(res.expected_seq), 2u);
                check_eq_size(label, static_cast<size_t>(rsp_seq), 1u);
                check_eq_size(label, static_cast<size_t>(pop_calls), invoke_pop ? 1u : 0u);
            }
        };

        // Path 1: flush_pending() (spin_poll=true, pop callback enabled)
        run_short_rsp_suite("drain.flush_pending.short_rsp", /*want_spin=*/true, /*invoke_pop=*/true);
        // Path 2: drain_and_clear_nonfatal_error() (blocking only, no op_queue->pop)
        run_short_rsp_suite("drain.error_recovery.short_rsp", /*want_spin=*/false, /*invoke_pop=*/false);
    }
}

void test_moss_fusion_arch_gate() {
    check_eq_size("moss.min_arch", static_cast<size_t>(kGgmlHexagonMossFusionMinArch), 79);

    // SD_MOSS_QKV_EPI_FUSED parsing: unset / non-"0" enables; "0" disables (0 fusion hits).
    check_eq_bool("moss.epi_env.null", ggml_hexagon_sd_parse_moss_qkv_epi_fused(nullptr), true);
    check_eq_bool("moss.epi_env.empty", ggml_hexagon_sd_parse_moss_qkv_epi_fused(""), true);
    check_eq_bool("moss.epi_env.one", ggml_hexagon_sd_parse_moss_qkv_epi_fused("1"), true);
    check_eq_bool("moss.epi_env.zero", ggml_hexagon_sd_parse_moss_qkv_epi_fused("0"), false);

    // Pre-v79 architectures lack native HVX FP32 arithmetic and must stay disabled.
    for (int arch : { -1, 0, 68, 73, 75, 78 }) {
        check_eq_bool("moss.pre_v79.disabled", ggml_hexagon_sd_supports_moss_fusions(arch), false);
        check_eq_bool("moss.qk_norm.pre_v79.disabled",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, true, true, true), false);
    }

    // v79, v81, and v85+ all share native HVX FP32 ops and 2D DMA-backed kernels (DMA64 safe on v81+).
    for (int arch : { 79, 80, 81, 85, 89 }) {
        check_eq_bool("moss.v79plus.enabled", ggml_hexagon_sd_supports_moss_fusions(arch), true);
        check_eq_bool("moss.qk_norm.v79plus.enabled",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, true, true, true), true);
        // 5th gate (MUL_MAT_QK_NORM / SD_MOSS_QKV_EPI_FUSED=0) must also honor env, single-device, and opfusion flags.
        check_eq_bool("moss.qk_norm.env_off",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(
                          arch, ggml_hexagon_sd_parse_moss_qkv_epi_fused("0"), true, true),
                      false);
        check_eq_bool("moss.qk_norm.multi_dev_off",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, true, false, true), false);
        check_eq_bool("moss.qk_norm.flag_off",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, true, true, false), false);
    }
}

void test_moss_qk_norm_dma64_gating() {
    // Exhaustive matrix over arch x dma64 x (w_q_extended, w_k_extended):
    //   - both-low (0,0), only-Q-high (1,0), only-K-high (0,1), both-high (1,1)
    //   - DMA64-off fallback (dma64=false): always safe across all archs
    //   - <= v79 with DMA64-on: safe only when both w_q and w_k are 32-bit
    //   - v81 and v85 with DMA64-on: safe for all 4 combinations (40-bit 2D DMA)
    const int archs[] = { 73, 75, 79, 81, 85 };
    for (int arch : archs) {
        for (int dma64_i = 0; dma64_i <= 1; ++dma64_i) {
            const bool dma64 = (dma64_i != 0);
            for (int wq_i = 0; wq_i <= 1; ++wq_i) {
                for (int wk_i = 0; wk_i <= 1; ++wk_i) {
                    const bool wq_ext = (wq_i != 0);
                    const bool wk_ext = (wk_i != 0);
                    const bool expected = !dma64 || arch > 79 || (!wq_ext && !wk_ext);
                    const bool actual = ggml_hexagon_sd_qk_norm_weights_dma64_safe(
                        arch, dma64, wq_ext, wk_ext);
                    check_eq_bool("moss.qk_norm.dma64_safe", actual, expected);
                }
            }
        }
    }
}

void test_graph_cache_and_dynamic_mbuf_config() {
    auto lookup_from = [](const std::unordered_map<std::string, std::string> & env) {
        return [env](const char * name) -> const char * {
            const auto it = env.find(name);
            return it == env.end() ? nullptr : it->second.c_str();
        };
    };
    const ggml_hexagon_sd_runtime_overrides none;

    // Default graph_cache_entries matches GGML_HEXAGON_SD_GRAPH_CACHE_DEFAULT_ENTRIES (64).
    {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({}));
        check_eq_size("gcache.def.entries", cfg.graph_cache_entries, 64u);
        check_eq_bool("gcache.def.dyn_guard", cfg.mbuf_dynamic_guard, true);
        check_eq_size("gcache.def.warnings", cfg.warnings.size(), 0u);
    }

    // Valid upper bound 128 and dynamic guard disable.
    {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "SD_HEXAGON_GRAPH_CACHE_ENTRIES", "128" },
            { "SD_HEXAGON_MBUF_DYNAMIC_GUARD", "0" },
        }));
        check_eq_size("gcache.max.entries", cfg.graph_cache_entries, 128u);
        check_eq_bool("gcache.max.dyn_guard", cfg.mbuf_dynamic_guard, false);
        check_eq_size("gcache.max.warnings", cfg.warnings.size(), 0u);
    }

    // Out-of-range 129 and 0 warn and keep default 64.
    for (const char * bad : { "0", "129", "-4", "abc" }) {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "SD_HEXAGON_GRAPH_CACHE_ENTRIES", bad },
        }));
        check_eq_size("gcache.bad.entries", cfg.graph_cache_entries, 64u);
        check_eq_size("gcache.bad.warnings", cfg.warnings.size(), 1u);
    }

    // Legacy GGML_HEXAGON_* vars are ignored.
    {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "GGML_HEXAGON_GRAPH_CACHE_ENTRIES", "16" },
            { "GGML_HEXAGON_MBUF_DYNAMIC_GUARD", "0" },
        }));
        check_eq_size("gcache.legacy.entries", cfg.graph_cache_entries, 64u);
        check_eq_bool("gcache.legacy.dyn_guard", cfg.mbuf_dynamic_guard, true);
        check_eq_size("gcache.legacy.ignored", cfg.ignored_legacy_envs.size(), 2u);
    }
}

void test_dit_fusion_config_toggles() {
    auto lookup_from = [](const std::unordered_map<std::string, std::string> & env) {
        return [env](const char * name) -> const char * {
            const auto it = env.find(name);
            return it == env.end() ? nullptr : it->second.c_str();
        };
    };

    const ggml_hexagon_sd_runtime_overrides none;
    // Defaults: all three shared DiT fusion toggles enabled, zero warnings.
    {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({}));
        check_eq_bool("dit_cfg.def.nx_swiglu", cfg.nx_swiglu, true);
        check_eq_bool("dit_cfg.def.dead_alloc", cfg.nx_swiglu_dead_alloc, true);
        check_eq_bool("dit_cfg.def.norm_hoist", cfg.norm_mod_hoist_fuse, true);
        check_eq_size("dit_cfg.def.warnings", cfg.warnings.size(), 0);
    }

    // Legacy GGML_HEXAGON_* toggles are ignored and recorded in ignored_legacy_envs.
    {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "GGML_HEXAGON_NX_SWIGLU", "0" },
            { "GGML_HEXAGON_NX_SWIGLU_DEAD_ALLOC", "0" },
            { "GGML_HEXAGON_NORM_MOD_HOIST_FUSE", "0" },
            { "GGML_HEXAGON_KREA_NORM_MOD_FUSE", "0" },
        }));
        check_eq_bool("dit_cfg.legacy.nx_swiglu", cfg.nx_swiglu, true);
        check_eq_bool("dit_cfg.legacy.dead_alloc", cfg.nx_swiglu_dead_alloc, true);
        check_eq_bool("dit_cfg.legacy.norm_hoist", cfg.norm_mod_hoist_fuse, true);
        check_eq_size("dit_cfg.legacy.ignored", cfg.ignored_legacy_envs.size(), 4);
    }

    // SD_HEXAGON_NORM_MOD_HOIST_FUSE overrides fallback SD_HEXAGON_KREA_NORM_MOD_FUSE.
    {
        const auto cfg_fallback = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "SD_HEXAGON_NX_SWIGLU", "0" },
            { "SD_HEXAGON_NX_SWIGLU_DEAD_ALLOC", "off" },
            { "SD_HEXAGON_KREA_NORM_MOD_FUSE", "0" },
        }));
        check_eq_bool("dit_cfg.fb.nx_swiglu", cfg_fallback.nx_swiglu, false);
        check_eq_bool("dit_cfg.fb.dead_alloc", cfg_fallback.nx_swiglu_dead_alloc, false);
        check_eq_bool("dit_cfg.fb.norm_hoist", cfg_fallback.norm_mod_hoist_fuse, false);

        const auto cfg_override = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "SD_HEXAGON_NORM_MOD_HOIST_FUSE", "1" },
            { "SD_HEXAGON_KREA_NORM_MOD_FUSE", "0" },
        }));
        check_eq_bool("dit_cfg.ov.norm_hoist", cfg_override.norm_mod_hoist_fuse, true);
    }

    // Invalid boolean emits warning and keeps default true.
    {
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, lookup_from({
            { "SD_HEXAGON_NX_SWIGLU", "maybe" },
            { "SD_HEXAGON_NORM_MOD_HOIST_FUSE", "bogus" },
        }));
        check_eq_bool("dit_cfg.bad.nx_swiglu", cfg.nx_swiglu, true);
        check_eq_bool("dit_cfg.bad.norm_hoist", cfg.norm_mod_hoist_fuse, true);
        check_eq_size("dit_cfg.bad.warnings", cfg.warnings.size(), 2);
    }
}

}  // namespace

int main() {
    test_arch_profiles();
    test_precedence_and_partial_overrides();
    test_cross_engine_env_isolation();
    test_malformed_inputs_fallback();
    test_sd_config_full_isolation_and_validation();
    test_sd_hexagon_wait_watchdog_and_recovery();
    test_moss_fusion_arch_gate();
    test_moss_qk_norm_dma64_gating();
    test_graph_cache_and_dynamic_mbuf_config();
    test_dit_fusion_config_toggles();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-memory-policy: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-memory-policy: all checks passed\n");
    return 0;
}
