// Host-only unit tests for ggml-hexagon-mem-policy.h (vendored sdcpp backend).
// Verifies architecture-generation defaults, override precedence, partial
// overrides, cross-engine GGML_HEXAGON_MBUF isolation, and malformed input
// fallback without requiring a Hexagon SDK or Android device.

#include "ggml-hexagon-mem-policy.h"
#include "ggml-hexagon-sd-config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
    {
        // Diagnostic v81 override must match JNI policy accounting: 3072M dyn
        // with a 512M total cap resolves to 512M before the vmem ceiling.
        const auto r = ggml_hexagon_resolve_memory_policy(81, "3072M,512M,512M", nullptr);
        check_eq_size("clamp3.dyn", r.mbuf_dyn, mib(512));
        check_eq_size("clamp3.static", r.mbuf_static, mib(512));
        check_eq_size("clamp3.total", r.mbuf_total, mib(512));
        check_eq_size("clamp3.reported", r.reported_total, mib(512));
        check_eq_str("clamp3.source", r.source, "param_override+fallback");
        check_eq_size("clamp3.warnings", r.warnings.size(), 1);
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
        check_eq_size("iso.opfusion", static_cast<size_t>(cfg.opfusion), 1);
        check_eq_bool("iso.batch_stats", cfg.batch_stats, false);
        check_eq_size("iso.profile", static_cast<size_t>(cfg.profile), 0);
        check_eq_size("iso.fa_bc", cfg.fa_bc, 0);
        check_eq_bool("iso.mm_debug", cfg.mm_debug, false);
        check_eq_bool("iso.no_rope_apply", cfg.no_rope_apply, false);
        check_eq_bool("iso.rope_debug", cfg.rope_debug, false);
        check_eq_bool("iso.im2col_debug", cfg.im2col_debug, false);
        check_eq_size("iso.ignored_count", cfg.ignored_legacy_envs.size(), 18);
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

    // 5. Sub-512M SD_HEXAGON_VMEM is rejected (kMinVmemBytes guard); valid v81 DMA64=0 honored.
    {
        const std::unordered_map<std::string, std::string> env = {
            {"SD_HEXAGON_VMEM", "128M"},
            {"SD_HEXAGON_DMA64", "0"},
        };
        const ggml_hexagon_sd_runtime_overrides none{};
        const auto cfg = ggml_hexagon_sd_resolve_config(81, none, make_lookup(env));
        check_eq_size("minvmem.kept", cfg.vmem, mib(3200));
        check_eq_bool("v81.dma64_off", cfg.dma64, false);
        check_eq_size("minvmem.warnings", cfg.warnings.size(), 1);
    }
}

void test_vmem_clamp_and_batch_fit_eval() {
    // 1. High-RAM v81 "3072M,1536M,6144M" fits inside 3200M default_vmem with zero warnings.
    {
        const auto r = ggml_hexagon_resolve_memory_policy(81, "3072M,1536M,6144M", nullptr, mib(3200));
        check_eq_size("v81_3072.dyn", r.mbuf_dyn, mib(3072));
        check_eq_size("v81_3072.static", r.mbuf_static, mib(1536));
        check_eq_size("v81_3072.total", r.mbuf_total, mib(6144));
        check_eq_str("v81_3072.source", r.source, "param_override");
        check_eq_size("v81_3072.warnings", r.warnings.size(), 0);
    }

    // 2. mbuf_dyn exceeding effective vmem is clamped with warning (both explicit and default vmem).
    {
        const auto r = ggml_hexagon_resolve_memory_policy(81, "4096M,1536M,6144M", nullptr, mib(3200));
        check_eq_size("clamp_vmem1.dyn", r.mbuf_dyn, mib(3200));
        check_eq_size("clamp_vmem1.static", r.mbuf_static, mib(1536));
        check_eq_size("clamp_vmem1.total", r.mbuf_total, mib(6144));
        check_eq_str("clamp_vmem1.source", r.source, "param_override+fallback");
        check_eq_size("clamp_vmem1.warnings", r.warnings.size(), 1);
    }
    {
        // Lowered SD_HEXAGON_VMEM=2048M clamps 3072M mbuf_dyn down to 2048M.
        const auto r = ggml_hexagon_resolve_memory_policy(81, "3072M,1536M,6144M", nullptr, mib(2048));
        check_eq_size("clamp_vmem2.dyn", r.mbuf_dyn, mib(2048));
        check_eq_str("clamp_vmem2.source", r.source, "param_override+fallback");
        check_eq_size("clamp_vmem2.warnings", r.warnings.size(), 1);
    }
    {
        // v73 default_vmem=3000M clamps 3100M mbuf_dyn when effective_vmem is omitted (0).
        const auto r = ggml_hexagon_resolve_memory_policy(73, "3100M,128M,4096M", nullptr);
        check_eq_size("clamp_vmem3.dyn", r.mbuf_dyn, mib(3000));
        check_eq_str("clamp_vmem3.source", r.source, "param_override+fallback");
        check_eq_size("clamp_vmem3.warnings", r.warnings.size(), 1);
    }

    // 3. Deterministic batch-fit evaluation (exact boundary, ops/bufs/tens/vmem rejections, overflow).
    {
        const auto ok = ggml_hexagon_eval_batch_fit(
            0, 1, 1280,
            0, 2, 64,
            0, 4, 512,
            0, mib(3196), mib(3196));
        check_eq_bool("fit.exact.fits", ok.fits(), true);
        check_eq_str("fit.exact.str", ggml_hexagon_fit_reject_reason_str(ok.reason), "ok");
    }
    {
        // DION-9 reproduction: empty batch with multi-chunk wan_vae op (3072M + 720M > 3196M).
        const auto rej = ggml_hexagon_eval_batch_fit(
            0, 1, 1280,
            0, 2, 64,
            0, 3, 512,
            0, mib(3072) + mib(720), mib(3196));
        check_eq_bool("fit.vmem.fits", rej.fits(), false);
        check_eq_size("fit.vmem.reason", static_cast<size_t>(rej.reason), static_cast<size_t>(GGML_HEXAGON_FIT_VMEM));
        check_eq_size("fit.vmem.would", rej.would_vmem, mib(3792));
        check_eq_str("fit.vmem.str", ggml_hexagon_fit_reject_reason_str(rej.reason), "vmem");
    }
    {
        const auto rej_ops = ggml_hexagon_eval_batch_fit(1280, 1, 1280, 0, 1, 64, 0, 1, 512, 0, mib(1), mib(3200));
        check_eq_size("fit.ops.reason", static_cast<size_t>(rej_ops.reason), static_cast<size_t>(GGML_HEXAGON_FIT_OPS));

        const auto rej_bufs = ggml_hexagon_eval_batch_fit(0, 1, 1280, 64, 1, 64, 0, 1, 512, 0, mib(1), mib(3200));
        check_eq_size("fit.bufs.reason", static_cast<size_t>(rej_bufs.reason), static_cast<size_t>(GGML_HEXAGON_FIT_BUFS));

        const auto rej_tens = ggml_hexagon_eval_batch_fit(0, 1, 1280, 0, 1, 64, 512, 1, 512, 0, mib(1), mib(3200));
        check_eq_size("fit.tens.reason", static_cast<size_t>(rej_tens.reason), static_cast<size_t>(GGML_HEXAGON_FIT_TENS));
    }
    {
        // Overflow-safe saturating addition must never wrap past SIZE_MAX and report fit=true.
        const size_t near_max = std::numeric_limits<size_t>::max() - 16;
        const auto rej_ovf = ggml_hexagon_eval_batch_fit(
            0, 1, 1280,
            0, 1, 64,
            0, 1, 512,
            near_max, 64, mib(3200));
        check_eq_bool("fit.ovf.fits", rej_ovf.fits(), false);
        check_eq_size("fit.ovf.reason", static_cast<size_t>(rej_ovf.reason), static_cast<size_t>(GGML_HEXAGON_FIT_VMEM));
        check_eq_size("fit.ovf.sat", rej_ovf.would_vmem, std::numeric_limits<size_t>::max());
    }
}

void test_moss_fusion_arch_gate() {
    check_eq_size("moss.min_arch", static_cast<size_t>(kGgmlHexagonMossFusionMinArch), 79);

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
        // 5th gate (MUL_MAT_QK_NORM / SD_MOSS_QKV_EPI_FUSED) must also honor env, single-device, and opfusion flags.
        check_eq_bool("moss.qk_norm.env_off",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, false, true, true), false);
        check_eq_bool("moss.qk_norm.multi_dev_off",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, true, false, true), false);
        check_eq_bool("moss.qk_norm.flag_off",
                      ggml_hexagon_sd_supports_moss_qk_norm_fusion(arch, true, true, false), false);
    }
}

}  // namespace

int main() {
    test_arch_profiles();
    test_precedence_and_partial_overrides();
    test_cross_engine_env_isolation();
    test_malformed_inputs_fallback();
    test_sd_config_full_isolation_and_validation();
    test_vmem_clamp_and_batch_fit_eval();
    test_moss_fusion_arch_gate();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-memory-policy: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-memory-policy: all checks passed\n");
    return 0;
}
