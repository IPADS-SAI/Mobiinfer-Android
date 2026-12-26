// Host-only unit tests for ggml-hexagon-mem-policy.h (vendored sdcpp backend).
// Verifies architecture-generation defaults, override precedence, partial
// overrides, cross-engine GGML_HEXAGON_MBUF isolation, and malformed input
// fallback without requiring a Hexagon SDK or Android device.

#include "ggml-hexagon-mem-policy.h"
#include "ggml-hexagon-mmap-ledger.h"
#include "ggml-hexagon-sd-config.h"
#include "htp/htp-opbuf-mask.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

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

void check_eq_int(const char * label, int actual, int expected) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL [%s]: actual=%d expected=%d\n", label, actual, expected);
        ++g_failures;
    }
}

void check_eq_u64(const char * label, uint64_t actual, uint64_t expected) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL [%s]: actual=%llu expected=%llu\n",
                     label, (unsigned long long) actual, (unsigned long long) expected);
        ++g_failures;
    }
}

void test_te_cut_stride_clamping() {
    // Tight 32-bit windows (v73=2304M, v75=2560M, boundary=2688M) -> cap at 8
    check_eq_int("clamp.v73.24", ggml_hexagon_clamp_te_cut_stride(24, mib(2304)), 8);
    check_eq_int("clamp.v75.24", ggml_hexagon_clamp_te_cut_stride(24, mib(2560)), 8);
    check_eq_int("clamp.v75.12", ggml_hexagon_clamp_te_cut_stride(12, mib(2560)), 8);
    check_eq_int("clamp.2688.24", ggml_hexagon_clamp_te_cut_stride(24, mib(2688)), 8);
    // Respect smaller explicit stride
    check_eq_int("clamp.v75.6", ggml_hexagon_clamp_te_cut_stride(6, mib(2560)), 6);
    check_eq_int("clamp.v73.4", ggml_hexagon_clamp_te_cut_stride(4, mib(2304)), 4);

    // Constrained mid budget (2689M..3583M) -> cap at 12
    check_eq_int("clamp.2689.24", ggml_hexagon_clamp_te_cut_stride(24, mib(2689)), 12);
    check_eq_int("clamp.3072.24", ggml_hexagon_clamp_te_cut_stride(24, mib(3072)), 12);
    check_eq_int("clamp.3583.24", ggml_hexagon_clamp_te_cut_stride(24, mib(3583)), 12);
    check_eq_int("clamp.3072.10", ggml_hexagon_clamp_te_cut_stride(10, mib(3072)), 10);

    // High-tier budgets (>= 3584M: v79=4096M, v81+=4608M) -> unchanged
    check_eq_int("clamp.3584.24", ggml_hexagon_clamp_te_cut_stride(24, mib(3584)), 24);
    check_eq_int("clamp.v79.24", ggml_hexagon_clamp_te_cut_stride(24, mib(4096)), 24);
    check_eq_int("clamp.v81.24", ggml_hexagon_clamp_te_cut_stride(24, mib(4608)), 24);

    // Edge cases: unknown budget (0) or non-positive stride pass through safely
    check_eq_int("clamp.zero_budget", ggml_hexagon_clamp_te_cut_stride(24, 0), 24);
    check_eq_int("clamp.zero_stride", ggml_hexagon_clamp_te_cut_stride(0, mib(2560)), 0);
}

void test_mmap_ledger_and_unwind_fault_injection() {
    ggml_hexagon_mmap_ledger ledger;
    check_eq_bool("ledger.init_untainted", ledger.is_tainted(), false);
    check_eq_size("ledger.init_bufs", ledger.current_bufs(), 0);
    check_eq_u64("ledger.init_bytes", ledger.current_bytes(), 0);

    // Track 6 mapped buffers (simulating TE segment 1 + weight blocks before failure).
    for (int i = 0; i < 6; ++i) {
        ledger.record_map(mib(128));
    }
    check_eq_size("ledger.mapped_bufs", ledger.current_bufs(), 6);
    check_eq_u64("ledger.mapped_bytes", ledger.current_bytes(), mib(768));
    check_eq_size("ledger.peak_bufs", ledger.max_bufs(), 6);
    check_eq_u64("ledger.peak_bytes", ledger.max_bytes(), mib(768));

    // Unmapping 2 buffers lowers active counters while preserving peaks.
    ledger.record_unmap(mib(128));
    ledger.record_unmap(mib(128));
    check_eq_size("ledger.after_unmap_bufs", ledger.current_bufs(), 4);
    check_eq_u64("ledger.after_unmap_bytes", ledger.current_bytes(), mib(512));
    check_eq_size("ledger.peak_bufs_preserved", ledger.max_bufs(), 6);
    check_eq_u64("ledger.peak_bytes_preserved", ledger.max_bytes(), mib(768));

    // Fault-inject fastrpc_mmap failure (-EINVAL / 0x00000001) on node #3 of 6
    // inside ggml_hexagon_run_graph_with_unwind using a fake session whose
    // flush_sync() (which invokes flush_async()) is strictly separated from
    // flush_pending().
    struct FakeHexagonSession {
        ggml_hexagon_mmap_ledger ledger;
        int enqueued = 0;
        int reset_calls = 0;
        int drain_pending_calls = 0;
        int flush_async_calls = 0;

        void reset_batch() { ++reset_calls; }
        void flush_pending_only() { ++drain_pending_calls; }
        void flush_async() { ++flush_async_calls; }
        void flush_sync() { flush_async(); flush_pending_only(); }
    } fake_sess;
    fake_sess.ledger.record_map(mib(128));

    const std::vector<int> nodes = { 0, 1, 2, 3, 4, 5 };
    const size_t kFailSize = 523550720u;  // ~499.3 MiB
    std::string captured_err;

    const bool ok = ggml_hexagon_run_graph_with_unwind(
        nodes,
        [&]() { return fake_sess.ledger.is_tainted(); },
        [&](int node) {
            if (node == 2) {
                fake_sess.ledger.record_map_failure(kFailSize, 2 /* delayed */, 0x00000001u);
                throw std::runtime_error("ggml-hex: fastrpc_mmap failed (injected -EINVAL)");
            }
            ++fake_sess.enqueued;
        },
        [&]() { fake_sess.reset_batch(); },
        [&]() { fake_sess.flush_pending_only(); },
        [&](const char * what) { captured_err = what ? what : ""; });

    // Only healthy runs call flush_sync(); failed runs must never invoke flush_async().
    if (ok) {
        fake_sess.flush_sync();
    }

    check_eq_bool("unwind.failed_return", ok, false);
    check_eq_bool("unwind.session_tainted", fake_sess.ledger.is_tainted(), true);
    check_eq_int("unwind.enqueued_before_fault", fake_sess.enqueued, 2);
    check_eq_int("unwind.reset_batch_called_once", fake_sess.reset_calls, 1);
    check_eq_int("unwind.drain_pending_called_once", fake_sess.drain_pending_calls, 1);
    check_eq_int("unwind.flush_async_never_called", fake_sess.flush_async_calls, 0);
    check_eq_size("unwind.failed_count", fake_sess.ledger.failed_count.load(), 1);
    check_eq_size("unwind.last_err", fake_sess.ledger.last_failed_err.load(), 0x00000001u);
    check_eq_u64("unwind.last_bytes", fake_sess.ledger.last_failed_bytes.load(), kFailSize);
    check_eq_bool("unwind.captured_msg", captured_err.find("fastrpc_mmap") != std::string::npos, true);

    // Subsequent graph compute on tainted session must fail fast with zero enqueues.
    int second_enqueued = 0;
    const bool ok2 = ggml_hexagon_run_graph_with_unwind(
        nodes,
        [&]() { return fake_sess.ledger.is_tainted(); },
        [&](int) { ++second_enqueued; },
        [&]() { fake_sess.reset_batch(); },
        [&]() { fake_sess.flush_pending_only(); },
        [&](const char *) {});
    check_eq_bool("unwind.fast_fail_when_tainted", ok2, false);
    check_eq_int("unwind.fast_fail_zero_enqueues", second_enqueued, 0);
    check_eq_int("unwind.fast_fail_no_extra_reset", fake_sess.reset_calls, 1);
    check_eq_int("unwind.fast_fail_no_extra_drain", fake_sess.drain_pending_calls, 1);

    // Healthy unwind path completes all nodes and calls flush_sync() -> flush_async().
    FakeHexagonSession healthy_sess;
    const bool ok_healthy = ggml_hexagon_run_graph_with_unwind(
        nodes,
        [&]() { return healthy_sess.ledger.is_tainted(); },
        [&](int) { ++healthy_sess.enqueued; },
        [&]() { healthy_sess.reset_batch(); },
        [&]() { healthy_sess.flush_pending_only(); },
        [&](const char *) {});
    if (ok_healthy) {
        healthy_sess.flush_sync();
    }
    check_eq_bool("unwind.healthy_return", ok_healthy, true);
    check_eq_int("unwind.healthy_all_enqueued", healthy_sess.enqueued, 6);
    check_eq_int("unwind.healthy_flush_async_called", healthy_sess.flush_async_calls, 1);
    check_eq_int("unwind.healthy_zero_resets", healthy_sess.reset_calls, 0);

    // Tainted-session reset gate: only safe when all backends, buffers, and events are 0.
    check_eq_bool("reset.untainted_never_resets",
                  ggml_hexagon_should_reset_tainted_session(false, 0, 0, 0), false);
    check_eq_bool("reset.blocked_by_backend",
                  ggml_hexagon_should_reset_tainted_session(true, 1, 0, 0), false);
    check_eq_bool("reset.blocked_by_buffer",
                  ggml_hexagon_should_reset_tainted_session(true, 0, 1, 0), false);
    check_eq_bool("reset.blocked_by_event",
                  ggml_hexagon_should_reset_tainted_session(true, 0, 0, 1), false);
    check_eq_bool("reset.allowed_when_all_zero",
                  ggml_hexagon_should_reset_tainted_session(true, 0, 0, 0), true);

    // Saturating atomic decrement never underflows.
    std::atomic<uint32_t> cnt{1};
    check_eq_size("dec_sat.1_to_0", ggml_hexagon_atomic_dec_sat(cnt), 0);
    check_eq_size("dec_sat.0_stays_0", ggml_hexagon_atomic_dec_sat(cnt), 0);
    check_eq_size("dec_sat.final_0", cnt.load(), 0);

    // Extra unmaps saturate safely at 0.
    for (int i = 0; i < 10; ++i) {
        ledger.record_unmap(mib(256));
    }
    check_eq_size("ledger.unmap_sat_bufs", ledger.current_bufs(), 0);
    check_eq_u64("ledger.unmap_sat_bytes", ledger.current_bytes(), 0);

    ledger.reset();
    check_eq_bool("ledger.reset_untainted", ledger.is_tainted(), false);
    check_eq_size("ledger.reset_peak_bufs", ledger.max_bufs(), 0);
    check_eq_u64("ledger.reset_peak_bytes", ledger.max_bytes(), 0);
}

void test_vendored_htp_opbuf_mask_64bit() {
    check_eq_size("mask.max_mmaps", HTP_MAX_MMAPS, 64);
    check_eq_size("mask.bits", HTP_OPBUF_MASK_BITS, 64);

    // Regression for 32-bit `1 << 32` UB aliasing slot 0 on x86 / dropping live
    // slots 32..63 on Hexagon DSP.
    uint64_t mask = 0;
    htp_opbuf_mask_set(&mask, 32u);
    check_eq_bool("mask.slot32_set", htp_opbuf_mask_test(mask, 32u), true);
    check_eq_bool("mask.slot0_not_aliased", htp_opbuf_mask_test(mask, 0u), false);

    // Test every slot 0..63 independently (including 31 and 63 MSB).
    for (uint32_t i = 0; i < 64u; ++i) {
        uint64_t single = 0;
        htp_opbuf_mask_set(&single, i);
        check_eq_bool("mask.single_self", htp_opbuf_mask_test(single, i), true);
        if (i != 0u) {
            check_eq_bool("mask.single_no_slot0", htp_opbuf_mask_test(single, 0u), false);
        }
        if (i != 63u) {
            check_eq_bool("mask.single_no_slot63", htp_opbuf_mask_test(single, 63u), false);
        }
        htp_opbuf_mask_clear(&single, i);
        check_eq_u64("mask.single_cleared", single, 0ull);
    }

    // Out-of-range and NULL inputs are safely ignored without UB.
    mask = 0;
    htp_opbuf_mask_set(nullptr, 0u);
    htp_opbuf_mask_clear(nullptr, 0u);
    htp_opbuf_mask_set(&mask, 64u);
    htp_opbuf_mask_set(&mask, 100u);
    htp_opbuf_mask_set(&mask, 0xffffffffu);
    check_eq_u64("mask.oor_ignored", mask, 0ull);
    check_eq_bool("mask.oor_test_64", htp_opbuf_mask_test(~0ull, 64u), false);
    check_eq_bool("mask.oor_test_max", htp_opbuf_mask_test(~0ull, 0xffffffffu), false);
}

}  // namespace

int main() {
    test_arch_profiles();
    test_precedence_and_partial_overrides();
    test_cross_engine_env_isolation();
    test_malformed_inputs_fallback();
    test_sd_config_full_isolation_and_validation();
    test_moss_fusion_arch_gate();
    test_te_cut_stride_clamping();
    test_mmap_ledger_and_unwind_fault_injection();
    test_vendored_htp_opbuf_mask_64bit();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-memory-policy: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-memory-policy: all checks passed\n");
    return 0;
}
