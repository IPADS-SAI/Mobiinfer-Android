// Host L0 & ASan/UBSan test suite for MiniCPM-o 5.5 Omni MoE optimizations:
//   1. Generalized zero-extra-RAM non-uniform per-layer decode window planner
//      (omni_fixed_window_layer_widths / omni_fixed_window_layer_windows)
//      integrated with real llama_moe::config::parse_layer_windows() across
//      W=32/48/56/64/80/96/120/160, unaligned windows, exhaustive (W,K) sweep,
//      and negative/boundary fallbacks (W=0/1/16/248/INT_MAX, non-40-layer, etc.).
//   2. Persistent hot-expert history path resolution (omni_resolve_hot_cache_path)
//      across writable dirs, real read-only (chmod 0555) dirs, fallback priority,
//      stem sanitization, and ScopedEnvGuard transactional rollback.
//   3. Real llama_moe_slot_runtime integration covering:
//      - Cold-start sequential pre-fill -> first-session persistence -> warm-start
//        0-miss hit parity;
//      - Corrupted / truncated / wrong-dimension / oversized prewarm file
//        fail-closed fallback and clean atomic recovery on retry;
//      - Read-only directory save failure (0 .tmp.* leftovers, 0 crash) and
//        clean retry once writable;
//      - Non-uniform LLAMA_MOE_LAYER_WINDOWS applied to real llama_model and
//        llama_moe_slot_runtime with exact budget conservation.

#include "android_env_guard.h"
#include "ggml-cpp.h"
#include "llama-context.h"
#include "llama-cpp.h"
#include "llama-graph.h"
#include "llama-model-loader.h"
#include "llama-model.h"
#include "llama-moe-config.h"
#include "llama-moe-hot-cache.h"
#include "llama-moe-slot.h"
#include "moe-fixture-common.h"
#include "omni.h"
#include "omni-impl.h"
#include "token2wav/token2wav-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using namespace moe_fixture;

int g_failures = 0;

void check_cond(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check_cond(#expr, (bool) (expr), __LINE__)

void require(bool ok, const std::string & why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

#ifndef _WIN32
bool is_writable_dir_posix(const std::string & path) {
    if (path.empty() || ::access(path.c_str(), W_OK | X_OK) != 0) {
        return false;
    }
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

struct ScopedReadOnlyDir {
    std::filesystem::path dir;
    bool                  locked = false;

    explicit ScopedReadOnlyDir(const std::filesystem::path & p) : dir(p) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (!ec && ::chmod(dir.c_str(), 0555) == 0) {
            locked = true;
        }
    }

    void unlock() {
        if (locked) {
            ::chmod(dir.c_str(), 0755);
            locked = false;
        }
    }

    ~ScopedReadOnlyDir() {
        unlock();
    }

    ScopedReadOnlyDir(const ScopedReadOnlyDir &) = delete;
    ScopedReadOnlyDir & operator=(const ScopedReadOnlyDir &) = delete;
};
#endif

// ----------------------------------------------------------------------------
// 1. Non-uniform fixed-window layer planner: multi-tier, exhaustive, negative
// ----------------------------------------------------------------------------
void test_nonuniform_layer_windows_exhaustive_and_parser_roundtrip() {
    // Verify exact SM8750 W=48 K<=3 (kW48Min32) AND K=4 (kW48Min40) parity with PR #963.
    const std::array<int, 40> expected_w48_k2 = {
        104, 104, 104,  88,  64,  64,  56,  48,  48,  48,
         64,  64,  48,  32,  32,  32,  32,  32,  32,  32,
         32,  32,  56,  48,  32,  32,  32,  32,  32,  32,
         48,  48,  48,  48,  48,  48,  32,  32,  32,  48,
    };
    for (int k : { 0, 1, 2, 3 }) {
        const auto ws = omni_fixed_window_layer_widths(48, k, 40, 256, 8);
        CHECK(ws.size() == 40);
        for (size_t i = 0; i < 40; ++i) {
            CHECK(ws[i] == expected_w48_k2[i]);
        }
    }
    const std::array<int, 40> expected_w48_k4 = {
        80, 80, 80, 72, 64, 64, 56, 48, 40, 40,
        64, 64, 48, 40, 40, 40, 40, 40, 40, 40,
        40, 40, 56, 40, 40, 40, 40, 40, 40, 40,
        40, 40, 40, 48, 48, 40, 40, 40, 40, 48,
    };
    {
        const auto ws = omni_fixed_window_layer_widths(48, 4, 40, 256, 8);
        CHECK(ws.size() == 40);
        for (size_t i = 0; i < 40; ++i) {
            CHECK(ws[i] == expected_w48_k4[i]);
        }
    }

    // Verify multi-tier non-48 slots (32, 48, 56, 64, 80, 96, 120, 160) + unaligned (25, 35, 72, 247)
    // round-trip cleanly through the production llama_moe::config::parse_layer_windows() parser!
    struct Case { int w; int k; };
    const std::vector<Case> key_cases = {
        { 25, 0 }, { 32, 0 }, { 32, 1 }, { 32, 2 },
        { 35, 0 }, { 48, 0 }, { 48, 2 }, { 48, 3 }, { 48, 4 },
        { 56, 4 }, { 64, 0 }, { 64, 2 }, { 64, 4 }, { 64, 6 },
        { 72, 3 }, { 80, 0 }, { 80, 2 }, { 80, 4 }, { 96, 4 },
        { 120, 4 }, { 160, 4 }, { 174, 15 }, { 200, 0 }, { 247, 0 },
    };
    for (const auto & tc : key_cases) {
        const auto ws = omni_fixed_window_layer_widths(tc.w, tc.k, 40, 256, 8);
        const std::string spec = omni_fixed_window_layer_windows(tc.w, tc.k, 40, 256, 8);
        CHECK(ws.size() == 40);
        CHECK(!spec.empty());

        const auto parsed = llama_moe::config::parse_layer_windows(spec.c_str(), 40, tc.w, 8, 1024);
        CHECK(parsed.ignored.empty());
        CHECK(parsed.widths.size() == 40);

        int64_t sum = 0;
        int min_w = parsed.widths[0];
        int max_w = parsed.widths[0];
        for (size_t i = 0; i < 40; ++i) {
            CHECK(parsed.widths[i] == ws[i]);
            sum += parsed.widths[i];
            min_w = std::min(min_w, parsed.widths[i]);
            max_w = std::max(max_w, parsed.widths[i]);
        }
        const int req_min = std::max(24, (tc.k + 1) * 8);
        CHECK(sum == 40LL * tc.w);
        CHECK(min_w >= req_min);
        CHECK(min_w >= tc.w - 16);
        CHECK(max_w <= 248);
        // L0-L3 must be strictly boosted above uniform base window.
        for (size_t i = 0; i < 4; ++i) {
            CHECK(parsed.widths[i] > tc.w);
        }
        // Monotonicity across demand tiers.
        CHECK(parsed.widths[0] >= parsed.widths[3]);
        CHECK(parsed.widths[3] >= parsed.widths[4]);
        CHECK(parsed.widths[4] >= parsed.widths[6]);
        CHECK(parsed.widths[6] >= parsed.widths[7]);
        CHECK(parsed.widths[7] >= parsed.widths[13]);
    }

    // Spot-check exact calibrated W=32 (floor 24, L0-L2=64) and W=64 (floor 48, L0-L2=120).
    {
        const auto w32 = omni_fixed_window_layer_widths(32, 0, 40, 256, 8);
        CHECK(w32.size() == 40 && w32[0] == 64 && w32[3] == 48 && w32[4] == 40 && w32[7] == 32 && w32[13] == 24);
        const auto w64 = omni_fixed_window_layer_widths(64, 0, 40, 256, 8);
        CHECK(w64.size() == 40 && w64[0] == 120 && w64[3] == 104 && w64[4] == 80 && w64[6] == 72 && w64[7] == 64 && w64[13] == 48);
    }

    // Exhaustive sweep over all (W, K) in [0..260] x [-1..34]: zero invariant violations!
    int valid_profiles = 0;
    for (int w = 0; w <= 260; ++w) {
        for (int k = -1; k <= 34; ++k) {
            const auto ws = omni_fixed_window_layer_widths(w, k, 40, 256, 8);
            const int64_t min_w = (k >= 0) ? std::max<int64_t>(24, (int64_t(k) + 1) * 8) : 0;
            const bool expect_nonempty = (k >= 0 && w > min_w && w < 248);
            CHECK(!ws.empty() == expect_nonempty);
            if (!ws.empty()) {
                ++valid_profiles;
                int64_t sum = 0;
                int lo = ws[0];
                int hi = ws[0];
                for (int v : ws) {
                    sum += v;
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                CHECK(sum == 40LL * w);
                CHECK(lo >= min_w);
                CHECK(lo >= w - 16);
                CHECK(hi <= 248);
                CHECK(ws[0] >= ws[3] && ws[3] >= ws[4] && ws[4] >= ws[6] && ws[6] >= ws[7] && ws[7] >= ws[13]);
            }
        }
    }
    CHECK(valid_profiles > 3000);

    // Negative & boundary fallbacks (must return empty / uniform).
    CHECK(omni_fixed_window_layer_windows(-1, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(0, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(1, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(16, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(24, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(32, 3, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, 5, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(248, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(256, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(INT_MAX, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(64, -1, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(64, INT_MAX, 40, 256, 8).empty());
    // Non-40-layer / non-256-expert / non-8-used models cleanly fall back to uniform.
    for (int bad_layers : { -1, 0, 1, 28, 32, 39, 41, 48, 64 }) {
        CHECK(omni_fixed_window_layer_windows(48, 2, bad_layers, 256, 8).empty());
        CHECK(omni_fixed_window_layer_windows(64, 2, bad_layers, 256, 8).empty());
    }
    for (int bad_exp : { 0, 64, 128, 512 }) {
        CHECK(omni_fixed_window_layer_windows(48, 2, 40, bad_exp, 8).empty());
    }
    for (int bad_used : { 0, 1, 4, 16 }) {
        CHECK(omni_fixed_window_layer_windows(48, 2, 40, 256, bad_used).empty());
    }
}

// ----------------------------------------------------------------------------
// 2. Hot-cache path resolution (real filesystem + chmod 0555) & ScopedEnvGuard
// ----------------------------------------------------------------------------
void test_hot_cache_path_resolution_and_env_guard_rollback() {
    TempDir tmp("omni-hc-path");

    const auto rw_model_dir = tmp.path / "rw_models";
    const auto rw_omni_dir  = tmp.path / "rw_omni";
    const auto rw_cache_dir = tmp.path / "rw_cache";
    std::error_code ec;
    std::filesystem::create_directories(rw_model_dir, ec);
    std::filesystem::create_directories(rw_omni_dir, ec);
    std::filesystem::create_directories(rw_cache_dir, ec);
    CHECK(!ec);

    // Stem edge cases with predicate.
    auto always_writable = [](const std::string &) { return true; };
    CHECK(omni_resolve_hot_cache_path("/a/b/minicpm-o55.gguf", "", "", always_writable) ==
          "/a/b/minicpm-o55.moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("/a/b/foo.bar.gguf", "", "", always_writable) ==
          "/a/b/foo.bar.moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("/a/b/..", "", "", always_writable) ==
          "/a/b/moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("/a/b/.", "", "", always_writable) ==
          "/a/b/moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("/minicpm.gguf", "", "", always_writable) ==
          "/minicpm.moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("minicpm.gguf", "/m/", "", always_writable) ==
          "/m/minicpm.moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("", "/m/", "", always_writable) ==
          "/m/moe_hot_experts.v1.prewarm");
    CHECK(omni_resolve_hot_cache_path("/a/b/m.gguf", "/m", "/c", [](const std::string &) { return false; }).empty());

#ifndef _WIN32
    // Real filesystem writable model dir matches MoeRuntime naming 1-to-1.
    const std::string rw_llm = (rw_model_dir / "minicpm-o55-les-hexagon.gguf").string();
    CHECK(omni_resolve_hot_cache_path(rw_llm, rw_omni_dir.string(), rw_cache_dir.string(), is_writable_dir_posix) ==
          (rw_model_dir / "minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm").string());

    // Real read-only directory (chmod 0555) tests (skip EACCES check only if running as root).
    if (::geteuid() != 0) {
        ScopedReadOnlyDir ro_llm_dir(tmp.path / "ro_llm");
        ScopedReadOnlyDir ro_omni_dir(tmp.path / "ro_omni");
        CHECK(ro_llm_dir.locked && ro_omni_dir.locked);
        CHECK(!is_writable_dir_posix(ro_llm_dir.dir.string()));

        const std::string ro_llm = (ro_llm_dir.dir / "minicpm-o55-les-hexagon.gguf").string();
        // Falls back to writable model_dir when llm parent is read-only.
        CHECK(omni_resolve_hot_cache_path(ro_llm, rw_omni_dir.string(), rw_cache_dir.string(), is_writable_dir_posix) ==
              (rw_omni_dir / "minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm").string());

        // Falls back to writable cache_dir (disambiguated) when both llm parent and model_dir are read-only.
        const std::string cache_fb = omni_resolve_hot_cache_path(
            ro_llm, ro_omni_dir.dir.string(), rw_cache_dir.string(), is_writable_dir_posix);
        CHECK(cache_fb.rfind((rw_cache_dir / "minicpm-o55-les-hexagon.").string(), 0) == 0);
        CHECK(cache_fb.size() > (rw_cache_dir / "minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm").string().size());

        // Returns empty when all candidate directories are read-only.
        ScopedReadOnlyDir ro_cache_dir(tmp.path / "ro_cache");
        CHECK(ro_cache_dir.locked);
        CHECK(omni_resolve_hot_cache_path(
                  ro_llm, ro_omni_dir.dir.string(), ro_cache_dir.dir.string(), is_writable_dir_posix).empty());

        // Scenario 1B: Read-only model + Android shared sidecar view (<cacheDir>/omni-sidecars-<UUID>).
        // Even though the ephemeral view is writable, hot-expert history MUST skip the view and
        // land in persistent cache_dir root with a cross-UUID stable filename that survives view deletion.
        const auto view1 = rw_cache_dir / "omni-sidecars-11111111-2222-3333-4444-555555555555";
        const auto view2 = rw_cache_dir / "omni-sidecars-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
        std::filesystem::create_directories(view1 / "models", ec);
        std::filesystem::create_directories(view2 / "models", ec);
        CHECK(!ec);
        const std::string ro_experts = (ro_omni_dir.dir / "experts-htp-tiled").string();
        const std::string res_1b_u1 = omni_resolve_hot_cache_path(
            ro_llm, view1.string(), rw_cache_dir.string(), ro_experts, ro_llm, is_writable_dir_posix);
        const std::string res_1b_u2 = omni_resolve_hot_cache_path(
            ro_llm, view2.string(), rw_cache_dir.string(), ro_experts, ro_llm, is_writable_dir_posix);
        CHECK(!res_1b_u1.empty() && res_1b_u1 == res_1b_u2);
        CHECK(res_1b_u1.find("omni-sidecars-") == std::string::npos);
        CHECK(std::filesystem::path(res_1b_u1).parent_path() == rw_cache_dir);
        CHECK(write_text(res_1b_u1, "persist-1b\n"));
        std::filesystem::remove_all(view1, ec);
        CHECK(!ec && std::filesystem::exists(res_1b_u1));

        // Scenario 1A (symlink isolateLlm=true, writable real model): canonical symlink target
        // resolves back to the real writable model directory so chat & duplex share history.
        std::filesystem::create_directories(view1 / "models", ec);
        const auto real_rw_root = tmp.path / "real_rw_model";
        const auto real_rw_models = real_rw_root / "models";
        const auto real_rw_experts = real_rw_root / "experts-htp-tiled";
        std::filesystem::create_directories(real_rw_models, ec);
        std::filesystem::create_directories(real_rw_experts, ec);
        const auto real_rw_gguf = real_rw_models / "minicpm-o55-les-hexagon.gguf";
        CHECK(write_text(real_rw_gguf.string(), "gguf"));
        const auto sym_in_view = view1 / "models" / "minicpm-o55-les-hexagon.gguf";
        std::filesystem::create_symlink(real_rw_gguf, sym_in_view, ec);
        CHECK(!ec);
        const std::string canon_sym = std::filesystem::canonical(sym_in_view, ec).string();
        CHECK(!ec);
        const std::string res_1a_sym = omni_resolve_hot_cache_path(
            sym_in_view.string(), view1.string(), rw_cache_dir.string(),
            real_rw_experts.string(), canon_sym, is_writable_dir_posix);
        CHECK(res_1a_sym == (real_rw_models / "minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm").string());
        CHECK(res_1a_sym.find("omni-sidecars-") == std::string::npos);

        // Scenario 1A (hard link isolateLlm=true, writable real model): even when canonical()
        // cannot look past a hard link inside the ephemeral view, experts_dir recovers the real
        // persistent model directory (`<real_root>/models`) and skips the ephemeral view.
        const auto hard_in_view = view2 / "models" / "minicpm-o55-les-hexagon.gguf";
        std::filesystem::create_hard_link(real_rw_gguf, hard_in_view, ec);
        CHECK(!ec);
        const std::string res_1a_hard_rw = omni_resolve_hot_cache_path(
            hard_in_view.string(), view2.string(), rw_cache_dir.string(),
            real_rw_experts.string(), hard_in_view.string(), is_writable_dir_posix);
        CHECK(res_1a_hard_rw == (real_rw_models / "minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm").string());
        CHECK(res_1a_hard_rw.find("omni-sidecars-") == std::string::npos);

        // Scenario 1A (hard link isolateLlm=true, read-only real model): falls back to persistent
        // cache_dir root using stable experts_dir hash (identical across view1 & view2 UUIDs!).
        const auto real_ro_root = tmp.path / "real_ro_model";
        const auto real_ro_models = real_ro_root / "models";
        const auto real_ro_experts = real_ro_root / "experts-htp-tiled";
        std::filesystem::create_directories(real_ro_models, ec);
        std::filesystem::create_directories(real_ro_experts, ec);
        const auto real_ro_gguf = real_ro_models / "minicpm-o55-les-hexagon.gguf";
        CHECK(write_text(real_ro_gguf.string(), "gguf"));
        const auto hard_ro_v1 = view1 / "models" / "minicpm-o55-ro.gguf";
        const auto hard_ro_v2 = view2 / "models" / "minicpm-o55-ro.gguf";
        std::filesystem::create_hard_link(real_ro_gguf, hard_ro_v1, ec);
        std::filesystem::create_hard_link(real_ro_gguf, hard_ro_v2, ec);
        CHECK(!ec);
        ScopedReadOnlyDir lock_ro_models(real_ro_models);
        ScopedReadOnlyDir lock_ro_root(real_ro_root);
        CHECK(lock_ro_models.locked && lock_ro_root.locked);
        const std::string res_1a_hard_ro_u1 = omni_resolve_hot_cache_path(
            hard_ro_v1.string(), view1.string(), rw_cache_dir.string(),
            real_ro_experts.string(), hard_ro_v1.string(), is_writable_dir_posix);
        const std::string res_1a_hard_ro_u2 = omni_resolve_hot_cache_path(
            hard_ro_v2.string(), view2.string(), rw_cache_dir.string(),
            real_ro_experts.string(), hard_ro_v2.string(), is_writable_dir_posix);
        CHECK(!res_1a_hard_ro_u1.empty() && res_1a_hard_ro_u1 == res_1a_hard_ro_u2);
        CHECK(res_1a_hard_ro_u1.find("omni-sidecars-") == std::string::npos);
        CHECK(std::filesystem::path(res_1a_hard_ro_u1).parent_path() == rw_cache_dir);
        CHECK(write_text(res_1a_hard_ro_u1, "persist-1a-ro\n"));
        std::filesystem::remove_all(view1, ec);
        std::filesystem::remove_all(view2, ec);
        CHECK(std::filesystem::exists(res_1a_hard_ro_u1));

        // Symlinked Android cache_dir alias (/data/data/... vs /data/user/0/...) still excludes
        // omni-sidecars-<UUID> views via path component check.
        const std::string alias_res = omni_resolve_hot_cache_path(
            "/data/user/0/com.mobiinfer.demo/cache/omni-sidecars-99999999-aaaa/minicpm-o55.gguf",
            "/data/user/0/com.mobiinfer.demo/cache/omni-sidecars-99999999-aaaa",
            "/data/data/com.mobiinfer.demo/cache",
            "/ro/storage/minicpm-o55/experts-htp-tiled",
            "",
            [](const std::string & d) { return d.find("/data/") == 0; });
        CHECK(alias_res.find("omni-sidecars-") == std::string::npos);
        CHECK(alias_res.rfind("/data/data/com.mobiinfer.demo/cache/minicpm-o55.", 0) == 0);
    }
#endif

    // Verify empty-string env handling matches MoeRuntime (Nit #1):
    // PIN="" and FILL_EMPTY="" are treated as unset (!android_env_is_nonempty -> defaults apply),
    // while HOT_CACHE_PATH="" stays explicitly set (android_env_is_set -> user opt-out preserved).
    {
        mobiinfer::ScopedEnvGuard guard;
        CHECK(guard.set("LLAMA_MOE_PREWARM_PIN", ""));
        CHECK(guard.set("LLAMA_MOE_PREWARM_FILL_EMPTY", ""));
        CHECK(guard.set("LLAMA_MOE_HOT_CACHE_PATH", ""));
        CHECK(!mobiinfer::android_env_is_nonempty("LLAMA_MOE_PREWARM_PIN"));
        CHECK(!mobiinfer::android_env_is_nonempty("LLAMA_MOE_PREWARM_FILL_EMPTY"));
        CHECK(mobiinfer::android_env_is_set("LLAMA_MOE_HOT_CACHE_PATH"));
    }

    // Verify ScopedEnvGuard leaves zero sticky env residue on transactional failure unwind.
    const std::string prev_fill = mobiinfer::android_env_get_string("LLAMA_MOE_PREWARM_FILL_EMPTY");
    const bool had_fill = mobiinfer::android_env_is_set("LLAMA_MOE_PREWARM_FILL_EMPTY");
    const std::string prev_hc = mobiinfer::android_env_get_string("LLAMA_MOE_HOT_CACHE_PATH");
    const bool had_hc = mobiinfer::android_env_is_set("LLAMA_MOE_HOT_CACHE_PATH");
    const std::string prev_lw = mobiinfer::android_env_get_string("LLAMA_MOE_LAYER_WINDOWS");
    const bool had_lw = mobiinfer::android_env_is_set("LLAMA_MOE_LAYER_WINDOWS");
    {
        mobiinfer::ScopedEnvGuard guard;
        CHECK(guard.set("LLAMA_MOE_PREWARM_FILL_EMPTY", "1"));
        CHECK(guard.set("LLAMA_MOE_HOT_CACHE_PATH", (rw_cache_dir / "test.v1.prewarm").string()));
        CHECK(guard.set("LLAMA_MOE_LAYER_WINDOWS", omni_fixed_window_layer_windows(64, 2, 40, 256, 8)));
        CHECK(mobiinfer::android_env_is_one("LLAMA_MOE_PREWARM_FILL_EMPTY"));
        CHECK(mobiinfer::android_env_is_nonempty("LLAMA_MOE_HOT_CACHE_PATH"));
        CHECK(mobiinfer::android_env_is_nonempty("LLAMA_MOE_LAYER_WINDOWS"));
        // Simulate early return / failure unwind.
    }
    CHECK(mobiinfer::android_env_is_set("LLAMA_MOE_PREWARM_FILL_EMPTY") == had_fill);
    CHECK(mobiinfer::android_env_get_string("LLAMA_MOE_PREWARM_FILL_EMPTY") == prev_fill);
    CHECK(mobiinfer::android_env_is_set("LLAMA_MOE_HOT_CACHE_PATH") == had_hc);
    CHECK(mobiinfer::android_env_get_string("LLAMA_MOE_HOT_CACHE_PATH") == prev_hc);
    CHECK(mobiinfer::android_env_is_set("LLAMA_MOE_LAYER_WINDOWS") == had_lw);
    CHECK(mobiinfer::android_env_get_string("LLAMA_MOE_LAYER_WINDOWS") == prev_lw);
}

// ----------------------------------------------------------------------------
// 3. Real llama_moe_slot_runtime integration: corrupted/RO prewarm recovery,
//    cold->save->warm hit parity, and non-uniform per-layer cached capacities
// ----------------------------------------------------------------------------
constexpr int D = 8, F = 8, E = 32, K = 4, V = 16, TRUNK = 3;

struct synthetic_moe : llama_model_base {
    explicit synthetic_moe(const llama_model_params & p) : llama_model_base(p) {
        arch = LLM_ARCH_QWEN35MOE;
    }

    void load_arch_hparams(llama_model_loader & loader) override {
        loader.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
        loader.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers);
        hparams.n_expert_groups = 4;
        hparams.n_group_used = 2;
    }

    void load_arch_tensors(llama_model_loader & loader) override {
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { D, V }, 0);
        output   = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { D, V }, 0);
        for (int i = 0; i < TRUNK; ++i) {
            auto & l = layers[i];
            l.ffn_gate_inp       = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), { D, hparams.n_expert }, 0);
            l.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", i), { D, 1 }, 0);
            l.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i), { D, D }, 0);
        }
        load_routed_expert_tensors(loader, TRUNK, TRUNK, 0);
        auto & mtp = layers[TRUNK];
        mtp.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", TRUNK), { D, F, hparams.n_expert }, 0);
        mtp.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", TRUNK), { D, F, hparams.n_expert }, 0);
        mtp.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", TRUNK), { F, D, hparams.n_expert }, 0);
    }

    struct graph : llm_graph_context {
        graph(const synthetic_moe & m, const llm_graph_params & p) : llm_graph_context(p) {
            auto * x = build_inp_embd(m.tok_embd);
            for (int i = 0; i < TRUNK; ++i) {
                const auto & l = m.layers[i];
                auto * logits = build_expert_lookahead(m, x, i, TRUNK, l.ffn_gate_inp);
                const bool use_dec_window = use_moe_decode_window(x);
                const auto w = moe_routed_views(m, i, use_dec_window);
                auto * out = build_moe_ffn(
                    x, l.ffn_gate_inp, w.up, w.gate, w.down, nullptr,
                    n_expert, n_expert_used, LLM_FFN_SILU, true, 1.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, i, logits, w.gate_up);
                auto * gate   = ggml_sigmoid(ctx0, build_lora_mm(l.ffn_gate_inp_shexp, x));
                auto * shared = ggml_mul(ctx0, build_lora_mm(l.ffn_up_shexp, x), gate);
                x = ggml_add(ctx0, x, ggml_add(ctx0, out, shared));
            }
            if (auto * ids = build_inp_out_ids()) {
                x = ggml_get_rows(ctx0, x, ids);
            }
            res->t_embd = x;
            res->t_logits = build_lora_mm(m.output, x);
            ggml_build_forward_expand(gf, res->t_logits);
        }
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & p) const override {
        return std::make_unique<graph>(*this, p);
    }
};

std::string build_external_moe_fixture(const TempDir & tmp) {
    GgufBuilder b;
    LLM_KV kv(LLM_ARCH_QWEN35MOE);
    b.set_str("general.architecture", "qwen35moe");
    b.set_str("tokenizer.ggml.model", "no_vocab");
    auto set = [&](llm_kv key, int val) { b.set_u32(kv(key).c_str(), (uint32_t) val); };
    set(LLM_KV_VOCAB_SIZE, V);
    set(LLM_KV_CONTEXT_LENGTH, 64);
    set(LLM_KV_EMBEDDING_LENGTH, D);
    set(LLM_KV_BLOCK_COUNT, TRUNK + 1);
    set(LLM_KV_NEXTN_PREDICT_LAYERS, 1);
    set(LLM_KV_FEED_FORWARD_LENGTH, F * K);
    set(LLM_KV_ATTENTION_HEAD_COUNT, 1);
    set(LLM_KV_EXPERT_COUNT, E);
    set(LLM_KV_EXPERT_USED_COUNT, K);
    set(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, F);

    auto add = [&](std::string name, int a, int c) {
        require(b.add_f32(name.c_str(), { a, c }, gen_matrix(name, a, c)), name);
    };
    add("token_embd.weight", D, V);
    add("output.weight", D, V);

    nlohmann::json doc = {
        { "schema_version", 1 },
        { "experts_kind", "omni_moe_gguf" },
        { "layout", "layer_major_expert" },
        { "model", { { "arch", "qwen35moe" }, { "expert_count", E }, { "expert_used_count", K } } }
    };
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    doc["expert_order"]["direction"] = "position_to_logical";

    for (int i = 0; i < TRUNK; ++i) {
        auto name = [i](const std::string & role) {
            return "blk." + std::to_string(i) + ".ffn_" + role + ".weight";
        };
        add(name("gate_inp"), D, E);
        add(name("gate_inp_shexp"), D, 1);
        add(name("up_shexp"), D, D);
        const auto gate = gen_matrix(name("gate_exps"), D, F, E);
        const auto up   = gen_matrix(name("up_exps"), D, F, E);
        const auto down = gen_matrix(name("down_exps"), F, D, E);
        const std::string shard = "expert" + std::to_string(i) + ".bin";
        const size_t stride = 3 * D * F;
        std::vector<float> data((size_t) E * stride);

        auto add_role = [&](const char * key, int a, int c, size_t offset, const std::vector<float> & w) {
            require(b.add_f32(name(key).c_str(), { a, c, E }, std::vector<float>(w.size(), -1.0f)), key);
            for (int e = 0; e < E; ++e) {
                std::copy_n(w.data() + (size_t) e * a * c, (size_t) a * c, data.data() + (size_t) e * stride + offset);
            }
            doc["entries"].push_back({
                { "layer", i },
                { "tensor_family", "ffn_" + std::string(key) },
                { "tensor_name", name(key) },
                { "quant_type", "F32" },
                { "shape", { a, c, E } },
                { "exact_byte_length", E * a * c * 4 },
                { "bytes_per_expert", a * c * 4 },
                { "repacked_file", shard },
                { "repacked_offset", offset * 4 },
                { "expert_stride", stride * 4 },
            });
        };
        add_role("gate_exps", D, F, 0, gate);
        add_role("up_exps", D, F, D * F, up);
        add_role("down_exps", F, D, 2 * D * F, down);
        doc["expert_order"]["orders"][std::to_string(i)] = order;
        require(write_file(tmp.file(shard.c_str()), data.data(), data.size() * sizeof(float)), shard);
    }
    for (const auto * role : { "gate_exps", "up_exps", "down_exps" }) {
        const std::string name = "blk." + std::to_string(TRUNK) + ".ffn_" + role + ".weight";
        const bool down = role[0] == 'd';
        require(b.add_f32(name.c_str(), { down ? F : D, down ? D : F, E },
                std::vector<float>((size_t) (D * F) * E, 0.25f)), name);
    }
    require(write_text(tmp.file("manifest.json"), doc.dump()), "manifest");
    const std::string gguf_path = tmp.file("minicpm-o55-fixture.gguf");
    require(b.write(gguf_path), "GGUF");
    return gguf_path;
}

std::unique_ptr<synthetic_moe> load_fixture_model(const std::string & gguf_path, const std::string & experts_dir) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.moe_experts_path = experts_dir.c_str();
    mp.moe_slot_bank = E;

    auto m = std::make_unique<synthetic_moe>(mp);
    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, gguf_path, splits, nullptr, false, false, false, false, nullptr, nullptr);
    m->load_hparams(ml);
    m->load_vocab(ml);
    m->load_stats(ml);
    require(m->load_tensors(ml), "fixture load_tensors failed");
    return m;
}

void run_decode_step(llama_moe_slot_runtime & rt, int32_t token_id, const std::vector<std::vector<int32_t>> & layer_experts) {
    ggml_context_ptr gctx(ggml_init({ 65536, nullptr, true }));
    auto * ids    = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_I32, K, 1);
    auto * mapped = ggml_dup_tensor(gctx.get(), ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(gctx.get(), ggml_backend_cpu_buffer_type()));
    require(buf != nullptr, "step tensor buffer");

    rt.begin_ubatch(&token_id, &token_id, 1);
    for (int il = 0; il < TRUNK; ++il) {
        auto * dst_e = static_cast<int32_t *>(ids->data);
        for (int j = 0; j < K; ++j) {
            dst_e[j] = layer_experts[(size_t) il][(size_t) j];
        }
        rt.process(il, ids, mapped, /*deferred=*/false);
        const auto * out_s = static_cast<const int32_t *>(mapped->data);
        for (int j = 0; j < K; ++j) {
            CHECK(out_s[j] >= 0);
        }
    }
    llama_moe::step_runtime_state st{};
    rt.capture_step_state(st);
    rt.finish_graph_step(1, true, st);
}

void test_runtime_corrupted_readonly_and_nonuniform_windows() {
    TempDir tmp("omni-moe-rt");
    const std::string gguf_path = build_external_moe_fixture(tmp);

    // A. Non-uniform LLAMA_MOE_LAYER_WINDOWS applied to real model + slot runtime:
    //    base=12, L0=16 (+4), L1=12 (0), L2=8 (-4) -> exact sum = 36 = 3 * 12.
    {
        mobiinfer::ScopedEnvGuard env;
        env.set("LLAMA_MOE_DECODE_WINDOW", "12");
        env.set("LLAMA_MOE_LAYER_WINDOWS", "0:16,2:8");
        env.set("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        env.set("LLAMA_MOE_PHASE_REUSE", "0");
        env.set("LLAMA_MOE_CHUNK_PAGING", "0");
        env.set("LLAMA_MOE_O_DIRECT", "0");
        env.set("LLAMA_MOE_EXPERT_READY", "1");
        env.set("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        env.set("LLAMA_MOE_PREWARM_PIN", "0");
        env.set("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        env.unset("LLAMA_MOE_HOT_CACHE_PATH");

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        const auto mw = model->moe_layer_windows();
        CHECK(mw.size() == TRUNK);
        CHECK(mw[0] == 16 && mw[1] == 12 && mw[2] == 8);
        CHECK(model->moe_layer_windows_total() == 36);

        llama_moe_slot_runtime rt(*model);
        // Empty-slot pre-fill fills each layer up to its exact non-uniform width!
        CHECK(rt.layer_cached_experts(0) == 16);
        CHECK(rt.layer_cached_experts(1) == 12);
        CHECK(rt.layer_cached_experts(2) == 8);
    }

    // B. Corrupted, truncated, and partially corrupted prewarm files -> atomic whole-file rejection
    //    (layer 0 valid high IDs 30/31 MUST NOT leak in when layer 1 is invalid!), then atomic
    //    recovery overwrite on save -> warm restart hits learned experts with 0 misses!
    const std::string hc_path = tmp.file("minicpm-o55-fixture.moe_hot_experts.v1.prewarm");
    for (const std::string & bad_payload : {
             std::string("CORRUPT_HEADER\n0 1 2\n"),
             std::string("# mobiinfer-moe-hot v1 n_layer=4 n_expert=32\n0 1\n2 3\n"), // truncated
             std::string("# mobiinfer-moe-hot v1 n_layer=4 n_expert=32\n30 31\n0 999\n-\n-\n"), // partial corrupt: L0 valid, L1 OOB
         }) {
        CHECK(write_text(hc_path, bad_payload));
        {
            std::vector<std::vector<int32_t>> probe_loaded;
            std::string probe_err;
            CHECK(!llama_moe::load_hot_cache_file(hc_path, TRUNK + 1, E, probe_loaded, probe_err));
            CHECK(!probe_err.empty());
        }
        mobiinfer::ScopedEnvGuard env;
        env.set("LLAMA_MOE_DECODE_WINDOW", "12");
        env.unset("LLAMA_MOE_LAYER_WINDOWS");
        env.set("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        env.set("LLAMA_MOE_PHASE_REUSE", "0");
        env.set("LLAMA_MOE_CHUNK_PAGING", "0");
        env.set("LLAMA_MOE_O_DIRECT", "0");
        env.set("LLAMA_MOE_EXPERT_READY", "1");
        env.set("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        env.set("LLAMA_MOE_PREWARM_PIN", "0");
        env.set("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        env.set("LLAMA_MOE_HOT_CACHE_PATH", hc_path);

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        {
            llama_moe_slot_runtime rt(*model);
            // Corrupted file atomically rejected -> sequential fill loaded 0..11 cleanly,
            // so high expert IDs {28,29,30,31} MUST NOT be resident (miss increases on L0!).
            for (int il = 0; il < TRUNK; ++il) {
                CHECK(rt.layer_cached_experts(il) == 12);
            }
            const int64_t miss_before_probe = rt.counters_snapshot().miss;
            run_decode_step(rt, 0, { { 28, 29, 30, 31 }, { 28, 29, 30, 31 }, { 28, 29, 30, 31 } });
            CHECK(rt.counters_snapshot().miss >= miss_before_probe + 3 * K);
            for (int step = 0; step < 20; ++step) {
                const std::vector<int32_t> batch = (step & 1)
                    ? std::vector<int32_t>{ 28, 29, 30, 31 }
                    : std::vector<int32_t>{ 24, 25, 26, 27 };
                run_decode_step(rt, step + 1, { batch, batch, batch });
            }
            // Explicit forced save (as invoked by omni_prepare_for_reuse) atomically repairs file!
            CHECK(rt.save_hot_cache(/*force=*/true));
        }

        // Warm session reloads repaired file -> 0 misses on Turn 1 for {24..31}!
        auto model2 = load_fixture_model(gguf_path, tmp.path.string());
        llama_moe_slot_runtime rt2(*model2);
        const int64_t m0 = rt2.counters_snapshot().miss;
        run_decode_step(rt2, 1, { { 24, 25, 26, 27 }, { 24, 25, 26, 27 }, { 24, 25, 26, 27 } });
        run_decode_step(rt2, 2, { { 28, 29, 30, 31 }, { 28, 29, 30, 31 }, { 28, 29, 30, 31 } });
        CHECK(rt2.counters_snapshot().miss == m0);
    }

#ifndef _WIN32
    // C. Real read-only directory save failure -> fail-closed, 0 .tmp.* leftovers,
    //    clean retry once directory becomes writable!
    if (::geteuid() != 0) {
        ScopedReadOnlyDir ro_dir(tmp.path / "ro_save_dir");
        CHECK(ro_dir.locked);
        const std::string ro_hc_path = (ro_dir.dir / "hot.v1.prewarm").string();

        mobiinfer::ScopedEnvGuard env;
        env.set("LLAMA_MOE_DECODE_WINDOW", "12");
        env.unset("LLAMA_MOE_LAYER_WINDOWS");
        env.set("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        env.set("LLAMA_MOE_PHASE_REUSE", "0");
        env.set("LLAMA_MOE_CHUNK_PAGING", "0");
        env.set("LLAMA_MOE_O_DIRECT", "0");
        env.set("LLAMA_MOE_EXPERT_READY", "1");
        env.set("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        env.set("LLAMA_MOE_PREWARM_PIN", "0");
        env.set("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        env.set("LLAMA_MOE_HOT_CACHE_PATH", ro_hc_path);

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        llama_moe_slot_runtime rt(*model);
        for (int step = 0; step < 18; ++step) {
            const std::vector<int32_t> batch = { 20, 21, 22, 23 };
            run_decode_step(rt, step + 1, { batch, batch, batch });
        }
        // Forced save fails cleanly under read-only dir without throwing or leaking .tmp.* files.
        CHECK(!rt.save_hot_cache(/*force=*/true));
        CHECK(!std::filesystem::exists(ro_hc_path));
        int tmp_count = 0;
        for (const auto & entry : std::filesystem::directory_iterator(ro_dir.dir)) {
            if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
                ++tmp_count;
            }
        }
        CHECK(tmp_count == 0);

        // Unlock directory and retry -> forced save succeeds cleanly!
        ro_dir.unlock();
        CHECK(rt.save_hot_cache(/*force=*/true));
        CHECK(std::filesystem::exists(ro_hc_path));
        std::vector<std::vector<int32_t>> loaded;
        std::string err;
        CHECK(llama_moe::load_hot_cache_file(ro_hc_path, TRUNK + 1, E, loaded, err));
        CHECK(loaded.size() == TRUNK + 1);
    }
#endif
}

// ----------------------------------------------------------------------------
// 4. Real omni_context lifecycle hooks (omni_prepare_for_reuse & borrowed omni_free)
//    end-to-end with real llama_context + moe_slots + llama_decode().
//    Removing either llama_moe_save_hot_cache() hook in tools/omni/omni.cpp MUST fail!
// ----------------------------------------------------------------------------
void decode_single_tokens(llama_context * ctx, int n_tokens, int32_t & pos) {
    for (int i = 0; i < n_tokens; ++i) {
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch.n_tokens = 1;
        batch.token[0] = (pos + i) % V;
        batch.pos[0] = pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        CHECK(rc == 0);
    }
}

void test_omni_lifecycle_hooks_persist_hot_cache() {
    TempDir tmp("omni-lifecycle-hc");
    const std::string gguf_path = build_external_moe_fixture(tmp);

    auto make_llama_ctx = [&](const std::string & hc_path) {
        mobiinfer::ScopedEnvGuard env;
        env.set("LLAMA_MOE_DECODE_WINDOW", "12");
        env.unset("LLAMA_MOE_LAYER_WINDOWS");
        env.set("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        env.set("LLAMA_MOE_PHASE_REUSE", "0");
        env.set("LLAMA_MOE_CHUNK_PAGING", "0");
        env.set("LLAMA_MOE_O_DIRECT", "0");
        env.set("LLAMA_MOE_EXPERT_READY", "1");
        env.set("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        env.set("LLAMA_MOE_PREWARM_PIN", "0");
        env.set("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        env.set("LLAMA_MOE_HOT_CACHE_PATH", hc_path);

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        auto cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = 16;
        cp.n_ubatch = 16;
        cp.n_threads = 1;
        cp.n_threads_batch = 1;
        cp.offload_kqv = false;
        cp.op_offload = false;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        require(ctx != nullptr, "llama_init_from_model failed in lifecycle hook test");
        return std::make_pair(std::move(model), std::move(ctx));
    };

    // 4A. Short session (< 16 tokens) via omni_prepare_for_reuse MUST NOT clobber an
    //     existing valid persisted hot-expert file.
    {
        const std::string hc_seed = tmp.file("reuse_short_seed.v1.prewarm");
        const std::string seed_body =
            "# mobiinfer-moe-hot v1 n_layer=4 n_expert=32\n"
            "30 31\n"
            "30 31\n"
            "30 31\n"
            "-\n";
        CHECK(write_text(hc_seed, seed_body));
        auto [model, ctx_llama] = make_llama_ctx(hc_seed);
        int32_t pos = 0;
        decode_single_tokens(ctx_llama.get(), 5, pos); // < 16 tokens

        omni_context ctx_omni{};
        ctx_omni.ctx_llama = ctx_llama.get();
        ctx_omni.owns_model = false;
        omni_prepare_for_reuse(&ctx_omni);

        std::ifstream ifs(hc_seed);
        const std::string after((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(after == seed_body);
    }

    // 4B. Full session (>= 16 tokens) via omni_prepare_for_reuse MUST flush newly learned
    //     hot experts to disk immediately (bypassing the 256-token periodic cadence) while
    //     ctx_llama remains alive for reuse!
    {
        const std::string hc_reuse = tmp.file("reuse_flush.v1.prewarm");
        auto [model, ctx_llama] = make_llama_ctx(hc_reuse);
        int32_t pos = 0;
        decode_single_tokens(ctx_llama.get(), 20, pos);
        // Remove any initial auto-save and advance a few more tokens (< 256 periodic cadence)
        // so the file is guaranteed absent until omni_prepare_for_reuse forces a flush.
        std::error_code rm_ec;
        std::filesystem::remove(hc_reuse, rm_ec);
        decode_single_tokens(ctx_llama.get(), 4, pos);
        CHECK(!std::filesystem::exists(hc_reuse));

        omni_context ctx_omni{};
        ctx_omni.ctx_llama = ctx_llama.get();
        ctx_omni.owns_model = false;
        omni_prepare_for_reuse(&ctx_omni);

        CHECK(std::filesystem::exists(hc_reuse));
        std::vector<std::vector<int32_t>> loaded;
        std::string err;
        CHECK(llama_moe::load_hot_cache_file(hc_reuse, TRUNK + 1, E, loaded, err));
        CHECK(loaded.size() == TRUNK + 1);
        for (int il = 0; il < TRUNK; ++il) {
            CHECK(!loaded[(size_t) il].empty());
        }
    }

    // 4C. Borrowed teardown via omni_free(owns_model=false) MUST flush newly learned hot
    //     experts to disk AND MUST NOT free the borrowed ctx_llama!
    {
        const std::string hc_borrowed = tmp.file("borrowed_free_flush.v1.prewarm");
        auto [model, ctx_llama] = make_llama_ctx(hc_borrowed);
        const uint32_t expected_n_ctx = llama_n_ctx(ctx_llama.get());
        CHECK(expected_n_ctx >= 64);
        int32_t pos = 0;
        decode_single_tokens(ctx_llama.get(), 20, pos);
        std::error_code rm_ec;
        std::filesystem::remove(hc_borrowed, rm_ec);
        decode_single_tokens(ctx_llama.get(), 4, pos);
        CHECK(!std::filesystem::exists(hc_borrowed));

        auto * ctx_omni = new omni_context{};
        ctx_omni->ctx_llama = ctx_llama.get();
        ctx_omni->owns_model = false;
        omni_free(ctx_omni); // deletes ctx_omni only; flushes hot cache; preserves ctx_llama

        CHECK(std::filesystem::exists(hc_borrowed));
        std::vector<std::vector<int32_t>> loaded;
        std::string err;
        CHECK(llama_moe::load_hot_cache_file(hc_borrowed, TRUNK + 1, E, loaded, err));
        CHECK(loaded.size() == TRUNK + 1);
        for (int il = 0; il < TRUNK; ++il) {
            CHECK(!loaded[(size_t) il].empty());
        }
        // Borrowed ctx_llama must remain valid and decodable after omni_free().
        CHECK(llama_n_ctx(ctx_llama.get()) == expected_n_ctx);
        decode_single_tokens(ctx_llama.get(), 1, pos);
    }
}

} // namespace

int main() {
    llama_backend_init();
    test_nonuniform_layer_windows_exhaustive_and_parser_roundtrip();
    test_hot_cache_path_resolution_and_env_guard_rollback();
    test_runtime_corrupted_readonly_and_nonuniform_windows();
    test_omni_lifecycle_hooks_persist_hot_cache();
    llama_backend_free();

    if (g_failures == 0) {
        std::printf("test-omni-duplex-moe-prewarm: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test-omni-duplex-moe-prewarm: %d FAILURE(S)\n", g_failures);
    return 1;
}
