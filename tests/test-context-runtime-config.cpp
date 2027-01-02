// Unit tests for llama_context_runtime_config (consolidated environment parsing)
// and llama_graph_layout_epoch (unified graph-cache invalidation epoch).

#include "llama-context-config.h"
#include "llama-physical-frame.h"
#include "llama-engram.h"
#include "llama-unified-reclaim.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char * expr, const char * detail, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s (%s)\n", line, expr, detail);
    }
}

#define CHECK(cond, detail) check_cond((cond), #cond, (detail), __LINE__)

llama_context_runtime_config parse_map(const std::map<std::string, std::string> & env_map) {
    return llama_context_runtime_config::from_env([&](const char * name) -> const char * {
        if (!name) {
            return nullptr;
        }
        const auto it = env_map.find(name);
        return it == env_map.end() ? nullptr : it->second.c_str();
    });
}

void test_env_parsers() {
    using namespace llama_ctx_env;

    // parse_bool
    CHECK(parse_bool(nullptr, true) == true, "null keeps default true");
    CHECK(parse_bool(nullptr, false) == false, "null keeps default false");
    CHECK(parse_bool("", true) == true, "empty keeps default");
    CHECK(parse_bool("   ", false) == false, "whitespace keeps default");
    for (const char * t : { "1", "true", "TRUE", "True", "yes", "YES", "on", "ON", " 2 ", "-1" }) {
        CHECK(parse_bool(t, false) == true, "truthy token");
    }
    for (const char * f : { "0", "false", "FALSE", "False", "no", "NO", "off", "OFF", " 0 " }) {
        CHECK(parse_bool(f, true) == false, "falsy token");
    }
    CHECK(parse_bool("junk", true) == true, "malformed bool preserves default true");
    CHECK(parse_bool("1abc", false) == false, "trailing garbage bool preserves default false");

    // parse_tribool
    CHECK(parse_tribool(nullptr) == -1, "tribool null -> auto");
    CHECK(parse_tribool("") == -1, "tribool empty -> auto");
    CHECK(parse_tribool("auto") == -1, "tribool unknown -> auto");
    CHECK(parse_tribool("0") == 0, "tribool 0 -> off");
    CHECK(parse_tribool("OFF") == 0, "tribool OFF -> off");
    CHECK(parse_tribool("false") == 0, "tribool false -> off");
    CHECK(parse_tribool("no") == 0, "tribool no -> off");
    CHECK(parse_tribool("1") == 1, "tribool 1 -> on");
    CHECK(parse_tribool("TRUE") == 1, "tribool TRUE -> on");
    CHECK(parse_tribool("on") == 1, "tribool on -> on");
    CHECK(parse_tribool("yes") == 1, "tribool yes -> on");

    // parse_int64_clamped
    CHECK(parse_int64_clamped(nullptr, 8, 1, 16) == 8, "int64 null default");
    CHECK(parse_int64_clamped("", 8, 1, 16) == 8, "int64 empty default");
    CHECK(parse_int64_clamped("  12  ", 8, 1, 16) == 12, "int64 trimmed valid");
    CHECK(parse_int64_clamped("0", 8, 1, 16) == 1, "int64 below lo clamps");
    CHECK(parse_int64_clamped("-50", 8, 1, 16) == 1, "int64 negative clamps");
    CHECK(parse_int64_clamped("999", 8, 1, 16) == 16, "int64 above hi clamps");
    CHECK(parse_int64_clamped("999999999999999999999999", 8, 1, 16) == 16, "int64 +overflow clamps to hi");
    CHECK(parse_int64_clamped("-999999999999999999999999", 8, 1, 16) == 1, "int64 -overflow clamps to lo");
    CHECK(parse_int64_clamped("abc", 8, 1, 16) == 8, "int64 non-numeric keeps default");
    CHECK(parse_int64_clamped("12px", 8, 1, 16) == 8, "int64 trailing garbage keeps default");

    // parse_double_clamped
    CHECK(std::fabs(parse_double_clamped(nullptr, 0.5, 0.0, 1.0) - 0.5) < 1e-9, "double null default");
    CHECK(std::fabs(parse_double_clamped(" 0.75 ", 0.5, 0.0, 1.0) - 0.75) < 1e-9, "double valid");
    CHECK(std::fabs(parse_double_clamped("-2.0", 0.5, 0.0, 1.0) - 0.0) < 1e-9, "double clamp lo");
    CHECK(std::fabs(parse_double_clamped("9.5", 0.5, 0.0, 1.0) - 1.0) < 1e-9, "double clamp hi");
    CHECK(std::fabs(parse_double_clamped("NaN", 0.5, 0.0, 1.0) - 0.5) < 1e-9, "double NaN keeps default");
    CHECK(std::fabs(parse_double_clamped("inf", 0.5, 0.0, 1.0) - 0.5) < 1e-9, "double inf keeps default");
    CHECK(std::fabs(parse_double_clamped("1.2x", 0.5, 0.0, 1.0) - 0.5) < 1e-9, "double trailing garbage keeps default");
}

void test_runtime_config_defaults() {
    const auto cfg = parse_map({});
    CHECK(!cfg.moe_chunk_paging_requested, "default moe_chunk_paging_requested");
    CHECK(cfg.qwen4_rs == 0 && !cfg.qwen4_rs_set, "default qwen4_rs");
    CHECK(cfg.q4_dflash_sync_scope.empty(), "default q4_dflash_sync_scope");
    CHECK(!cfg.q4_dflash_sel_cpu, "default q4_dflash_sel_cpu");
    CHECK(cfg.q4_target_sync_scope == 0, "default q4_target_sync_scope");
    CHECK(cfg.qwen4_ple_hoist == 1, "default qwen4_ple_hoist");
    CHECK(cfg.q4_target_sync_dir.empty(), "default q4_target_sync_dir");
    CHECK(!cfg.graph_reuse_disable, "default graph_reuse_disable");
    CHECK(cfg.graph_cache_cap == 8, "default graph_cache_cap");
    CHECK(cfg.elastic_compute_ubatch == 0, "default elastic_compute_ubatch");
    CHECK(cfg.long_ctx_ubatch_cap == true, "default long_ctx_ubatch_cap");
    CHECK(!cfg.fw_probe && !cfg.fw_probe_sync && !cfg.dump_inp_embd, "default probes off");
    CHECK(cfg.state_io_threads == 0, "default state_io_threads auto");
    CHECK(cfg.state_io_drop_cache == llama_context_runtime_config::k_default_state_io_drop_cache,
          "default state_io_drop_cache");
    CHECK(cfg.kv_offload_dir.empty() && cfg.tmpdir.empty(), "default offload dirs");
    CHECK(cfg.kv_streaming == -1, "default kv_streaming auto");
    CHECK(!cfg.kv_offload_all_arch, "default kv_offload_all_arch");
    CHECK(cfg.kv_offload_idle_compact == true, "default kv_offload_idle_compact");
    CHECK(!cfg.unified_window_mib && !cfg.unified_headroom_mib && !cfg.physical_verify, "shared window defaults off");
    CHECK(cfg.kv_first_pressure == true, "default kv_first_pressure");
    CHECK(cfg.kv_offload_force_mode == llama_kv_offload_force_mode::none, "default force_mode none");
    CHECK(cfg.kv_offload_min_bytes == 32ULL * 1024ULL * 1024ULL, "default min_bytes 32 MiB");
    CHECK(cfg.kv_offload_min_tokens == 2048u, "default min_tokens 2048");
    CHECK(cfg.kv_offload_qsa_min_tokens == 16384u, "default qsa_min_tokens 16384");
    CHECK(cfg.format_overrides().empty(), "default config produces empty override summary");
}

void test_runtime_config_overrides_and_clamping() {
    for (auto value : { "", "0", "-1", "failure", "31MiB" }) {
        CHECK(parse_map({{"LLAMA_UNIFIED_WINDOW_MIB", value}}).unified_window_mib == 0,
              "an invalid or non-positive budget leaves the window disabled");
    }
    CHECK(parse_map({{"LLAMA_UNIFIED_HEADROOM_MIB", "1024"}, {"LLAMA_UNIFIED_VERIFY", "1"}}).unified_window_mib == 0,
          "headroom and verification alone cannot activate the window");
    CHECK(parse_map({{"LLAMA_UNIFIED_WINDOW_MIB", "1"}}).unified_window_mib == 1, "minimum window");
    CHECK(parse_map({{"LLAMA_UNIFIED_WINDOW_MIB", "65536"}}).unified_window_mib == 65536, "maximum window");
    CHECK(parse_map({{"LLAMA_UNIFIED_WINDOW_MIB", "65537"}}).unified_window_mib == 65536, "window limit");

    // Valid overrides
    {
        const auto cfg = parse_map({
            {"LLAMA_MOE_CHUNK_PAGING",         "1"},
            {"LLAMA_QWEN4_RS",                 "5"},
            {"LLAMA_Q4_DFLASH_SYNC_SCOPE",     "7"},
            {"LLAMA_Q4_DFLASH_SEL_CPU",        "1"},
            {"LLAMA_Q4_TARGET_SYNC_SCOPE",     "3"},
            {"LLAMA_QWEN4_PLE_HOIST",          "2"},
            {"LLAMA_Q4_TARGET_SYNC_DIR",       "/tmp/sync"},
            {"LLAMA_GRAPH_CACHE_SIZE",         "12"},
            {"LLAMA_ELASTIC_COMPUTE_UBATCH",   "256"},
            {"LLAMA_LONG_CTX_UBATCH_CAP",      "0"},
            {"LLAMA_FW_PROBE",                 "1"},
            {"LLAMA_FW_PROBE_SYNC",            "true"},
            {"MB_DUMP_INP_EMBD",               "1"},
            {"LLAMA_STATE_IO_THREADS",         "6"},
            {"LLAMA_STATE_IO_DROP_CACHE",      "1"},
            {"LLAMA_KV_OFFLOAD_DIR",           "/tmp/kv"},
            {"TMPDIR",                         "/var/tmp"},
            {"LLAMA_KV_STREAMING",             "on"},
            {"LLAMA_KV_OFFLOAD_ALL_ARCH",      "yes"},
            {"LLAMA_KV_OFFLOAD_IDLE_COMPACT",  "0"},
            {"LLAMA_UNIFIED_WINDOW_MIB", "8192"},
            {"LLAMA_UNIFIED_HEADROOM_MIB", "4096"},
            {"LLAMA_UNIFIED_VERIFY", "1"},
            {"LLAMA_KV_FIRST_PRESSURE",        "false"},
            {"LLAMA_KV_OFFLOAD_FORCE_MODE",    "idle"},
            {"LLAMA_KV_OFFLOAD_MIN_BYTES",     "4096"},
            {"LLAMA_KV_OFFLOAD_MIN_MB",        "99"}, // MIN_BYTES takes precedence
            {"LLAMA_KV_OFFLOAD_MIN_TOKENS",    "128"},
            {"LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS","512"},
        });

        CHECK(cfg.moe_chunk_paging_requested && cfg.moe_chunk_paging_raw == "1", "override moe_chunk_paging");
        CHECK(cfg.qwen4_rs == 5u && cfg.qwen4_rs_set, "override qwen4_rs");
        CHECK(cfg.q4_dflash_sync_scope == "7", "override dflash_sync_scope");
        CHECK(cfg.q4_dflash_sel_cpu, "override dflash_sel_cpu");
        CHECK(cfg.q4_target_sync_scope == 3, "override target_sync_scope");
        CHECK(cfg.qwen4_ple_hoist == 2, "override ple_hoist");
        CHECK(cfg.q4_target_sync_dir == "/tmp/sync", "override target_sync_dir");
        CHECK(!cfg.graph_reuse_disable && cfg.graph_cache_cap == 12, "override graph_cache_cap");
        CHECK(cfg.elastic_compute_ubatch == 256, "override elastic_compute_ubatch");
        CHECK(!cfg.long_ctx_ubatch_cap, "override long_ctx_ubatch_cap=0");
        CHECK(cfg.fw_probe && cfg.fw_probe_sync && cfg.dump_inp_embd, "override probes");
        CHECK(cfg.state_io_threads == 6, "override state_io_threads");
        CHECK(cfg.state_io_drop_cache == true, "override state_io_drop_cache");
        CHECK(cfg.kv_offload_dir == "/tmp/kv" && cfg.tmpdir == "/var/tmp", "override dirs");
        CHECK(cfg.kv_streaming == 1, "override kv_streaming=on");
        CHECK(cfg.kv_offload_all_arch, "override kv_offload_all_arch");
        CHECK(!cfg.kv_offload_idle_compact, "override kv_offload_idle_compact=0");
        CHECK(cfg.unified_window_mib == 8192 && cfg.unified_headroom_mib == 4096 && cfg.physical_verify, "window overrides");
        CHECK(!cfg.kv_first_pressure, "override kv_first_pressure=false");
        CHECK(cfg.kv_offload_force_mode == llama_kv_offload_force_mode::idle, "override force_mode=idle");
        CHECK(cfg.kv_offload_min_bytes == 4096u, "MIN_BYTES beats MIN_MB");
        CHECK(cfg.kv_offload_min_tokens == 128u, "override min_tokens");
        CHECK(cfg.kv_offload_qsa_min_tokens == 512u, "override qsa_min_tokens");

        const std::string summary = cfg.format_overrides();
        CHECK(summary.find("unified_window_mib=8192") != std::string::npos &&
              summary.find("unified_headroom_mib=4096") != std::string::npos &&
              summary.find("physical_verify=1") != std::string::npos, "summary includes unified policy");
        CHECK(summary.find("qwen4_rs=5") != std::string::npos, "summary includes qwen4_rs");
        CHECK(summary.find("graph_cache_cap=12") != std::string::npos, "summary includes graph_cache_cap");
        CHECK(summary.find("elastic_ubatch=256") != std::string::npos, "summary includes elastic_ubatch");
        CHECK(summary.find("kv_offload_force_mode=idle") != std::string::npos, "summary includes force_mode");
    }

    // Precedence & clamping & malformed inputs
    {
        const auto cfg = parse_map({
            {"LLAMA_GRAPH_REUSE_DISABLE",      "1"},
            {"LLAMA_GRAPH_CACHE_SIZE",         "16"}, // forced back to 1 when reuse disabled
            {"LLAMA_QWEN4_RS",                 "-3"}, // clamped to 0
            {"LLAMA_STATE_IO_THREADS",         "999"}, // clamped to 16
            {"LLAMA_KV_OFFLOAD_MIN_MB",        "64"},
            {"LLAMA_KV_OFFLOAD_FORCE_MODE",    "streaming"},
            {"LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS","0"}, // <=0 rejected -> keeps default 16384
            {"LLAMA_ELASTIC_COMPUTE_UBATCH",   "not-a-number"},
            {"LLAMA_KV_FIRST_PRESSURE",        "garbage"}, // preserves default true
            {"LLAMA_KV_STREAMING",             "bogus"},   // preserves auto (-1)
        });
        CHECK(cfg.graph_reuse_disable && cfg.graph_cache_cap == 1, "reuse_disable forces graph_cache_cap=1");
        CHECK(cfg.qwen4_rs == 0u, "negative qwen4_rs clamps to 0");
        CHECK(cfg.state_io_threads == 16, "state_io_threads clamps to 16");
        CHECK(cfg.kv_offload_min_bytes == 64ULL * 1024ULL * 1024ULL, "MIN_MB converts to bytes");
        CHECK(cfg.kv_offload_force_mode == llama_kv_offload_force_mode::streaming, "force_mode=streaming");
        CHECK(cfg.kv_offload_qsa_min_tokens == 16384u, "qsa_min_tokens=0 keeps default");
        CHECK(cfg.elastic_compute_ubatch == 0, "malformed elastic_ubatch keeps 0");
        CHECK(cfg.kv_first_pressure == true, "malformed kv_first_pressure keeps true");
        CHECK(cfg.kv_streaming == -1, "malformed kv_streaming keeps auto");
    }

    // Out-of-range graph cache size clamping
    {
        const auto low  = parse_map({ {"LLAMA_GRAPH_CACHE_SIZE", "-5"} });
        const auto high = parse_map({ {"LLAMA_GRAPH_CACHE_SIZE", "999"} });
        const auto junk = parse_map({ {"LLAMA_GRAPH_CACHE_SIZE", "xyz"} });
        CHECK(low.graph_cache_cap == 1, "graph_cache_cap clamps low to 1");
        CHECK(high.graph_cache_cap == 16, "graph_cache_cap clamps high to 16");
        CHECK(junk.graph_cache_cap == 8, "malformed graph_cache_cap keeps default 8");
    }
}

void test_layout_epoch_transitions() {
    const llama_graph_layout_epoch base {
        /* .alloc_gen              = */ 7,
        /* .mem_storage_gen        = */ 11,
        /* .moe_window_gen         = */ 19,
        /* .kv_flash_active        = */ false,
        /* .elastic_compute_active = */ false,
    };

    llama_graph_layout_epoch same = base;
    CHECK(base == same, "identical layout epochs compare equal");
    CHECK(!(base != same), "identical layout epochs !(a != b)");

    // Dimension 1: alloc_gen
    {
        auto d = base;
        d.alloc_gen = 8;
        CHECK(d != base && !(d == base), "alloc_gen bump invalidates layout epoch");
    }
    // Dimension 2: mem_storage_gen
    {
        auto d = base;
        d.mem_storage_gen = 12;
        CHECK(d != base && !(d == base), "mem_storage_gen bump invalidates layout epoch");
    }
    // Dimension 3: moe_window_gen
    {
        auto d = base;
        d.moe_window_gen = 20;
        CHECK(d != base && !(d == base), "moe_window_gen bump invalidates layout epoch");
    }
    // Dimension 4: kv_flash_active
    {
        auto d = base;
        d.kv_flash_active = true;
        CHECK(d != base && !(d == base), "kv_flash_active toggle invalidates layout epoch");
    }
    // Dimension 5: elastic_compute_active
    {
        auto d = base;
        d.elastic_compute_active = true;
        CHECK(d != base && !(d == base), "elastic_compute_active toggle invalidates layout epoch");
    }
    // Round-trip back to base matches again
    {
        auto d = base;
        d.elastic_compute_active = true;
        d.kv_flash_active        = true;
        CHECK(d != base, "combined toggle differs");
        d.elastic_compute_active = false;
        d.kv_flash_active        = false;
        CHECK(d == base, "restored toggles equal base");
    }
}

void test_live_pressure_test_hooks() {
    std::map<std::string, std::string> live_env;
    auto lookup = [&](const char * name) -> const char * {
        if (!name) {
            return nullptr;
        }
        const auto it = live_env.find(name);
        return it == live_env.end() ? nullptr : it->second.c_str();
    };

    // Unset leaves outputs untouched and returns false
    int64_t now_ms = 1234;
    int64_t avail_kb = 5678;
    CHECK(!llama_context_runtime_config::try_read_test_now_ms(now_ms, lookup) && now_ms == 1234,
          "unset LLAMA_MOE_TEST_NOW_MS keeps out unchanged");
    CHECK(!llama_context_runtime_config::try_read_test_memavail_kb(avail_kb, lookup) && avail_kb == 5678,
          "unset LLAMA_MOE_TEST_MEMAVAIL_KB keeps out unchanged");

    // Null lookup safely returns false
    CHECK(!llama_context_runtime_config::try_read_test_now_ms(now_ms, nullptr) && now_ms == 1234,
          "null lookup for test_now_ms");
    CHECK(!llama_context_runtime_config::try_read_test_memavail_kb(avail_kb, nullptr) && avail_kb == 5678,
          "null lookup for test_memavail_kb");

    // Live updates are observed on each call
    live_env["LLAMA_MOE_TEST_NOW_MS"]      = " 1000 ";
    live_env["LLAMA_MOE_TEST_MEMAVAIL_KB"] = "500000";
    CHECK(llama_context_runtime_config::try_read_test_now_ms(now_ms, lookup) && now_ms == 1000,
          "initial LLAMA_MOE_TEST_NOW_MS parsed");
    CHECK(llama_context_runtime_config::try_read_test_memavail_kb(avail_kb, lookup) && avail_kb == 500000,
          "initial LLAMA_MOE_TEST_MEMAVAIL_KB parsed");

    live_env["LLAMA_MOE_TEST_NOW_MS"]      = "6900";
    live_env["LLAMA_MOE_TEST_MEMAVAIL_KB"] = "4096000";
    CHECK(llama_context_runtime_config::try_read_test_now_ms(now_ms, lookup) && now_ms == 6900,
          "mutated LLAMA_MOE_TEST_NOW_MS observed live");
    CHECK(llama_context_runtime_config::try_read_test_memavail_kb(avail_kb, lookup) && avail_kb == 4096000,
          "mutated LLAMA_MOE_TEST_MEMAVAIL_KB observed live");

    // Malformed / overflow values rejected without mutating out
    live_env["LLAMA_MOE_TEST_NOW_MS"]      = "1000ms";
    live_env["LLAMA_MOE_TEST_MEMAVAIL_KB"] = "999999999999999999999999";
    CHECK(!llama_context_runtime_config::try_read_test_now_ms(now_ms, lookup) && now_ms == 6900,
          "malformed LLAMA_MOE_TEST_NOW_MS rejected");
    CHECK(!llama_context_runtime_config::try_read_test_memavail_kb(avail_kb, lookup) && avail_kb == 4096000,
          "overflow LLAMA_MOE_TEST_MEMAVAIL_KB rejected");
}

// Deterministic lifetime stress with an independent byte ownership oracle.
void test_frame_churn() {
    constexpr size_t unit = 64;
    constexpr size_t units = 64;
    auto f = std::make_shared<llama_physical::frame>();
    f->capacity = units * unit;
    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), f->capacity));
    f->buf = buf.get();
    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(f->buf));
    std::vector<llama_physical::storage> slots(16);
    std::vector<uint8_t> expected(f->capacity, 0);
    memset(base, 0, f->capacity);
    std::mt19937 rng(731);
    bool ok = true;
    for (int i = 0; i < 50000 && ok; ++i) {
        const size_t id = rng() % slots.size();
        auto & current = slots[id];
        if (current.part) {
            current.clear();
            memset(expected.data() + current.part->offset, 0, current.part->bytes);
            current.reset();
        } else {
            const size_t bytes = (1 + rng() % 12) * unit;
            current.part = llama_physical::frame::reserve(f, bytes);
            if (current.part) {
                const size_t offset = current.part->offset;
                if (offset > f->capacity - bytes || offset % unit) {
                    ok = false;
                    break;
                }
                for (size_t k = offset; k < offset + bytes; ++k) {
                    ok &= expected[k] == 0;
                    expected[k] = uint8_t(id + 1);
                }
                memset(base + offset, int(id + 1), bytes);
            }
        }
        size_t live = 0;
        for (const auto & slot : slots) if (slot.part) live += slot.part->bytes;
        ok &= f->live() == live && f->end() <= f->capacity;
        ok &= memcmp(expected.data(), base, f->capacity) == 0;
    }
    CHECK(ok, "randomized leases preserve ownership and neighboring bytes");
    slots.clear();
    CHECK(!f->live() && !f->end(), "all aliases retired after churn");
    ggml_backend_buffer_t staging = f->buf;
    {
        llama_physical::staged_return rollback(f.get(), staging);
    }
    CHECK(!staging && f->buf == buf.get(), "refused publication keeps the original owner");
    staging = f->buf;
    {
        llama_physical::staged_return commit(f.get(), staging);
        commit.publish();
    }
    CHECK(staging == buf.get() && !f->buf, "only publication transfers ownership");
    f->buf = staging;
    // A CPU buffer has no Hexagon unmap procedure. The test owns it.
    CHECK(!f->release() && !f->buf && !f->release(), "failed unmap gets no credit and is not retried");
}

void test_engram_pages() {
    llama_engram_resource e;
    e.page = 4096;
    e.prefix = 4090;
    e.stride = e.width = 16;
    e.rows = 16384;
    e.touched.resize(2);
    e.record({0, 0, 1, -1, 16384});
    CHECK(e.charge == 8192, "cross-page row counts each page once");
    e.finish_admission(true);
    const auto committed = e.touched;
    e.indices = {0, 1, 16128, 16128};
    e.record(e.indices);
    CHECK(e.charge == 4 * e.page, "row crossing the bitmap word boundary");
    e.record(e.indices);
    CHECK(e.charge == 4 * e.page, "reprice the same ubatch without double charging it");
    e.finish_admission(false);
    CHECK(e.charge == 2 * e.page && e.touched == committed && e.indices.empty(),
          "a denied ubatch must keep only previously admitted Engram pages");
    e.record({16128});
    e.finish_admission(true);
    e.finish_admission(false);
    CHECK(e.charge == 4 * e.page, "a later failure must not undo a committed retry");
    e.in_prefill = true;
    e.begin_turn();
    CHECK(!e.in_prefill && !e.charge && !e.steps, "prompt-only requests start fresh without decode");
    e.record({1});
    CHECK(e.charge == e.page, "new turn forgets old demand");
}

void test_multi_graph_cache_threshold() {
    CHECK(llama_context_runtime_config::k_graph_cache_multi_max_tokens == 128u,
          "multi-slot graph cache threshold is 128 tokens");
    for (uint32_t tok : { 1u, 2u, 5u, 16u, 27u, 66u, 78u, 128u }) {
        CHECK(llama_context_runtime_config::can_use_multi_graph_cache(false, 16, tok),
              "duplex/decode graph n_tokens <= 128 uses multi-slot cache");
    }
    CHECK(!llama_context_runtime_config::can_use_multi_graph_cache(false, 16, 129u),
          "wide prefill n_tokens > 128 stays on slot 0");
    CHECK(!llama_context_runtime_config::can_use_multi_graph_cache(false, 1, 66u),
          "cache_cap == 1 disables multi-slot cache");
    CHECK(!llama_context_runtime_config::can_use_multi_graph_cache(true, 16, 66u),
          "graph_reuse_disable disables multi-slot cache");
}

} // namespace

int main() {
    {
        bool quarantined = false;
        std::atomic<size_t> retained{0};
        std::atomic<bool> blocked{false};
        llama_unified::quarantine_bank(quarantined, 64, retained, blocked);
        llama_unified::quarantine_bank(quarantined, 64, retained, blocked);
        CHECK(blocked && quarantined && retained == 64, "quarantine one mapping only once");
        CHECK(llama_unified::bank_charge(128, 128, 256) == 256, "two native banks");
        CHECK(llama_unified::bank_charge(128, 64, 192) == 256, "partial primary plus secondary");
        CHECK(llama_unified::bank_charge(128, 0, 0) == 128, "single bank fallback");
        CHECK(llama_unified::bank_charge(128, 64, SIZE_MAX - 1) == SIZE_MAX, "primary charge cannot wrap");
        quarantined = false;
        llama_unified::quarantine_bank(quarantined, SIZE_MAX, retained, blocked);
        CHECK(retained == SIZE_MAX, "quarantine total cannot wrap");

        // One CPU test frame backs both attention and indexer. On a
        // partial shrink only the indexer releases its slice, so both its
        // new standalone page and the whole old mapping remain charged.
        using llama_unified::trim_credit;
        constexpr size_t frame = 589824, attn = 139264, idx = 34816;
        constexpr size_t blk_before = 33024, blk_after = 16640;
        CHECK(trim_credit(frame, blk_before, attn + idx, blk_after) == 432128,
              "shared frame counted once after both standalone replacements");
        CHECK(trim_credit(frame, blk_before, frame + idx, blk_after) == 0,
              "failed attention shrink costs more than the freed blocks");
        CHECK(trim_credit(frame + idx, blk_after, attn + idx, blk_after) == 450560,
              "retry uses the actual partially shrunk footprint");
        CHECK(trim_credit(frame, blk_before, frame + attn + idx, blk_after) == 0,
              "a quarantined parent cancels the block-only saving");
        CHECK(trim_credit(attn + idx, blk_after, attn + idx, blk_after) == 0,
              "repeated trim cannot report another release");

        // A 40-layer Qwen4 run can start with 8 chunks per bank, then
        // require 9 after reclaiming Decode chunks. Count late allocations.
        constexpr size_t unit = 40697856;
        using llama_unified::pager_shortfall;
        // At the 120-chunk floor the primary grows from 8 to 9 chunks.
        // Subtract the common cap from both sides to fit 32-bit size_t.
        const size_t debt = 2419986432u;
        const size_t freed = (160 - 120) * unit;
        const size_t over = debt - freed - 8 * unit;
        CHECK(pager_shortfall(over, 0, 9, unit, 0, freed) == 832770048u,
              "partial release must report the ninth primary chunk on the first denial");
        CHECK(pager_shortfall(over, 0, 8, unit, 0, freed) == debt - freed,
              "unchanged primary keeps the original logical remainder");
        CHECK(pager_shortfall(100, 130, 9, 5, 80, 20) == 60,
              "physical debt dominates without charging for logical bank growth");
        CHECK(pager_shortfall(100, 130, 9, 5, 30, 20) == 15,
              "repriced logical debt dominates the remaining physical debt");
        CHECK(pager_shortfall(100, 130, 9, 5, 30, 0) == 30, "zero release preserves physical debt");
        CHECK(!pager_shortfall(100, 145, 9, 5, 10, 20), "covered debts do not underflow");
        CHECK(pager_shortfall(SIZE_MAX, 0, 1, 1, 0, 1) == SIZE_MAX, "committed sum cannot wrap");
        CHECK(pager_shortfall(0, 0, 2, SIZE_MAX, 0, 1) == SIZE_MAX, "bank size cannot wrap");

        const size_t other = 137 * unit + 40108032 + 3538944;
        const auto tight = llama_unified::plan_banks(size_t(6000) << 20, other, 9 * unit);
        CHECK(tight.allows(8 * unit, unit, false), "ninth primary chunk fits after shrink");
        CHECK(!tight.overlap(), "two full banks exceed the post-shrink cap");
        CHECK(!tight.allows(9 * unit, unit, true), "do not start a partial secondary bank");
        CHECK(!tight.allows(16 * unit, unit, false), "sync allocation respects the same cap");
        const auto exact = llama_unified::plan_banks(19 * unit, unit, 9 * unit);
        CHECK(exact.overlap() && exact.allows(17 * unit, unit, true), "exact two-bank boundary");
        CHECK(!exact.allows(18 * unit, 1, true), "late async chunk would exceed the cap");
        CHECK(exact.qsa_room(9 * unit, true) == 0, "reserve the second bank before allowing a cache fill");
        CHECK(exact.qsa_room(9 * unit, false) == 9 * unit, "unused space can hold QSA in single-bank mode");
        CHECK(exact.qsa_room(11 * unit, false) == 7 * unit, "existing bank mappings take priority");
        CHECK(exact.qsa_room(19 * unit, true) == 0, "an overcommitted bank cannot underflow the allowance");
        CHECK(tight.qsa_room(8 * unit, true) == tight.capacity - 9 * unit,
              "reserve the missing primary chunk, even when overlap is disabled");
        CHECK(llama_unified::plan_banks(300, 100, 0).qsa_room(0, false) == 200,
              "decode can spend the remaining budget on hot blocks");
        CHECK(!exact.drop_optional(18 * unit, 4096, 4096), "retain both banks at exact floor");
        CHECK(exact.drop_optional(18 * unit, 4095, 4096), "release overlap under physical pressure");
        CHECK(!exact.drop_optional(9 * unit, 4095, 4096), "primary-only needs expert reclaim");
        const auto base = llama_unified::plan_banks(size_t(5400) << 20,
                                                  120 * unit + 43646976 + (4u << 20), 9 * unit);
        CHECK(base.drop_optional(18 * unit, SIZE_MAX, 0) && base.allows(0, 9 * unit, false),
              "base pager can still proceed by shedding only the optional bank");
        CHECK(!llama_unified::plan_banks(5, 6, 1).allows(0, 1, false), "no space left");
        CHECK(!llama_unified::plan_banks(SIZE_MAX, 0, SIZE_MAX).overlap(), "no size wraparound");
        CHECK(!exact.allows(SIZE_MAX, 1, false), "already over budget");
    }
    test_frame_churn();
    test_engram_pages();
    {
        using llama_physical::frame;
        auto f = std::make_shared<frame>();
        llama_physical::frame * pending = nullptr;
        {
            llama_physical::transfer_scope scope(pending, *f);
            CHECK(pending == f.get(), "handoff scoped to pager operation");
        }
        CHECK(!pending, "failed handoff cannot retain dangling owner");
        f->capacity = 1024;
        f->row_bytes = 64;
        f->tags.assign(16, 42);
        CHECK(!frame::reserve(f, 0) && !frame::reserve(f, 1025), "invalid allocation");
        auto first = frame::reserve(f, 256);
        auto second = frame::reserve(f, 512);
        CHECK(first && second && second->offset == 256 && f->live() == 768, "packed slices");
        CHECK(f->tags.size() == 4 && f->tags.back() == 42, "only overlapped rows retired");
        first.reset();
        CHECK(!frame::reserve(f, 512), "fragmented free space");
        first = frame::reserve(f, 128);
        CHECK(first && first->offset == 0 && f->end() == 768, "reuse hole");
        second.reset();
        CHECK(f->end() == 128 && f->tags.size() == 4, "no stale rows after shrink");
        first.reset();
        CHECK(!f->live() && !f->end(), "returnable frame");

        ggml_backend_buffer_ptr parent(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), f->capacity));
        f->buf = parent.get();
        ggml_backend_buffer_clear(f->buf, 0x53);
        auto prefix = frame::reserve(f, 256);
        llama_physical::storage mid;
        mid.part = frame::reserve(f, 512);
        CHECK(!mid.owned_bytes() && !f->release() && f->buf == parent.get(), "live shared mapping is not reclaimable");
        mid.clear();
        const auto * ptr = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(f->buf));
        bool valid = true;
        for (size_t i = 0; i < f->capacity; ++i) {
            valid &= ptr[i] == (i >= 256 && i < 768 ? 0 : 0x53);
        }
        CHECK(valid, "KV clear preserves adjacent KV and Engram");
        f->buf = nullptr; // test owns CPU buffer, no DSP mapping
        mid.reset();
        prefix.reset();
        CHECK(!f->release() && !f->live(), "no credit on empty frame");
        mid.owned = std::move(parent);
        CHECK(mid.owned_bytes() == f->capacity, "standalone storage counts exactly once");
    }
    using llama_unified::window_ceiling;
    CHECK(window_ceiling(0, 160) == 160, "uncapped Ready pager permits the full window");
    CHECK(window_ceiling(128, 160) == 128, "keep a lower resident cap");
    CHECK(window_ceiling(160, 160) == 160, "explicit full ceiling");
    CHECK(window_ceiling(192, 160) == 160, "never exceed the full geometry");
    CHECK(window_ceiling(0, 0) <= 0, "missing geometry is invalid");
    CHECK(window_ceiling(-1, 160) <= 0, "invalid budget is not the full-window sentinel");

    using llama_unified::pager_deficit;
    using llama_unified::pager_repay;
    CHECK(pager_deficit(420, 400, 25, 55) == 30, "overlapping system and pool debt");
    CHECK(pager_deficit(420, 400, 60, 55) == 20, "logical budget alone");
    CHECK(!pager_deficit(400, 400, 55, 55), "boundary is affordable");
    CHECK(!pager_repay(381, 400, 100, 50, 10), "preserve one spare chunk");
    CHECK(!pager_repay(380, 400, 69, 50, 10), "respect system headroom");
    CHECK(pager_repay(380, 400, 70, 50, 10), "repay one on high watermark");
    CHECK(!pager_repay(401, 400, 70, 50, 10), "no wrap at low watermark");
    test_env_parsers();
    test_runtime_config_defaults();
    test_runtime_config_overrides_and_clamping();
    test_layout_epoch_transitions();
    test_live_pressure_test_hooks();
    test_multi_graph_cache_threshold();

    std::printf("test-context-runtime-config: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
