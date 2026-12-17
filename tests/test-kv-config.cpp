// Hermetic unit tests for llama_kv_runtime_config (consolidated KV cache,
// Flash KV streamer, and recurrent/GDN environment parsing — zero process env mutation).

#include "llama-kv-config.h"

#include <cstdint>
#include <cstdio>
#include <map>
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

llama_kv_runtime_config parse_map(const std::map<std::string, std::string> & env_map) {
    return llama_kv_runtime_config::from_env([&](const char * name) -> const char * {
        if (!name) {
            return nullptr;
        }
        const auto it = env_map.find(name);
        return it == env_map.end() ? nullptr : it->second.c_str();
    });
}

void test_defaults() {
    const auto cfg = parse_map({});
    CHECK(cfg.kv_paged == -1, "default kv_paged unset");
    CHECK(cfg.resolve_kv_paged(false) == false, "resolve_kv_paged false default");
    CHECK(cfg.resolve_kv_paged(true) == true, "resolve_kv_paged true default");
    CHECK(cfg.kv_paged_block_size == 256u, "default kv_paged_block_size");
    CHECK(cfg.kv_paged_init_pages == 1u, "default kv_paged_init_pages");
    CHECK(!cfg.attn_rot_disable, "default attn_rot_disable");
    CHECK(cfg.kv_cache_debug == 0, "default kv_cache_debug");
    CHECK(!cfg.q4_pin_kv_width, "default q4_pin_kv_width");
    CHECK(!cfg.q4_rs_rows_probe, "default q4_rs_rows_probe");
    CHECK(cfg.kv_offload_block_tokens == 0u, "default kv_offload_block_tokens auto");

    CHECK(!cfg.qsa_cache_mb_set && cfg.qsa_cache_bytes == 0u, "default qsa_cache auto");
    CHECK(cfg.io_threads == 0u && cfg.resolve_io_threads(0u) == 6u, "default io_threads=6");
    CHECK(cfg.io_chunk_kb == 0u && cfg.resolve_chunk_kb(0u) == 1024u, "default io_chunk_kb=1024");
    CHECK(cfg.interleave_kv == -1 && llama_kv_runtime_config::resolve_tribool_option(-1, cfg.interleave_kv, true) == true,
          "default interleave_kv=true");
    CHECK(cfg.o_direct == -1 && llama_kv_runtime_config::resolve_tribool_option(-1, cfg.o_direct, true) == true,
          "default o_direct=true");

    CHECK(!cfg.a4_gdn_dbg, "default a4_gdn_dbg");
    CHECK(!cfg.gdn_deferred_commit, "default gdn_deferred_commit");
    CHECK(cfg.q4_gdn_fp16_snap == true, "default q4_gdn_fp16_snap");
    CHECK(cfg.q4_gdn_direct_slot == true, "default q4_gdn_direct_slot");
    CHECK(cfg.q4_fused_rs_verify == 0, "default q4_fused_rs_verify");
    CHECK(!cfg.q4_rs_host_buffer, "default q4_rs_host_buffer");
    CHECK(cfg.htp_opfusion_gdn_cpy == true, "default htp_opfusion_gdn_cpy");
    CHECK(cfg.htp_gdn_select == true, "default htp_gdn_select");
    CHECK(cfg.htp_opfilter.empty() && !cfg.htp_opfilter_excludes_gdn(), "default htp_opfilter");

    CHECK(cfg.format_overrides().empty(), "default config produces empty [kv-cfg] summary");
}

void test_valid_overrides_and_summary() {
    const auto cfg = parse_map({
        {"LLAMA_KV_PAGED",                 "1"},
        {"LLAMA_KV_PAGED_BLOCK_SIZE",      "512"},
        {"LLAMA_KV_PAGED_INIT_PAGES",      "3"},
        {"LLAMA_ATTN_ROT_DISABLE",         "1"},
        {"LLAMA_KV_CACHE_DEBUG",           "2"},
        {"LLAMA_Q4_PIN_KV_WIDTH",          "1"},
        {"LLAMA_Q4_RS_ROWS",               "1"},
        {"LLAMA_KV_OFFLOAD_BLOCK_TOKENS",  "16"},
        {"LLAMA_QWEN4_KV_QSA_CACHE_MB",    "32"},
        {"LLAMA_KV_OFFLOAD_IO_THREADS",    "4"},
        {"LLAMA_KV_OFFLOAD_CHUNK_KB",      "256"},
        {"LLAMA_KV_OFFLOAD_INTERLEAVE_KV", "0"},
        {"LLAMA_KV_OFFLOAD_O_DIRECT",      "false"},
        {"LLAMA_A4_GDN_DBG",               "1"},
        {"LLAMA_GDN_DEFERRED_COMMIT",      "true"},
        {"LLAMA_Q4_GDN_FP16_SNAP",         "0"},
        {"LLAMA_Q4_GDN_DIRECT_SLOT",       "0"},
        {"LLAMA_Q4_FUSED_RS_VERIFY",       "2"},
        {"LLAMA_Q4_RS_HOST_BUFFER",        "1"},
        {"GGML_HEXAGON_OPFUSION",          "0"},
        {"GGML_HEXAGON_GDN_SELECT",        "0"},
        {"GGML_HEXAGON_OPFILTER",          "GATED_DELTA_NET"},
    });

    CHECK(cfg.kv_paged == 1 && cfg.resolve_kv_paged(false) == true, "override kv_paged=1");
    CHECK(cfg.kv_paged_block_size == 512u, "override kv_paged_block_size");
    CHECK(cfg.kv_paged_init_pages == 3u, "override kv_paged_init_pages");
    CHECK(cfg.attn_rot_disable, "override attn_rot_disable");
    CHECK(cfg.kv_cache_debug == 2, "override kv_cache_debug");
    CHECK(cfg.q4_pin_kv_width, "override q4_pin_kv_width");
    CHECK(cfg.q4_rs_rows_probe, "override q4_rs_rows_probe");
    CHECK(cfg.kv_offload_block_tokens == 16u, "override kv_offload_block_tokens");

    CHECK(cfg.qsa_cache_mb_set && cfg.qsa_cache_bytes == 32ull * 1024ull * 1024ull, "override qsa_cache_mb=32");
    CHECK(cfg.io_threads == 4u && cfg.resolve_io_threads(0u) == 4u, "override io_threads=4");
    CHECK(cfg.resolve_io_threads(8u) == 8u, "caller io_threads beats env");
    CHECK(cfg.io_chunk_kb == 256u && cfg.resolve_chunk_kb(0u) == 256u, "override io_chunk_kb=256");
    CHECK(cfg.interleave_kv == 0 && llama_kv_runtime_config::resolve_tribool_option(-1, cfg.interleave_kv, true) == false,
          "override interleave_kv=0");
    CHECK(llama_kv_runtime_config::resolve_tribool_option(1, cfg.interleave_kv, true) == true,
          "caller interleave_kv beats env");
    CHECK(cfg.o_direct == 0 && llama_kv_runtime_config::resolve_tribool_option(-1, cfg.o_direct, true) == false,
          "override o_direct=false");

    CHECK(cfg.a4_gdn_dbg, "override a4_gdn_dbg");
    CHECK(cfg.gdn_deferred_commit, "override gdn_deferred_commit");
    CHECK(!cfg.q4_gdn_fp16_snap, "override q4_gdn_fp16_snap=0");
    CHECK(!cfg.q4_gdn_direct_slot, "override q4_gdn_direct_slot=0");
    CHECK(cfg.q4_fused_rs_verify == 2, "override q4_fused_rs_verify=2");
    CHECK(cfg.q4_rs_host_buffer, "override q4_rs_host_buffer=1");
    CHECK(!cfg.htp_opfusion_gdn_cpy, "override htp_opfusion=0");
    CHECK(!cfg.htp_gdn_select, "override htp_gdn_select=0");
    CHECK(cfg.htp_opfilter_excludes_gdn(), "opfilter matches GATED_DELTA_NET");

    const std::string summary = cfg.format_overrides();
    CHECK(summary.find("kv_paged=1") != std::string::npos, "summary includes kv_paged");
    CHECK(summary.find("qsa_cache_mb=32") != std::string::npos, "summary includes qsa_cache_mb");
    CHECK(summary.find("io_threads=4") != std::string::npos, "summary includes io_threads");
    CHECK(summary.find("o_direct=0") != std::string::npos, "summary includes o_direct");
    CHECK(summary.find("gdn_deferred_commit=1") != std::string::npos, "summary includes gdn_deferred_commit");
    CHECK(summary.find("q4_fused_rs_verify=2") != std::string::npos, "summary includes q4_fused_rs_verify");
}

void test_clamping_overflow_and_malformed() {
    // 2^32 narrowing-wraparound & huge overflow clamping
    {
        const auto cfg = parse_map({
            {"LLAMA_QWEN4_KV_QSA_CACHE_MB",  "999999999999"},
            {"LLAMA_KV_OFFLOAD_IO_THREADS",  "4294967296"},
            {"LLAMA_KV_OFFLOAD_CHUNK_KB",    "4294967296"},
            {"LLAMA_KV_CACHE_DEBUG",         "99"},
            {"LLAMA_Q4_FUSED_RS_VERIFY",     "-3"},
        });
        CHECK(cfg.qsa_cache_mb_set && cfg.qsa_cache_bytes == 1024ull * 1024ull * 1024ull,
              "qsa_cache_mb clamps overflow to 1024 MiB");
        CHECK(cfg.io_threads == 32u, "io_threads=2^32 clamps to 32 without wraparound");
        CHECK(cfg.io_chunk_kb == 8192u, "io_chunk_kb=2^32 clamps to 8192 without wraparound");
        CHECK(cfg.kv_cache_debug == 10, "kv_cache_debug clamps to 10");
        CHECK(cfg.q4_fused_rs_verify == 0, "negative q4_fused_rs_verify clamps to 0");
    }

    // Explicit QSA cache disable (LLAMA_QWEN4_KV_QSA_CACHE_MB=0) distinguishes from unset
    {
        const auto cfg = parse_map({ {"LLAMA_QWEN4_KV_QSA_CACHE_MB", "0"} });
        CHECK(cfg.qsa_cache_mb_set && cfg.qsa_cache_bytes == 0u, "qsa_cache_mb=0 sets flag with 0 bytes");
        CHECK(cfg.format_overrides().find("qsa_cache_mb=0") != std::string::npos, "summary records explicit qsa_cache_mb=0");
    }

    // Sub-floor & 4-KiB alignment on chunk_kb, plus out-of-range block_tokens rejection
    {
        const auto cfg_low = parse_map({
            {"LLAMA_KV_OFFLOAD_CHUNK_KB",     "16"},
            {"LLAMA_KV_OFFLOAD_BLOCK_TOKENS", "2"},   // < 4 rejected -> auto (0)
        });
        const auto cfg_align = parse_map({
            {"LLAMA_KV_OFFLOAD_CHUNK_KB",     "65"},  // rounds up to 68
            {"LLAMA_KV_OFFLOAD_BLOCK_TOKENS", "512"}, // > 256 rejected -> auto (0)
        });
        CHECK(cfg_low.io_chunk_kb == 64u, "chunk_kb=16 clamps up to 64");
        CHECK(cfg_low.kv_offload_block_tokens == 0u, "block_tokens=2 rejected");
        CHECK(cfg_align.io_chunk_kb == 68u, "chunk_kb=65 aligns up to 68");
        CHECK(cfg_align.kv_offload_block_tokens == 0u, "block_tokens=512 rejected");
    }

    // Malformed strings fall back safely to defaults
    {
        const auto cfg = parse_map({
            {"LLAMA_KV_PAGED",                 "garbage"},
            {"LLAMA_KV_PAGED_BLOCK_SIZE",      "abc"},
            {"LLAMA_KV_PAGED_INIT_PAGES",      "-4"},
            {"LLAMA_KV_OFFLOAD_IO_THREADS",    "xyz"},
            {"LLAMA_KV_OFFLOAD_CHUNK_KB",      "0"},
            {"LLAMA_KV_OFFLOAD_INTERLEAVE_KV", "maybe"},
            {"LLAMA_KV_OFFLOAD_O_DIRECT",      "maybe"},
            {"LLAMA_Q4_GDN_FP16_SNAP",         "junk"},
            {"GGML_HEXAGON_OPFILTER",          "[invalid_regex"},
        });
        CHECK(cfg.kv_paged == -1, "malformed kv_paged keeps unset");
        CHECK(cfg.kv_paged_block_size == 256u, "malformed block_size keeps 256");
        CHECK(cfg.kv_paged_init_pages == 1u, "negative init_pages keeps 1");
        CHECK(cfg.io_threads == 0u, "malformed io_threads keeps auto");
        CHECK(cfg.io_chunk_kb == 0u, "chunk_kb=0 keeps auto");
        CHECK(cfg.interleave_kv == -1 && cfg.o_direct == -1, "malformed tribool keeps auto");
        CHECK(cfg.q4_gdn_fp16_snap == true, "malformed fp16_snap keeps default true");
        CHECK(cfg.htp_opfilter_excludes_gdn() == true, "invalid opfilter regex safely excludes GDN");
    }

    // GGML_HEXAGON_OPFUSION bitmask semantics (bit 6 = HTP_FUSE_GDN_CPY)
    {
        CHECK(parse_map({{"GGML_HEXAGON_OPFUSION", "1"}}).htp_opfusion_gdn_cpy == true, "opfusion=1 enables all");
        CHECK(parse_map({{"GGML_HEXAGON_OPFUSION", "0x40"}}).htp_opfusion_gdn_cpy == true, "opfusion=0x40 enables bit 6");
        CHECK(parse_map({{"GGML_HEXAGON_OPFUSION", "0x15"}}).htp_opfusion_gdn_cpy == false, "opfusion=0x15 lacks bit 6");
        CHECK(parse_map({{"GGML_HEXAGON_OPFUSION", "-1"}}).htp_opfusion_gdn_cpy == false, "opfusion=-1 disables");
        CHECK(parse_map({{"GGML_HEXAGON_OPFILTER", "SOFT_MAX"}}).htp_opfilter_excludes_gdn() == false,
              "opfilter=SOFT_MAX does not exclude GDN/CPY");
        CHECK(parse_map({{"GGML_HEXAGON_OPFILTER", "cpy"}}).htp_opfilter_excludes_gdn() == true,
              "opfilter=cpy (case-insensitive) excludes GDN/CPY");
    }
}

} // namespace

int main() {
    test_defaults();
    test_valid_overrides_and_summary();
    test_clamping_overflow_and_malformed();

    std::printf("test-kv-config: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
