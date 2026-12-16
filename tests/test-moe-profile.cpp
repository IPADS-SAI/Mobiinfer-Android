#include "llama-moe-profile.h"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (cond) { \
        ++g_pass; \
    } else { \
        ++g_fail; \
        std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
    } \
} while (0)

namespace {

llama_moe::moe_profile_target make_valid_target() {
    llama_moe::moe_profile_target t;
    t.device = "device-a";
    t.soc = "sm8750";
    t.backend = "hexagon";
    t.model_id = "qwen4-35b-a3b-q2k";
    t.quant = "Q2_K";
    t.package_revision = std::string(64, 'a');
    t.runtime_compat = "v1";
    t.mode = "text";
    t.ram_tier_gib = 16;
    t.htp_sessions = 2;
    t.context_size = 4096;
    t.budget_mb = 10200;
    return t;
}

llama_moe::moe_profile_settings make_valid_settings() {
    llama_moe::moe_profile_settings s;
    s.prefetch = 0;                 // explicit zero must be preserved
    s.lookahead_horizon = 2;
    s.cache_slots = 156;
    s.io_threads = 4;
    s.draft_n_max = 3;
    s.spec_io_adaptive = false;     // explicit false must be preserved
    return s;
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const char * tag) {
        static std::atomic<int> seq{0};
        const int id = seq.fetch_add(1);
#if defined(__unix__) || defined(__APPLE__)
        const long pid = (long) ::getpid();
#else
        const long pid = 0;
#endif
        dir = std::filesystem::temp_directory_path() /
            ("llama_test_" + std::string(tag) + "_" + std::to_string(pid) + "_" + std::to_string(id));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_bytes(const std::filesystem::path & p, const std::string & data) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(data.data(), (std::streamsize) data.size());
}

} // namespace

static void test_profile_roundtrip_and_optional_zero_false() {
    const auto target = make_valid_target();
    const auto settings = make_valid_settings();
    const auto doc = llama_moe::serialize_moe_profile_document("reviewed-qwen4-16g", target, settings);

    const auto res = llama_moe::parse_moe_profile(doc, target);
    CHECK(res.matched && res.profile_id == "reviewed-qwen4-16g" && res.reason.empty(),
          "valid moe_profile v1 matches exact target");
    CHECK(res.settings.prefetch.has_value() && *res.settings.prefetch == 0,
          "explicit prefetch=0 preserved");
    CHECK(res.settings.spec_io_adaptive.has_value() && *res.settings.spec_io_adaptive == false,
          "explicit spec_io_adaptive=false preserved");
    CHECK(res.settings.cache_slots == 156 && res.settings.lookahead_horizon == 2 &&
          res.settings.io_threads == 4 && res.settings.draft_n_max == 3,
          "all numeric settings decoded accurately");

    // Partial settings leave omitted fields disengaged.
    llama_moe::moe_profile_settings partial;
    partial.cache_slots = 128;
    const auto doc_partial = llama_moe::serialize_moe_profile_document("partial-1", target, partial);
    const auto res_partial = llama_moe::parse_moe_profile_text(doc_partial.dump(), target);
    CHECK(res_partial.matched && res_partial.settings.cache_slots == 128 &&
          !res_partial.settings.prefetch.has_value() &&
          !res_partial.settings.spec_io_adaptive.has_value(),
          "partial settings leave absent fields disengaged");
}

static void test_profile_schema_and_target_rejections() {
    const auto target = make_valid_target();
    const auto settings = make_valid_settings();
    const auto valid_doc = llama_moe::serialize_moe_profile_document("p1", target, settings);

    // Version checks (including float 1.0 and bool true).
    for (const nlohmann::json & bad_ver : std::vector<nlohmann::json>{ 0, 2, 1.0, "1", true, nullptr }) {
        auto doc = valid_doc;
        doc["moe_profile"]["version"] = bad_ver;
        const auto res = llama_moe::parse_moe_profile(doc, target);
        CHECK(!res.matched && res.reason == "unsupported moe_profile version",
              "bad version rejected: %s", bad_ver.dump().c_str());
    }

    // Invalid profile_id (empty, control char, oversized, non-string).
    for (const nlohmann::json & bad_id : std::vector<nlohmann::json>{ "", "bad\nid", "bad\x1f", std::string(300, 'x'), 42 }) {
        auto doc = valid_doc;
        doc["moe_profile"]["profile_id"] = bad_id;
        const auto res = llama_moe::parse_moe_profile(doc, target);
        CHECK(!res.matched, "invalid profile_id rejected");
    }

    // Extra field inside moe_profile object rejected.
    {
        auto doc = valid_doc;
        doc["moe_profile"]["extra"] = 1;
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "extra moe_profile key rejected");
    }

    // Numeric float coercion on target rejected (16.0 != 16).
    {
        auto doc = valid_doc;
        doc["moe_profile"]["match"]["ram_tier_gib"] = 16.0;
        const auto res = llama_moe::parse_moe_profile(doc, target);
        CHECK(!res.matched && res.reason == "invalid match: ram_tier_gib",
              "float ram_tier_gib rejected");
    }

    // Package revision must be exact 64-char lowercase hex SHA-256.
    for (const std::string & bad_rev : std::vector<std::string>{
            "", std::string(63, 'a'), std::string(65, 'a'), std::string(64, 'A'), std::string(64, 'g') }) {
        auto bad_target = target;
        bad_target.package_revision = bad_rev;
        const auto doc = llama_moe::serialize_moe_profile_document("p1", bad_target, settings);
        const auto res = llama_moe::parse_moe_profile(doc, bad_target);
        CHECK(!res.matched && res.reason == "invalid match: package_revision",
              "bad package_revision rejected");
    }

    // Invalid enum / bounds on target.
    {
        auto bad = target;
        bad.backend = "vulkan";
        CHECK(!llama_moe::parse_moe_profile(llama_moe::serialize_moe_profile_document("p1", bad, settings), bad).matched,
              "non-hexagon backend rejected");
    }
    {
        auto bad = target;
        bad.mode = "audio";
        CHECK(!llama_moe::parse_moe_profile(llama_moe::serialize_moe_profile_document("p1", bad, settings), bad).matched,
              "invalid mode rejected");
    }
    {
        auto bad = target;
        bad.htp_sessions = 3;
        CHECK(!llama_moe::parse_moe_profile(llama_moe::serialize_moe_profile_document("p1", bad, settings), bad).matched,
              "htp_sessions=3 rejected");
    }

    // Single field mismatch between expected and actual.
    {
        auto actual_diff = target;
        actual_diff.budget_mb = 8000;
        const auto res = llama_moe::parse_moe_profile(valid_doc, actual_diff);
        CHECK(!res.matched && res.reason == "match mismatch: budget_mb",
              "budget_mb mismatch reported");
    }
    {
        auto actual_diff = target;
        actual_diff.mode = "vision";
        const auto res = llama_moe::parse_moe_profile(valid_doc, actual_diff);
        CHECK(!res.matched && res.reason == "match mismatch: mode",
              "mode mismatch reported");
    }

    // Settings validation bounds and unknown keys.
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"] = nlohmann::json::object();
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "empty settings rejected");
    }
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"]["unknown_knob"] = 1;
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "unknown settings key rejected");
    }
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"]["prefetch"] = 17;
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "prefetch > 16 rejected");
    }
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"]["cache_slots"] = 7;
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "cache_slots < 8 rejected");
    }
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"]["cache_slots"] = 257;
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "cache_slots > 256 rejected");
    }
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"]["spec_io_adaptive"] = 1;
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "non-boolean spec_io_adaptive rejected");
    }
    {
        auto doc = valid_doc;
        doc["moe_profile"]["settings"]["io_threads"] = std::numeric_limits<uint64_t>::max();
        CHECK(!llama_moe::parse_moe_profile(doc, target).matched, "uint64 max overflow rejected");
    }
}

static void test_profile_text_bounds_and_dos_guards() {
    const auto target = make_valid_target();

    CHECK(!llama_moe::parse_moe_profile_text("", target).matched, "empty text rejected");
    CHECK(!llama_moe::parse_moe_profile_text("{not-json", target).matched, "malformed JSON rejected");

    // Oversized text rejected before parsing.
    const std::string huge(llama_moe::kMoeProfileMaxBytes + 1, ' ');
    const auto res_huge = llama_moe::parse_moe_profile_text(huge, target);
    CHECK(!res_huge.matched && res_huge.reason == "moe_profile document size out of bounds",
          "oversized moe_profile text rejected");

    // Deeply nested JSON rejected before recursion.
    const std::string deep = std::string(32, '[') + std::string(32, ']');
    const auto res_deep = llama_moe::parse_moe_profile_text(deep, target);
    CHECK(!res_deep.matched && res_deep.reason == "invalid moe_profile JSON structure",
          "deeply nested JSON rejected");

    // Embedded NUL rejected.
    std::string with_nul = "{\"moe_profile\":{}}";
    with_nul.push_back('\0');
    CHECK(!llama_moe::parse_moe_profile_text(with_nul, target).matched, "embedded NUL rejected");
}

static void test_manifest_inspection_and_disk_verification() {
    const nlohmann::json valid_manifest = {
        { "entries", nlohmann::json::array({
            { { "layer", 0 }, { "tensor_family", "ffn_gate_exps" },    { "repacked_file", "layer_000.bin" } },
            { { "layer", 0 }, { "tensor_family", "ffn_up_exps" },      { "repacked_file", "layer_000.bin" } },
            { { "layer", 1 }, { "tensor_family", "ffn_down_exps" },    { "repacked_file", "shards/layer_001.bin" } },
            { { "layer", 2 }, { "tensor_family", "ffn_gate_up_exps" }, { "repacked_file", "layer_002.bin" } },
            { { "layer", 2 }, { "tensor_family", "ffn_norm" },         { "repacked_file", "../ignored_non_routed.bin" } },
        }) },
    };

    const auto insp = llama_moe::inspect_moe_expert_manifest_text(valid_manifest.dump());
    CHECK(insp.ok && insp.max_layer == 2 && insp.shard_paths.size() == 3,
          "valid manifest inspected with deduplicated sorted shards");
    CHECK(insp.shard_paths[0] == "layer_000.bin" &&
          insp.shard_paths[1] == "layer_002.bin" &&
          insp.shard_paths[2] == "shards/layer_001.bin",
          "shard paths sorted deterministically");

    // Path traversal and malformed shard paths rejected.
    const std::vector<std::string> unsafe_paths = {
        "", "../outside.bin", "/etc/passwd", "a/../../b.bin",
        "shards\\layer_000.bin", "..\\..\\etc\\passwd",
        "a//b.bin", "shards/", "./layer_000.bin", "a/./b.bin",
    };
    for (const auto & bad_path : unsafe_paths) {
        const nlohmann::json bad_manifest = {
            { "entries", nlohmann::json::array({
                { { "layer", 0 }, { "tensor_family", "ffn_gate_exps" }, { "repacked_file", bad_path } },
            }) },
        };
        const auto bad_insp = llama_moe::inspect_moe_expert_manifest(bad_manifest);
        CHECK(!bad_insp.ok, "unsafe repacked_file rejected: '%s'", bad_path.c_str());
    }
    // Embedded NUL inside repacked_file rejected.
    {
        std::string nul_path = "layer_000.bin";
        nul_path.push_back('\0');
        nul_path += "x";
        const nlohmann::json bad_manifest = {
            { "entries", nlohmann::json::array({
                { { "layer", 0 }, { "tensor_family", "ffn_gate_exps" }, { "repacked_file", nul_path } },
            }) },
        };
        CHECK(!llama_moe::inspect_moe_expert_manifest(bad_manifest).ok,
              "embedded NUL repacked_file rejected");
    }

    // On-disk package verification (valid, missing, empty, directory, symlink escape).
    TempDirGuard tmp("moe_pkg");
    const auto exp_dir = tmp.dir / "experts";
    write_bytes(exp_dir / "manifest.json", valid_manifest.dump());
    write_bytes(exp_dir / "layer_000.bin", "payload0");
    write_bytes(exp_dir / "shards/layer_001.bin", "payload1");
    write_bytes(exp_dir / "layer_002.bin", "payload2");

    std::string reason;
    CHECK(llama_moe::verify_moe_package_on_disk(exp_dir, insp, &reason),
          "complete on-disk package verified (reason=%s)", reason.c_str());

    // Empty shard rejected.
    write_bytes(exp_dir / "layer_002.bin", "");
    CHECK(!llama_moe::verify_moe_package_on_disk(exp_dir, insp, &reason),
          "empty 0-byte shard rejected");

    // Directory in place of shard rejected.
    std::filesystem::remove(exp_dir / "layer_002.bin");
    std::filesystem::create_directories(exp_dir / "layer_002.bin");
    CHECK(!llama_moe::verify_moe_package_on_disk(exp_dir, insp, &reason),
          "directory in place of shard rejected");

    // Missing shard rejected.
    std::filesystem::remove(exp_dir / "layer_002.bin");
    CHECK(!llama_moe::verify_moe_package_on_disk(exp_dir, insp, &reason),
          "missing shard rejected");

#if defined(__unix__) || defined(__APPLE__)
    // Symlink pointing outside experts_dir into a sibling dir with a matching
    // string prefix ("experts_outside") must be rejected by component-prefix check.
    const auto outside_dir = tmp.dir / "experts_outside";
    write_bytes(outside_dir / "secret.bin", "outside");
    std::error_code ec;
    std::filesystem::create_symlink(outside_dir / "secret.bin", exp_dir / "layer_002.bin", ec);
    if (!ec) {
        CHECK(!llama_moe::verify_moe_package_on_disk(exp_dir, insp, &reason),
              "symlink escaping to prefix-matched sibling dir rejected");
    }
#endif
}

static std::string read_file_bounded(const std::filesystem::path & p, size_t max_bytes, bool & ok) {
    ok = false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) {
        return {};
    }
    const auto sz = std::filesystem::file_size(p, ec);
    if (ec || sz == 0 || sz > max_bytes) {
        return {};
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.good()) {
        return {};
    }
    std::string buf((size_t) sz, '\0');
    if (!ifs.read(buf.data(), (std::streamsize) sz)) {
        return {};
    }
    ok = true;
    return buf;
}

static int run_verify_file_cli(const char * profile_path, const char * actual_path) {
    bool ok = false;
    const std::string text = read_file_bounded(profile_path, llama_moe::kMoeProfileMaxBytes, ok);
    if (!ok) {
        std::fprintf(stderr, "verify-file: failed to read profile file '%s'\n", profile_path);
        return 2;
    }
    nlohmann::json actual;
    if (actual_path != nullptr) {
        bool aok = false;
        const std::string atext = read_file_bounded(actual_path, llama_moe::kMoeProfileMaxBytes, aok);
        if (!aok) {
            std::fprintf(stderr, "verify-file: failed to read actual target '%s'\n", actual_path);
            return 2;
        }
        actual = nlohmann::json::parse(atext, nullptr, /*allow_exceptions=*/false);
        if (actual.is_discarded()) {
            std::fprintf(stderr, "verify-file: malformed actual target JSON\n");
            return 2;
        }
    } else {
        const nlohmann::json doc = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
        if (doc.is_discarded() || !doc.is_object() ||
            !doc.contains("moe_profile") || !doc["moe_profile"].is_object() ||
            !doc["moe_profile"].contains("match")) {
            std::fprintf(stderr, "verify-file: malformed moe_profile document\n");
            return 1;
        }
        actual = doc["moe_profile"]["match"];
    }

    const auto res = llama_moe::parse_moe_profile_text(text, actual);
    if (!res.matched) {
        std::fprintf(stderr, "verify-file: rejected (%s)\n", res.reason.c_str());
        return 1;
    }
    std::printf("verify-file: OK profile_id=%s\n", res.profile_id.c_str());
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--verify-file") {
        return run_verify_file_cli(argv[2], argc >= 4 ? argv[3] : nullptr);
    }
    test_profile_roundtrip_and_optional_zero_false();
    test_profile_schema_and_target_rejections();
    test_profile_text_bounds_and_dos_guards();
    test_manifest_inspection_and_disk_verification();
    std::printf("test-moe-profile: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
