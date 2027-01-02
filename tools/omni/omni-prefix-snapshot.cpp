#include "omni-prefix-snapshot.h"
#include "omni.h"
#include "common.h"
#include "build-info.h"
#include "log.h"
#include "speculative.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

OmniPrefixSnapshot::~OmniPrefixSnapshot() {
    if (writer.valid()) writer.wait();
#ifndef _WIN32
    if (lock_fd >= 0) close(lock_fd);
#endif
}

namespace {
std::string file_identity(const std::string & path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto canonical = fs::canonical(path, ec);
    if (ec || !fs::is_regular_file(canonical, ec)) throw std::runtime_error("missing model file");
    const auto size = fs::file_size(canonical, ec);
    if (ec) throw std::runtime_error("model size unavailable");
    const auto stamp = fs::last_write_time(canonical, ec);
    if (ec) throw std::runtime_error("model timestamp unavailable");
    return canonical.string() + ":" + std::to_string(size) + ":" + std::to_string(static_cast<long long>(stamp.time_since_epoch().count()));
}

std::string optional_file_identity(const std::filesystem::path & path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto canonical = fs::canonical(path, ec);
    if (ec || !fs::is_regular_file(canonical, ec)) {
        return "missing:" + path.lexically_normal().u8string();
    }
    const auto size = fs::file_size(canonical, ec);
    if (ec) throw std::runtime_error("expert file size unavailable");
    const auto stamp = fs::last_write_time(canonical, ec);
    if (ec) throw std::runtime_error("expert file timestamp unavailable");
    return canonical.u8string() + ":" + std::to_string(size) + ":" +
        std::to_string(static_cast<long long>(stamp.time_since_epoch().count()));
}

// Weight identity of external MoE experts (--moe-experts: a directory, or the manifest
// itself under any name), matching server_kv_snapshot_experts_identity() and the experts
// loader: the manifest and its routed shard entries (tensor_family ffn_*_exps), plus the
// same-named files under an LLAMA_MOE_HTP_PACKED_DIR override.
std::string expert_identity(const std::string & path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path input = fs::u8path(path);
    const fs::path manifest = fs::is_directory(input, ec) ? input / "manifest.json" : input;
    if (ec || !fs::is_regular_file(manifest, ec)) {
        throw std::runtime_error("missing expert manifest");
    }

    const char * packed_env = std::getenv("LLAMA_MOE_HTP_PACKED_DIR"); // ci-allow-env: must mirror the experts loader, which reads this override directly
    const fs::path packed_dir = (packed_env && packed_env[0]) ? fs::u8path(packed_env) : fs::path();

    std::vector<fs::path> files = { manifest };
    if (!packed_dir.empty()) {
        files.push_back(packed_dir / "manifest.json");
    }

    std::ifstream stream(manifest);
    const auto doc = nlohmann::json::parse(stream, nullptr, /*allow_exceptions=*/false);
    if (!doc.is_object() || !doc.contains("entries") || !doc["entries"].is_array()) {
        throw std::runtime_error("invalid expert manifest");
    }
    for (const auto & e : doc["entries"]) {
        if (!e.is_object() || !e.contains("repacked_file") || !e["repacked_file"].is_string()) {
            continue;
        }
        // Match the loader's routed families (llama-moe-expert-roles.inc); skip non-routed entries.
        const std::string family = e.value("tensor_family", std::string());
        if (family != "ffn_gate_up_exps" && family != "ffn_gate_exps" &&
            family != "ffn_up_exps" && family != "ffn_down_exps") {
            continue;
        }
        const fs::path shard = fs::u8path(e["repacked_file"].get<std::string>());
        files.push_back(manifest.parent_path() / shard);
        if (!packed_dir.empty()) {
            files.push_back(packed_dir / shard.filename());
        }
    }

    std::vector<std::string> entries;
    entries.reserve(files.size());
    for (const auto & f : files) {
        entries.push_back(optional_file_identity(f));
    }
    std::sort(entries.begin(), entries.end());
    entries.erase(std::unique(entries.begin(), entries.end()), entries.end());

    std::string result;
    for (const auto & entry : entries) {
        result += std::to_string(entry.size()) + ":" + entry;
    }
    if (!packed_dir.empty()) {
        std::error_code pec;
        const auto canon_packed = fs::weakly_canonical(packed_dir, pec);
        const std::string packed_id = pec ? packed_dir.lexically_normal().u8string() : canon_packed.u8string();
        result += "|packed=" + std::to_string(packed_id.size()) + ":" + packed_id;
    }
    return result;
}

llama_kv_snapshot_context_spec context_spec(llama_context * ctx, const std::string & path,
                                          ggml_type k, ggml_type v, bool swa_full) {
    char split[32] = {};
    if (llama_model_meta_val_str(llama_get_model(ctx), "split.count", split, sizeof(split)) > 0 &&
        std::string(split) != "1") throw std::runtime_error("split model unsupported");
    std::string identity = file_identity(path) + ":omni-prefix-v1:" + llama_commit() +
        ":" + llama_build_target() + ":swa_full=" + std::to_string(swa_full);
    const auto * model = llama_get_model(ctx);
    for (int i = 0; i < llama_model_n_devices(model); ++i) {
        identity += ":" + std::string(ggml_backend_dev_name(llama_model_get_device(model, i)));
    }
    return llama_kv_snapshot_store::make_runtime_spec(ctx, identity, k, v);
}
}

std::shared_ptr<OmniPrefixSnapshot> OmniPrefixSnapshot::prepare(
        omni_context & ctx, const std::string & prefix, const std::string & suffix, const std::string & ref) {
    const char * dir = std::getenv("OMNI_PREFIX_SNAPSHOT_DIR"); // ci-allow-env: opt-in persistent prefix snapshot cache dir
    if (!dir || !*dir || !ctx.duplex_mode || !ctx.duplex_slot_protocol || ctx.n_past != 0 ||
        !ref.empty() || !ctx.ctx_llama || !ctx.params || prefix.size() + suffix.size() > 65536) return {};
    const auto & p = *ctx.params;
    // Mutable adapters and residual projections need their own identity contract.
    if (!p.lora_adapters.empty() || !p.control_vectors.empty() || !p.residual_proj_path.empty()) return {};
    // GGUF metadata overrides (e.g. RMS epsilon) change prefix KV but are not keyed.
    if (std::any_of(p.kv_overrides.begin(), p.kv_overrides.end(),
                    [](const llama_model_kv_override & o) { return o.key[0] != 0; })) return {};
    try {
        auto result = std::make_shared<OmniPrefixSnapshot>();
        result->tokens = common_tokenize(ctx.ctx_llama, prefix, false, true);
        const auto prefix_tokens = result->tokens.size();
        const auto tail = common_tokenize(ctx.ctx_llama, suffix, false, true);
        result->tokens.insert(result->tokens.end(), tail.begin(), tail.end());
        // Stay below the normal prefix prefill's duplex rollover trigger.
        if (result->tokens.empty() || result->tokens.size() >= llama_n_ctx(ctx.ctx_llama) ||
            (int64_t) result->tokens.size() >= (int64_t) p.n_ctx - 2048 ||
            llama_n_seq_max(ctx.ctx_llama) != 1) return {};
        result->spec = context_spec(ctx.ctx_llama, p.model.path, p.cache_type_k, p.cache_type_v, p.swa_full);
        result->has_experts = !p.moe_experts.empty();
        if (result->has_experts) result->spec.model_fingerprint += ":" + expert_identity(p.moe_experts);
        result->spec.model_fingerprint += ":prefix-tokens=" + std::to_string(prefix_tokens) +
            ":batch=" + std::to_string(p.n_batch) + ":moe-k=" + std::to_string(p.moe_k_prefill);
        result->has_draft = ctx.ctx_dft != nullptr;
        if (result->has_draft) {
            const auto & d = p.speculative.draft;
            result->draft_spec = context_spec(ctx.ctx_dft, d.mparams.path, d.cache_type_k, d.cache_type_v, p.swa_full);
        }
        // Draft identity is part of the target key, not just optional metadata.
        result->spec.model_fingerprint += result->has_draft
            ? ":draft=" + llama_kv_snapshot_store::compute_spec_hash(result->draft_spec) : ":no-draft";
        // The store index has no cross-instance locking. Fail open to prefill
        // when another engine/process owns this dedicated directory.
#ifdef _WIN32
        return {};
#else
        std::filesystem::create_directories(dir);
        const std::string lock_path = std::string(dir) + "/omni-prefix-v1.lock";
        result->lock_fd = open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (result->lock_fd < 0 || flock(result->lock_fd, LOCK_EX | LOCK_NB) != 0) return {};
#endif
        result->store = std::make_shared<llama_kv_snapshot_store>(
            llama_kv_snapshot_store_config{std::string(dir) + "/omni-prefix-v1", 256ULL << 20, 4});
        if (!result->store->is_open()) return {};
        return result;
    } catch (const std::exception & e) {
        LOG_WRN("omni: prefix snapshot unavailable: %s\n", e.what());
        return {};
    }
}

bool OmniPrefixSnapshot::restore(omni_context & ctx, bool reuse_capture) {
    restored_capture = false;
    llama_kv_snapshot_capture capture;
    const auto start = ggml_time_us();
    bool loaded = false;
    try {
        if (ctx.ctx_spec) {
            common_speculative_get_draft_params(ctx.ctx_spec, 0) = {};
            common_speculative_begin(ctx.ctx_spec, 0, {});
        }
        loaded = store->load_session_snapshot(ctx.ctx_llama, 0,
            llama_kv_snapshot_store::compute_key(spec, tokens.data(), tokens.size()), spec,
            nullptr, tokens.data(), tokens.size(), ctx.ctx_dft, has_draft ? &draft_spec : nullptr,
            /*require_draft=*/has_draft, nullptr, reuse_capture ? &capture : nullptr);
    } catch (const std::exception & e) {
        LOG_WRN("omni: prefix snapshot restore failed: %s\n", e.what());
    }
    if (!loaded && reuse_capture) {
        capture = {}; // release read buffers before retrying the ordinary path
        return restore(ctx, false);
    }
    if (!loaded) {
        // Even a partially failed target/draft restore must leave an empty prefill.
        llama_memory_clear(llama_get_memory(ctx.ctx_llama), true);
        if (ctx.ctx_dft) llama_memory_clear(llama_get_memory(ctx.ctx_dft), true);
        ctx.n_past = ctx.n_keep = 0;
        ctx.canvas_pos = {};
        ctx.spec_prompt_tokens.clear();
        ctx.spec_suspended = false;
        LOG_INF("omni: prefix snapshot miss experts=%d\n", has_experts ? 1 : 0);
        return false;
    }
    ctx.n_past = ctx.n_keep = (int) tokens.size();
    ctx.canvas_pos = {ctx.n_past, ctx.n_past};
    ctx.spec_suspended = false;
    ctx.spec_prompt_tokens = ctx.ctx_spec ? tokens : std::vector<llama_token>{};
    if (ctx.ctx_spec) common_speculative_begin(ctx.ctx_spec, 0, ctx.spec_prompt_tokens);
    if (reuse_capture) {
        try {
            // Match save_system_state_snapshot's begin -> finish -> begin contract.
            // Empty begin above discarded pending rows before restoring the paired state.
            if (ctx.ctx_spec && !common_speculative_finish(ctx.ctx_spec, 0)) {
                capture = {};
                return restore(ctx, false);
            }
            ctx.system_snapshot_n_past = ctx.n_past;
            ctx.system_snapshot_canvas_pos = ctx.canvas_pos;
            ctx.system_snapshot_spec_tokens = ctx.spec_prompt_tokens;
            ctx.system_state_snapshot = std::move(capture.target);
            ctx.system_dft_state_snapshot = std::move(capture.draft);
            if (ctx.ctx_spec) common_speculative_begin(ctx.ctx_spec, 0, ctx.spec_prompt_tokens);
            restored_capture = true;
        } catch (const std::exception & e) {
            LOG_WRN("omni: prefix capture reuse failed: %s\n", e.what());
            capture = {};
            return restore(ctx, false);
        }
    }
    LOG_INF("omni: prefix snapshot hit tokens=%zu restore_ms=%.3f reuse_capture=%d experts=%d\n",
            tokens.size(), (ggml_time_us() - start) / 1000.0, restored_capture, has_experts ? 1 : 0);
    return true;
}

void OmniPrefixSnapshot::save(const omni_context & ctx) {
    if (ctx.n_past != (int) tokens.size() || ctx.canvas_pos.pos != ctx.n_past ||
        ctx.canvas_pos.text_pos != ctx.n_past || ctx.system_state_snapshot.empty() ||
        ctx.system_state_snapshot.size() + ctx.system_dft_state_snapshot.size() > (128ULL << 20) ||
        (has_draft && (ctx.spec_suspended || ctx.system_dft_state_snapshot.empty() ||
                       ctx.system_snapshot_spec_tokens != tokens))) return;
    try {
        // Captures are immutable copies. No live context or engine pointer escapes.
        writer = std::async(std::launch::async, [store = store, spec = spec, draft_spec = draft_spec,
            tokens = tokens, state = ctx.system_state_snapshot, draft = ctx.system_dft_state_snapshot,
            has_draft = has_draft, has_experts = has_experts] {
            try {
                const bool ok = store->save_captured_snapshot(state, tokens, spec, draft, has_draft ? &draft_spec : nullptr);
                LOG_INF("omni: prefix snapshot save=%s experts=%d\n", ok ? "ok" : "failed", has_experts ? 1 : 0);
            } catch (const std::exception & e) {
                LOG_WRN("omni: prefix snapshot write failed: %s\n", e.what());
            }
        });
    } catch (const std::exception & e) {
        LOG_WRN("omni: prefix snapshot writer unavailable: %s\n", e.what());
    }
}
