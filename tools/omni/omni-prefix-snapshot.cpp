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

std::string expert_identity(const std::string & path) {
    if (std::filesystem::is_regular_file(path)) return file_identity(path);
    std::vector<std::string> files;
    for (const auto & entry : std::filesystem::recursive_directory_iterator(path)) {
        if (entry.is_regular_file()) files.push_back(file_identity(entry.path().string()));
    }
    if (files.empty()) throw std::runtime_error("empty expert bundle");
    std::sort(files.begin(), files.end());
    std::string result;
    for (const auto & file : files) result += std::to_string(file.size()) + ":" + file;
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
    const char * dir = std::getenv("OMNI_PREFIX_SNAPSHOT_DIR");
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
        if (!p.moe_experts.empty()) result->spec.model_fingerprint += ":" + expert_identity(p.moe_experts);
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
        LOG_INF("omni: prefix snapshot miss\n");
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
    LOG_INF("omni: prefix snapshot hit tokens=%zu restore_ms=%.3f reuse_capture=%d\n",
            tokens.size(), (ggml_time_us() - start) / 1000.0, restored_capture);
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
            tokens = tokens, state = ctx.system_state_snapshot, draft = ctx.system_dft_state_snapshot, has_draft = has_draft] {
            try {
                const bool ok = store->save_captured_snapshot(state, tokens, spec, draft, has_draft ? &draft_spec : nullptr);
                LOG_INF("omni: prefix snapshot save=%s\n", ok ? "ok" : "failed");
            } catch (const std::exception & e) {
                LOG_WRN("omni: prefix snapshot write failed: %s\n", e.what());
            }
        });
    } catch (const std::exception & e) {
        LOG_WRN("omni: prefix snapshot writer unavailable: %s\n", e.what());
    }
}
