#include "server-context-impl.h"

#include "log.h"
#include "src/llama-ext.h"
#include "src/llama-model.h"

#include <algorithm>
#include <cstdio>
#include <vector>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <fstream>
#include <limits>
#include <memory>
#include <new>

// Pure KV snapshot gating helpers (non-static so unit tests linking against
// `server-context` can exercise exact production logic without header churn).
size_t server_kv_snapshot_parse_resave_delta_override(const char * raw);
size_t server_kv_snapshot_effective_resave_delta(
        size_t n_tokens,
        size_t base_delta,
        size_t override_delta);
size_t server_kv_snapshot_resolve_resave_delta(size_t n_tokens, size_t base_delta);
int32_t server_kv_snapshot_stable_prefix(const llama_vocab * vocab, const server_tokens & input);
uint64_t server_kv_snapshot_min_bytes_from_geometry(
        size_t    n_tokens,
        size_t    live_kv_cells,
        uint32_t  n_kv_layers,
        uint32_t  n_head_kv,
        uint32_t  head_dim_k,
        uint32_t  head_dim_v,
        ggml_type type_k,
        ggml_type type_v,
        uint32_t  n_idx_layers,
        uint32_t  indexer_head_size);
uint64_t server_kv_snapshot_estimate_context_min_bytes(
        const llama_context * ctx,
        llama_seq_id          seq_id,
        size_t                n_tokens,
        ggml_type             type_k,
        ggml_type             type_v,
        bool                  allow_kv_payload);
bool server_kv_snapshot_requires_strict_prefix(
        common_context_seq_rm_type tgt_seq_rm_type,
        bool                       require_dft,
        common_context_seq_rm_type dft_seq_rm_type);
bool server_kv_snapshot_allow_draft_restore_at_length(
        bool                       has_dft_ctx,
        common_context_seq_rm_type dft_seq_rm_type,
        size_t                     entry_n_tokens,
        size_t                     prompt_n_tokens);
bool server_kv_snapshot_parse_moe_shrink_low_mb(const char * raw, int32_t & out_mb);
int32_t server_kv_snapshot_compute_restore_reclaim_low_mb(
        uint64_t restore_bytes,
        bool     kv_needs_alloc,
        bool     kv_streaming,
        int32_t  base_low_mb);
int32_t server_kv_snapshot_resolve_restore_reclaim_low_mb(
        uint64_t restore_bytes,
        bool     kv_needs_alloc,
        bool     kv_streaming);
std::string server_kv_snapshot_file_identity(const std::string & path);
std::string server_kv_snapshot_experts_identity(const std::string & path);

// Hash of name, size and mtime of each file (sizes/mtimes follow symlinks).
static std::string server_kv_snapshot_hash_files(std::vector<std::filesystem::path> files) {
    namespace fs = std::filesystem;
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    uint64_t h = 1469598103934665603ull; // FNV-1a
    auto mix = [&h](const void * data, size_t n) {
        const auto * b = static_cast<const unsigned char *>(data);
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ b[i]) * 1099511628211ull;
        }
    };
    for (const auto & f : files) {
        std::error_code e;
        const std::string name = f.filename().u8string();
        const uint64_t size  = (uint64_t) fs::file_size(f, e);
        const uint64_t sz    = e ? ~0ull : size;
        e.clear();
        const auto     mtime = fs::last_write_time(f, e);
        const int64_t  mt    = e ? -1 : (int64_t) mtime.time_since_epoch().count();
        mix(name.data(), name.size());
        mix(&sz, sizeof(sz));
        mix(&mt, sizeof(mt));
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "|fid=%016llx/%zu", (unsigned long long) h, files.size());
    return buf;
}

// Weight identity of a GGUF model file: the file and, for a split GGUF
// (-0000i-of-0000n.gguf), every part. Snapshots are keyed by path, so an in-place
// update (same path/shape/size, new weights) must change the key. Paths are UTF-8.
std::string server_kv_snapshot_file_identity(const std::string & path) {
    if (path.empty()) {
        return {};
    }
    namespace fs = std::filesystem;
    const fs::path input = fs::u8path(path);
    std::vector<fs::path> files = { input };
    int split_no = 0, split_count = 0;
    const std::string name = input.filename().u8string();
    if (name.size() > 20 && std::sscanf(name.c_str() + name.size() - 20, "-%5d-of-%5d.gguf", &split_no, &split_count) == 2 &&
            split_no >= 1 && split_count > 1 && split_count <= 99999) {
        char prefix[4096];
        if (llama_split_prefix(prefix, sizeof(prefix), path.c_str(), split_no - 1, split_count) > 0) {
            files.clear();
            for (int i = 0; i < split_count; ++i) {
                char part[4096];
                if (llama_split_path(part, sizeof(part), prefix, i, split_count) > 0) {
                    files.push_back(fs::u8path(part));
                }
            }
        }
    }
    return server_kv_snapshot_hash_files(std::move(files));
}

// Weight identity of external MoE experts (--moe-experts: a directory, or the manifest
// itself under any name), following the experts loader: the manifest and the shard
// files of its routed entries (tensor_family ffn_*_exps), plus the same-named files of
// an LLAMA_MOE_HTP_PACKED_DIR override, which the Hexagon path reads instead.
std::string server_kv_snapshot_experts_identity(const std::string & path) {
    if (path.empty()) {
        return {};
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path input = fs::u8path(path);
    const fs::path manifest = fs::is_directory(input, ec) ? input / "manifest.json" : input;
    std::vector<fs::path> files = { manifest };
    const char * packed_env = std::getenv("LLAMA_MOE_HTP_PACKED_DIR"); // ci-allow-env: must mirror the experts loader, which reads this override directly
    const fs::path packed_dir = packed_env && packed_env[0] ? fs::u8path(packed_env) : fs::path();
    if (!packed_dir.empty()) {
        files.push_back(packed_dir / "manifest.json");
    }
    std::ifstream stream(manifest);
    const auto doc = nlohmann::json::parse(stream, nullptr, /*allow_exceptions=*/false);
    if (doc.is_object() && doc.contains("entries") && doc["entries"].is_array()) {
        for (const auto & e : doc["entries"]) {
            if (!e.is_object() || !e.contains("repacked_file") || !e["repacked_file"].is_string()) {
                continue;
            }
            // the loader's routed families (llama-moe-expert-roles.inc); it skips every other entry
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
    }
    std::string id = server_kv_snapshot_hash_files(std::move(files));
    if (!packed_dir.empty()) {
        id += "|packed=" + packed_dir.u8string(); // the override directory selects the files read
    }
    return id;
}

namespace {

constexpr size_t   k_kv_snapshot_adaptive_divisor          = 8u;
constexpr uint32_t k_kv_snapshot_stable_min_tokens         = 256;
constexpr size_t   k_kv_snapshot_max_resave_override       = 1048576u; // 1M tokens upper clamp
constexpr int32_t  k_kv_snapshot_default_moe_shrink_low_mb = 1200;     // matches chunk_pager default prealloc reserve
constexpr int32_t  k_kv_snapshot_max_moe_shrink_low_mb     = 65536;    // matches LLAMA_MOE_CHUNK_SHRINK_LOW_MB upper bound
constexpr uint64_t k_kv_snapshot_max_restore_headroom_mb   = 4096ULL;
constexpr uint64_t k_kv_snapshot_streaming_headroom_cap_mb = 256ULL;
constexpr uint64_t k_kv_snapshot_file_header_bytes         = 12ULL;    // magic(4) + version(4) + n_tokens(4)
constexpr uint64_t k_kv_snapshot_min_cell_meta_bytes =
    (uint64_t) sizeof(llama_pos) + (uint64_t) sizeof(uint32_t) + (uint64_t) sizeof(llama_seq_id);

uint64_t kv_snap_sat_add_u64(uint64_t a, uint64_t b) {
    const uint64_t hi = (std::numeric_limits<uint64_t>::max)();
    return (a > hi - b) ? hi : (a + b);
}

uint64_t kv_snap_sat_mul_u64(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    const uint64_t hi = (std::numeric_limits<uint64_t>::max)();
    return (a > hi / b) ? hi : (a * b);
}

uint64_t kv_snap_safe_row_size(ggml_type type, uint64_t ne) {
    if ((int) type < 0 || (int) type >= (int) GGML_TYPE_COUNT || ne == 0) {
        return 0;
    }
    const int64_t blck = ggml_blck_size(type);
    const size_t  tsz  = ggml_type_size(type);
    if (blck <= 0 || tsz == 0 || (ne % (uint64_t) blck) != 0) {
        return 0;
    }
    return kv_snap_sat_mul_u64(ne / (uint64_t) blck, (uint64_t) tsz);
}

uint64_t kv_snap_estimate_total_save_min_bytes(
        const llama_context                  * ctx_tgt,
        const llama_context                  * ctx_dft,
        llama_seq_id                           seq_id,
        size_t                                 n_tokens,
        const llama_kv_snapshot_context_spec & spec,
        const llama_kv_snapshot_context_spec * dft_spec,
        bool                                   allow_dft_kv_payload) {
    const uint64_t tgt_min = server_kv_snapshot_estimate_context_min_bytes(
        ctx_tgt, seq_id, n_tokens, spec.type_k, spec.type_v, /*allow_kv_payload=*/ true);
    const uint64_t dft_min = (ctx_dft != nullptr && dft_spec != nullptr)
        ? server_kv_snapshot_estimate_context_min_bytes(
              ctx_dft, seq_id, n_tokens, dft_spec->type_k, dft_spec->type_v, allow_dft_kv_payload)
        : 0ULL;
    return kv_snap_sat_add_u64(tgt_min, dft_min);
}

} // namespace

int32_t server_kv_snapshot_stable_prefix(const llama_vocab * vocab, const server_tokens & input) {
    if (!vocab || vocab->get_type() == LLAMA_VOCAB_TYPE_NONE ||
        input.has_media() || input.size() <= k_kv_snapshot_stable_min_tokens) {
        return 0;
    }
    // Check for literal ChatML markers before tokenizing them. A non-ChatML
    // vocabulary may lack the byte tokens needed to tokenize these strings.
    const auto start = vocab->text_to_token("<|im_start|>");
    const auto end = vocab->text_to_token("<|im_end|>");
    const auto & tokens = input.get_tokens_no_media();
    const auto begin = tokens.begin() + (tokens.front() == llama_vocab_bos(vocab) ? 1 : 0);
    if (start == LLAMA_TOKEN_NULL || end == LLAMA_TOKEN_NULL || *begin != start) {
        return 0;
    }

    // ChatML text prompts (including MiniCPM-o 5.5) render tools in the system
    // turn. Identify its end directly in the prompt token stream so the latest
    // user boundary remains available for in-memory checkpoints.
    const auto system = common_tokenize(vocab, "<|im_start|>system\n", false, true);
    const auto user = common_tokenize(vocab, "<|im_start|>user\n", false, true);
    const auto turn_end = common_tokenize(vocab, "<|im_end|>\n", false, true);
    if (system.size() <= 1 || user.size() <= 1 ||
        system.front() != start || user.front() != start) {
        return 0;
    }
    if ((size_t) (tokens.end() - begin) < system.size() ||
        !std::equal(system.begin(), system.end(), begin)) {
        return 0;
    }
    const auto content_begin = begin + system.size();
    const auto boundary = std::find(content_begin, tokens.end(), start);
    if ((size_t) (boundary - tokens.begin()) < k_kv_snapshot_stable_min_tokens ||
        turn_end.empty() || (size_t) (boundary - content_begin) < turn_end.size() ||
        !std::equal(turn_end.begin(), turn_end.end(), boundary - turn_end.size()) ||
        (size_t) (tokens.end() - boundary) < user.size() ||
        !std::equal(user.begin(), user.end(), boundary)) {
        return 0;
    }
    return (int32_t) (boundary - tokens.begin());
}

size_t server_kv_snapshot_parse_resave_delta_override(const char * raw) {
    if (!raw || !*raw) {
        return 0u;
    }
    const char * b = raw;
    while (*b && std::isspace(static_cast<unsigned char>(*b))) {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) {
        --e;
    }
    if (b == e) {
        return 0u;
    }
    std::string trimmed(b, static_cast<size_t>(e - b));
    errno = 0;
    char * end = nullptr;
    const long long parsed = std::strtoll(trimmed.c_str(), &end, 10);
    if (end == trimmed.c_str() || *end != '\0') {
        return 0u;
    }
    if (errno == ERANGE) {
        return parsed > 0 ? k_kv_snapshot_max_resave_override : 0u;
    }
    if (parsed <= 0) {
        return 0u;
    }
    const uint64_t clamped = std::min<uint64_t>(
        static_cast<uint64_t>(parsed),
        static_cast<uint64_t>(k_kv_snapshot_max_resave_override));
    return static_cast<size_t>(std::max<uint64_t>(1ULL, clamped));
}

size_t server_kv_snapshot_effective_resave_delta(
        size_t n_tokens,
        size_t base_delta,
        size_t override_delta) {
    if (override_delta > 0u) {
        return override_delta;
    }
    const size_t scaled = n_tokens / k_kv_snapshot_adaptive_divisor;
    return std::max(base_delta, scaled);
}

size_t server_kv_snapshot_resolve_resave_delta(size_t n_tokens, size_t base_delta) {
    const size_t override_delta = server_kv_snapshot_parse_resave_delta_override(
        common_runtime_config::raw_env("LLAMA_KV_SNAPSHOT_RESAVE_DELTA"));
    return server_kv_snapshot_effective_resave_delta(n_tokens, base_delta, override_delta);
}

bool server_kv_snapshot_parse_moe_shrink_low_mb(const char * raw, int32_t & out_mb) {
    if (!raw || !*raw) {
        return false;
    }
    const char * b = raw;
    while (*b && std::isspace(static_cast<unsigned char>(*b))) {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) {
        --e;
    }
    if (b == e) {
        return false;
    }
    std::string trimmed(b, static_cast<size_t>(e - b));
    errno = 0;
    char * end = nullptr;
    const long long parsed = std::strtoll(trimmed.c_str(), &end, 10);
    if (errno == ERANGE || end == trimmed.c_str() || *end != '\0') {
        return false;
    }
    if (parsed < 0 || parsed > k_kv_snapshot_max_moe_shrink_low_mb) {
        return false;
    }
    out_mb = static_cast<int32_t>(parsed);
    return true;
}

int32_t server_kv_snapshot_compute_restore_reclaim_low_mb(
        uint64_t restore_bytes,
        bool     kv_needs_alloc,
        bool     kv_streaming,
        int32_t  base_low_mb) {
    if (!kv_needs_alloc || restore_bytes == 0ULL) {
        return 0;
    }
    const uint64_t clamped_base = base_low_mb <= 0
        ? 0ULL
        : static_cast<uint64_t>(std::min<int32_t>(base_low_mb, k_kv_snapshot_max_moe_shrink_low_mb));

    constexpr uint64_t k_mib = 1024ULL * 1024ULL;
    const uint64_t restore_mib = (restore_bytes > (std::numeric_limits<uint64_t>::max)() - (k_mib - 1ULL))
        ? ((std::numeric_limits<uint64_t>::max)() / k_mib)
        : ((restore_bytes + (k_mib - 1ULL)) / k_mib);

    uint64_t headroom_mb = 0ULL;
    if (kv_streaming) {
        // Streaming KV restores directly to the backing file with bounded RAM staging.
        headroom_mb = std::min<uint64_t>(restore_mib, k_kv_snapshot_streaming_headroom_cap_mb);
    } else {
        // Non-streaming paged/evicted KV allocates target (+ optional draft) payload plus
        // up to ~25% quantized growth rounding during ensure_capacity_for_restore().
        const uint64_t quantum_margin_mb = restore_mib / 4ULL;
        headroom_mb = std::min<uint64_t>(
            kv_snap_sat_add_u64(restore_mib, quantum_margin_mb),
            k_kv_snapshot_max_restore_headroom_mb);
    }

    const uint64_t total_mb = std::min<uint64_t>(
        kv_snap_sat_add_u64(clamped_base, headroom_mb),
        static_cast<uint64_t>(k_kv_snapshot_max_moe_shrink_low_mb));
    return static_cast<int32_t>(total_mb);
}

int32_t server_kv_snapshot_resolve_restore_reclaim_low_mb(
        uint64_t restore_bytes,
        bool     kv_needs_alloc,
        bool     kv_streaming) {
    if (!kv_needs_alloc || restore_bytes == 0ULL) {
        return 0;
    }
    int32_t base_low_mb = k_kv_snapshot_default_moe_shrink_low_mb;
    int32_t parsed = 0;
    if (server_kv_snapshot_parse_moe_shrink_low_mb(
            common_runtime_config::raw_env("LLAMA_MOE_CHUNK_SHRINK_LOW_MB"), parsed)) {
        base_low_mb = parsed;
    } else if (server_kv_snapshot_parse_moe_shrink_low_mb(
            common_runtime_config::raw_env("LLAMA_MOE_AUTO_LOW_MB"), parsed)) {
        base_low_mb = parsed;
    }
    return server_kv_snapshot_compute_restore_reclaim_low_mb(
        restore_bytes, kv_needs_alloc, kv_streaming, base_low_mb);
}

uint64_t server_kv_snapshot_min_bytes_from_geometry(
        size_t    n_tokens,
        size_t    live_kv_cells,
        uint32_t  n_kv_layers,
        uint32_t  n_head_kv,
        uint32_t  head_dim_k,
        uint32_t  head_dim_v,
        ggml_type type_k,
        ggml_type type_v,
        uint32_t  n_idx_layers,
        uint32_t  indexer_head_size) {
    uint64_t bytes = kv_snap_sat_add_u64(
        k_kv_snapshot_file_header_bytes,
        kv_snap_sat_mul_u64((uint64_t) n_tokens, (uint64_t) sizeof(llama_token)));
    if (live_kv_cells == 0u) {
        return bytes;
    }

    if (n_kv_layers > 0u && n_head_kv > 0u && head_dim_k > 0u) {
        const uint64_t n_embd_k = kv_snap_sat_mul_u64(n_head_kv, head_dim_k);
        const uint64_t k_row    = kv_snap_safe_row_size(type_k, n_embd_k);
        const uint64_t n_embd_v = kv_snap_sat_mul_u64(n_head_kv, head_dim_v);
        const uint64_t v_row    = (head_dim_v > 0u) ? kv_snap_safe_row_size(type_v, n_embd_v) : 0ULL;
        if (k_row > 0ULL) {
            const uint64_t per_cell_kv = kv_snap_sat_mul_u64(n_kv_layers, kv_snap_sat_add_u64(k_row, v_row));
            const uint64_t kv_bytes    = kv_snap_sat_mul_u64(
                (uint64_t) live_kv_cells,
                kv_snap_sat_add_u64(k_kv_snapshot_min_cell_meta_bytes, per_cell_kv));
            bytes = kv_snap_sat_add_u64(bytes, kv_bytes);
        }
    }

    if (n_idx_layers > 0u && indexer_head_size > 0u) {
        const uint64_t idx_k_row = kv_snap_safe_row_size(type_k, indexer_head_size);
        if (idx_k_row > 0ULL) {
            const uint64_t per_cell_idx = kv_snap_sat_mul_u64(n_idx_layers, idx_k_row);
            const uint64_t idx_bytes    = kv_snap_sat_mul_u64(
                (uint64_t) live_kv_cells,
                kv_snap_sat_add_u64(k_kv_snapshot_min_cell_meta_bytes, per_cell_idx));
            bytes = kv_snap_sat_add_u64(bytes, idx_bytes);
        }
    }

    return bytes;
}

// Only include payload for layouts whose serialized geometry is known. Read
// the existing per-sequence counters without scanning cells or sizing state.
uint64_t server_kv_snapshot_estimate_context_min_bytes(
        const llama_context * ctx,
        llama_seq_id          seq_id,
        size_t                n_tokens,
        ggml_type             type_k,
        ggml_type             type_v,
        bool                  allow_kv_payload) {
    const uint64_t base_bytes = kv_snap_sat_add_u64(
        k_kv_snapshot_file_header_bytes,
        kv_snap_sat_mul_u64((uint64_t) n_tokens, (uint64_t) sizeof(llama_token)));
    if (!ctx || !allow_kv_payload || n_tokens == 0u) {
        return base_bytes;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_memory_t mem  = llama_get_memory(ctx);
    if (!model || !mem || llama_memory_is_evicted(mem)) {
        return base_bytes;
    }
    if (llama_model_is_recurrent(model) || llama_model_is_diffusion(model)) {
        return base_bytes;
    }

    const llama_hparams & hp = model->hparams;
    // Sliding-window models may split layers across caches with different lengths.
    if (llama_model_n_swa(model) > 0 || llama_model_n_swa_sink(model) > 0 ||
        hp.n_swa > 0u || hp.n_swa_sink > 0u || hp.swa_type != LLAMA_SWA_TYPE_NONE) {
        return base_bytes;
    }

    // The range of positions can contain gaps. In hybrid memory the recurrent
    // tail also obscures the beginning of the attention cache.
    const size_t live_kv_cells = std::min<size_t>(n_tokens, mem->state_seq_min_kv_cells(seq_id));
    if (live_kv_cells == 0u) {
        return base_bytes;
    }

    // Exclude stateless, MLA, KV-sharing, and custom-layer-filter architectures
    // where KV allocation differs from standard per-layer K/V tensors.
    switch (model->arch) {
        case LLM_ARCH_UNKNOWN:
        case LLM_ARCH_CLIP:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_DSPINE:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
            return base_bytes;
        default:
            break;
    }

    if (hp.n_layer == 0u || hp.n_layer > LLAMA_MAX_LAYERS ||
        !hp.causal_attn ||
        hp.dec_n_layer > 0u ||
        hp.kv_only_nextn ||
        hp.nextn_predict_layers >= hp.n_layer ||
        hp.n_embd_head_k_mla_impl != 0u ||
        hp.n_embd_head_v_mla_impl != 0u ||
        hp.n_lora_kv != 0u) {
        return base_bytes;
    }

    const bool is_hybrid = llama_model_is_hybrid(model);
    uint32_t n_limit = hp.n_layer - hp.nextn_predict_layers;
    if (hp.n_layer_kv_from_start >= 0) {
        n_limit = std::min(n_limit, (uint32_t) hp.n_layer_kv_from_start);
    }

    // Accumulate exact per-layer K/V payload directly from the engine's resolved
    // hparams (honors attention.recurrent_layers arrays, variable per-layer GQA,
    // and K-only value_length == 0).
    uint64_t per_cell_kv = 0ULL;
    uint32_t n_kv_layers = 0u;
    for (uint32_t il = 0u; il < n_limit; ++il) {
        if (is_hybrid && hp.recurrent_layer_arr[il]) {
            continue;
        }
        const uint32_t n_head_kv_il = hp.n_head_kv_arr[il];
        const uint32_t hd_k_il      = hp.swa_layers[il] ? hp.n_embd_head_k_swa : hp.n_embd_head_k_full;
        const uint32_t hd_v_il      = hp.swa_layers[il] ? hp.n_embd_head_v_swa : hp.n_embd_head_v_full;
        if (n_head_kv_il == 0u || hd_k_il == 0u) {
            continue;
        }
        // The state writer resolves GQA dimensions as uint32_t. Wider model
        // metadata cannot safely be used to infer the size of those rows.
        if (std::max(hd_k_il, hd_v_il) > (std::numeric_limits<uint32_t>::max)() / n_head_kv_il) {
            return base_bytes;
        }
        const uint64_t n_embd_k_il = kv_snap_sat_mul_u64(n_head_kv_il, hd_k_il);
        const uint64_t k_row_il    = kv_snap_safe_row_size(type_k, n_embd_k_il);
        if (k_row_il == 0ULL) {
            return base_bytes;
        }
        uint64_t v_row_il = 0ULL;
        if (hd_v_il > 0u) {
            const uint64_t n_embd_v_il = kv_snap_sat_mul_u64(n_head_kv_il, hd_v_il);
            v_row_il = kv_snap_safe_row_size(type_v, n_embd_v_il);
            if (v_row_il == 0ULL) {
                return base_bytes;
            }
        }
        per_cell_kv = kv_snap_sat_add_u64(per_cell_kv, kv_snap_sat_add_u64(k_row_il, v_row_il));
        ++n_kv_layers;
    }

    uint64_t bytes = base_bytes;
    if (n_kv_layers > 0u && per_cell_kv > 0ULL) {
        const uint64_t kv_bytes = kv_snap_sat_mul_u64(
            (uint64_t) live_kv_cells,
            kv_snap_sat_add_u64(k_kv_snapshot_min_cell_meta_bytes, per_cell_kv));
        bytes = kv_snap_sat_add_u64(bytes, kv_bytes);
    }

    if (model->arch == LLM_ARCH_QWEN4EXP && n_kv_layers > 0u && hp.indexer_head_size > 0u) {
        const uint64_t idx_k_row = kv_snap_safe_row_size(type_k, hp.indexer_head_size);
        if (idx_k_row > 0ULL) {
            const uint64_t per_cell_idx = kv_snap_sat_mul_u64(n_kv_layers, idx_k_row);
            const uint64_t idx_bytes    = kv_snap_sat_mul_u64(
                (uint64_t) live_kv_cells,
                kv_snap_sat_add_u64(k_kv_snapshot_min_cell_meta_bytes, per_cell_idx));
            bytes = kv_snap_sat_add_u64(bytes, idx_bytes);
        }
    }

    return bytes;
}

bool server_kv_snapshot_requires_strict_prefix(
        common_context_seq_rm_type tgt_seq_rm_type,
        bool                       require_dft,
        common_context_seq_rm_type dft_seq_rm_type) {
    return tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
        (require_dft && dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART);
}

bool server_kv_snapshot_allow_draft_restore_at_length(
        bool                       has_dft_ctx,
        common_context_seq_rm_type dft_seq_rm_type,
        size_t                     entry_n_tokens,
        size_t                     prompt_n_tokens) {
    // TAG_PROMPT_LOGITS replays the final token on an exact-length hit.
    // Recurrent snapshots store only the tail state and cannot roll it back.
    return has_dft_ctx && (entry_n_tokens < prompt_n_tokens ||
        dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART);
}

void server_context_impl::emit_kv_diag_log(const std::string & line) const {
    server_context::kv_diag_log_cb_t cb;
    {
        std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
        cb = kv_diag_log_cb;
    }
    if (cb && !line.empty()) {
        cb(line.c_str());
    }
}

const char * server_context_impl::kv_offload_mode_to_str(int32_t mode) {
    switch (mode) {
        case LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT: return "idle_evict";
        case LLAMA_KV_OFFLOAD_MODE_STREAMING:  return "streaming";
        case LLAMA_KV_OFFLOAD_MODE_NONE:
        default:                               return "resident";
    }
}

server_context_impl::kv_snapshot_handle_state server_context_impl::inspect_kv_snapshot_state() const {
    kv_snapshot_handle_state st{};
    std::shared_ptr<std::atomic<bool>> flag;
    {
        std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
        st.store      = kv_snapshot_store;
        flag          = kv_snapshot_enabled_flag;
        st.min_tokens = kv_snapshot_min_tokens;
    }
    // weight files changed under the loaded model: no persisted snapshots (see build_kv_snapshot_spec)
    st.enabled    = flag && flag->load(std::memory_order_acquire) &&
                    !kv_snapshot_weights_drifted.load(std::memory_order_acquire);
    st.propagated = st.store && st.store->is_open();
    return st;
}

std::shared_ptr<llama_kv_snapshot_store> server_context_impl::acquire_active_kv_snapshot_store(uint32_t * out_min_tokens) const {
    std::shared_ptr<llama_kv_snapshot_store> store;
    std::shared_ptr<std::atomic<bool>>       flag;
    uint32_t                                 min_tok = k_llama_kv_snapshot_default_min_tokens;
    {
        std::lock_guard<std::mutex> lock(kv_snapshot_mtx);
        store   = kv_snapshot_store;
        flag    = kv_snapshot_enabled_flag;
        min_tok = kv_snapshot_min_tokens;
    }
    if (out_min_tokens) {
        *out_min_tokens = min_tok;
    }
    if (!flag || !flag->load(std::memory_order_acquire) || !store || !store->is_open()) {
        return nullptr;
    }
    if (kv_snapshot_weights_drifted.load(std::memory_order_acquire)) {
        return nullptr; // weight files changed under the loaded model: no persisted snapshots
    }
    return store;
}

bool server_context_impl::is_kv_snapshot_active() const {
    return acquire_active_kv_snapshot_store() != nullptr;
}

llama_kv_snapshot_context_spec server_context_impl::build_kv_snapshot_spec() const {
    std::string model_id = params_base.model.path +
        (params_base.kv_paged ? "|paged=1" : "|paged=0") +
        kv_snapshot_model_fid;
    if (!params_base.moe_experts.empty()) {
        model_id += "|experts=" + params_base.moe_experts + kv_snapshot_experts_fid;
        // Expert shards are opened lazily during inference, so a shard replaced after loading
        // changes the weights this context uses. Once that is seen, persisted snapshots are
        // disabled until the model is loaded again (even if the files change back, shards
        // already opened may differ); the operation in progress uses a key nothing can match.
        if (kv_snapshot_experts_drift.empty() &&
            server_kv_snapshot_experts_identity(params_base.moe_experts) !=
                kv_snapshot_experts_fid.substr(0, kv_snapshot_experts_fid.find("|fid=unstable"))) {
            kv_snapshot_experts_drift = "|experts-changed=" + std::to_string((uintptr_t) this) + "-" + std::to_string(ggml_time_us());
            kv_snapshot_weights_drifted.store(true, std::memory_order_release);
            SRV_WRN("%s", "MoE expert files changed after loading; persisted KV snapshots disabled until the model is reloaded\n");
        }
        model_id += kv_snapshot_experts_drift;
    }
    if (model_tgt && llama_model_has_residual_proj(model_tgt)) {
        const float rp_scale = llama_model_get_residual_proj_scale(model_tgt);
        if (std::isfinite(rp_scale) && rp_scale > 0.0f) {
            char scale_buf[32];
            std::snprintf(scale_buf, sizeof(scale_buf), "%.4f", (double) rp_scale);
            model_id += "|rproj=";
            model_id += scale_buf;
            if (!loaded_residual_proj_path.empty()) {
                model_id += ":";
                model_id += loaded_residual_proj_path;
            }
        }
    }
    return llama_kv_snapshot_store::make_spec(
        ctx_tgt, model_id, params_base.cache_type_k, params_base.cache_type_v);
}

llama_kv_snapshot_context_spec server_context_impl::build_kv_snapshot_draft_spec() const {
    if (!ctx_dft) {
        return {};
    }
    const std::string & dft_path = !params_base.speculative.draft.mparams.path.empty()
            ? params_base.speculative.draft.mparams.path
            : params_base.model.path;
    std::string model_id = dft_path +
        (params_base.kv_paged ? "|paged=1" : "|paged=0") +
        (params_base.speculative.draft.mparams.path.empty() ? kv_snapshot_model_fid : kv_snapshot_draft_fid) +
        "|ctx_type=" + std::to_string((int) dft_ctx_type) +
        "|swa=" + std::to_string(dft_n_swa_active) +
        "|all_swa=" + std::to_string(dft_all_swa) +
        "|sink=" + std::to_string(dft_swa_sink) +
        (dft_swa_full ? "|swa_full=1" : "|swa_full=0");
    return llama_kv_snapshot_store::make_spec(
        ctx_dft.get(), model_id,
        dft_type_k,
        dft_type_v);
}

bool server_context_impl::draft_requires_kv_snapshot(size_t n_tokens) const {
    if (!ctx_dft) {
        return false;
    }
    const bool feature_conditioned = std::any_of(
        params_base.speculative.types.begin(),
        params_base.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
        });
    if (!feature_conditioned) {
        return false;
    }
    int32_t safe_ctx = (int32_t) llama_n_ctx_seq(ctx_dft.get());
    if (const llama_model * dft_model = llama_get_model(ctx_dft.get())) {
        const int32_t n_ctx_train = (int32_t) llama_model_n_ctx_train(dft_model);
        if (n_ctx_train > 0 && n_ctx_train < safe_ctx) {
            safe_ctx = n_ctx_train;
        }
    }
    if (const int32_t v = common_runtime_config::draft_max_ctx_from_env(); v > 0 && v < safe_ctx) {
        safe_ctx = v;
    }
    const uint32_t block_need = (uint32_t) std::max<int32_t>(1, params_base.speculative.draft.n_max) + 1u;
    return safe_ctx > (int32_t) block_need && (n_tokens + block_need) <= (size_t) safe_ctx;
}

bool server_context_impl::draft_state_ready_for_snapshot(const server_slot & slot, size_t n_tokens) const {
    if (!ctx_dft || n_tokens == 0) {
        return false;
    }
    const llama_memory_t dft_mem = llama_get_memory(ctx_dft.get());
    if (!dft_mem) {
        return false;
    }
    const llama_pos dft_pos_min = llama_memory_seq_pos_min(dft_mem, slot.id);
    const llama_pos dft_pos_max = llama_memory_seq_pos_max(dft_mem, slot.id);
    if (dft_pos_min < 0 || dft_pos_max < 0) {
        return false;
    }
    const bool is_eagle3 = std::any_of(
        params_base.speculative.types.begin(),
        params_base.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
        });
    // Always verify both upper and lower KV bounds (even for draft-simple) so holey or
    // partially-filled draft caches are never persisted as valid paired snapshots.
    const bool pos_max_ok = is_eagle3
        ? (dft_pos_max + 1 == (llama_pos) n_tokens ||
           (n_tokens >= 2u && dft_pos_max + 2 == (llama_pos) n_tokens))
        : (dft_pos_max + 1 == (llama_pos) n_tokens);
    if (!pos_max_ok) {
        return false;
    }
    if (dft_n_swa_active == 0) {
        return dft_pos_min == 0;
    }
    // Active SWA draft (all-SWA or interleaved):
    // - With attention sinks, sink positions [0..dft_swa_sink-1] stay pinned so pos_min == 0.
    // - Without sinks, the active SWA window must cover [max(0, pos_max + 1 - dft_n_swa_active)..pos_max].
    if (dft_swa_sink > 0) {
        return dft_pos_min == 0;
    }
    const llama_pos max_allowed_pos_min = std::max<llama_pos>(0, (dft_pos_max + 1) - dft_n_swa_active);
    return dft_pos_min <= max_allowed_pos_min;
}

bool server_context_impl::is_checkpoint_usable(
        const common_prompt_checkpoint & cur,
        llama_pos                        pos_next,
        llama_pos                        pos_min_thold,
        bool                             allow_exact_tail) const {
    if (n_swa > 0 && n_swa_sink > 0) {
        return server_swa_sink_checkpoint_usable(cur.pos_min, cur.pos_max, pos_next, n_swa, n_swa_sink);
    }
    if (allow_exact_tail && n_swa == 0) {
        return cur.pos_min <= pos_min_thold && cur.pos_max < pos_next;
    }
    return cur.pos_min < pos_min_thold || cur.pos_min == 0;
}


// Compute the lossless all-SWA DFlash2 prompt-prefix skip plan for `slot` when active.
// Returns an empty plan (`!has_skip_gap()`) when `dflash_swa_skip` is disabled, multiple
// slots are active, the draft is not all-SWA DFlash non-A4, or the prompt fits in `dft_all_swa`.
server_dflash_swa_plan server_context_impl::compute_slot_dflash_swa_plan(const server_slot & slot) const {
    server_dflash_swa_plan plan;
    if (!runtime_cfg.dflash_swa_skip || dft_all_swa <= 0 || !dft_is_dflash_non_a4 ||
        !spec || !ctx_dft) {
        return plan;
    }
    int n_non_idle = 0;
    for (const auto & s : slots) {
        if (s.state != SLOT_STATE_IDLE) {
            ++n_non_idle;
        }
    }
    if (n_non_idle != 1 ||
        (slot.state != SLOT_STATE_PROCESSING_PROMPT && slot.state != SLOT_STATE_DONE_PROMPT) ||
        slot.task == nullptr ||
        slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
        slot.prompt.tokens.has_mtmd ||
        slot.task->tokens.has_mtmd ||
        (int32_t) slot.task->n_tokens() <= dft_all_swa) {
        return plan;
    }

    llama_pos earliest_query_pos = (llama_pos) slot.task->n_tokens();
    llama_pos extra_margin = 0;
    if (params_base.n_ctx_checkpoints > 0) {
        const int32_t batch_tgt  = (int32_t) llama_n_batch(ctx_tgt);
        const int32_t ubatch_tgt = (int32_t) llama_n_ubatch(ctx_tgt);
        const bool has_penultimate_ckpt =
            params_base.moe_experts.empty() || params_base.n_ctx_checkpoints > 1;
        const llama_pos tail_margin = (llama_pos) (batch_tgt + (has_penultimate_ckpt ? ubatch_tgt : 0));
        earliest_query_pos = std::max<llama_pos>(0, earliest_query_pos - tail_margin);
        extra_margin = 1;
        if (slot.task->params.cache_prompt &&
            slot.task->params.n_before_user > 0 &&
            (params_base.n_ctx_checkpoints > 1 || n_swa > 0)) {
            earliest_query_pos = std::min<llama_pos>(
                earliest_query_pos, (llama_pos) slot.task->params.n_before_user);
        }
    }
    return server_dflash_swa_make_plan(earliest_query_pos, dft_all_swa, dft_swa_sink, extra_margin);
}

// Compute how many prefix tokens of input_tokens can actually be reused from
// live RAM state (including rollback checkpoints) on hybrid/recurrent/SWA models.
size_t server_context_impl::effective_ram_prefix_tokens(
        const server_slot   & slot,
        const server_tokens & input_tokens,
        size_t                raw_lcp) const {
    if (raw_lcp == 0 || slot.prompt.tokens.empty()) {
        return 0u;
    }

    const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
    if (pos_min < 0) {
        return 0u;
    }

    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && n_swa == 0) {
        return raw_lcp;
    }

    const llama_pos pos_next      = slot.prompt.tokens.pos_next(raw_lcp);
    const llama_pos n_swa_local   = n_swa > n_swa_sink ? (n_swa - n_swa_sink) : n_swa;
    const llama_pos pos_min_thold = std::max<llama_pos>(0, pos_next - n_swa_local - 1);
    const llama_pos pos_max       = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

    const bool exact_recr_tail =
        n_swa == 0 &&
        pos_next == (llama_pos) raw_lcp &&
        (int64_t) raw_lcp == slot.prompt.n_tokens() &&
        raw_lcp < input_tokens.size() &&
        pos_min == pos_next - 1 &&
        pos_max == pos_next - 1;

    const bool need_ckpt_or_reset = server_swa_sink_needs_ckpt_or_reset(
        pos_min, pos_max, pos_next, n_swa, n_swa_sink);
    if (!need_ckpt_or_reset || exact_recr_tail) {
        return raw_lcp;
    }

    const bool allow_exact_tail = (n_swa == 0 && raw_lcp < input_tokens.size());
    const auto it = std::find_if(
        slot.prompt.checkpoints.rbegin(),
        slot.prompt.checkpoints.rend(),
        [&](const auto & cur) {
            return is_checkpoint_usable(cur, pos_next, pos_min_thold, allow_exact_tail);
        });
    if (it == slot.prompt.checkpoints.rend()) {
        return 0u;
    }

    const llama_pos ckpt_pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
    return std::min(slot.prompt.tokens.size_up_to_pos(ckpt_pos_next), (size_t) it->n_tokens);
}

bool server_context_impl::try_restore_kv_snapshot(server_slot & slot, const server_tokens & input_tokens) {
    const auto snap_state = inspect_kv_snapshot_state();
    const uint32_t min_tokens = snap_state.min_tokens;
    if (!snap_state.enabled) {
        slot.diag_kv_snap_restore_status = "skip_disabled";
        return false;
    }
    if (!snap_state.propagated || !snap_state.store) {
        slot.diag_kv_snap_restore_status = "skip_unattached";
        return false;
    }
    auto & snap_store = snap_state.store;
    if (!ctx_tgt || !slot.task) {
        slot.diag_kv_snap_restore_status = "skip_non_completion";
        return false;
    }
    if (slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        slot.diag_kv_snap_restore_status = "skip_non_completion";
        return false;
    }
    if (input_tokens.has_media()) {
        slot.diag_kv_snap_restore_status = "skip_media";
        return false;
    }
    if (n_swa != 0) {
        slot.diag_kv_snap_restore_status = "skip_swa";
        return false;
    }
    const llama_tokens raw_prompt = input_tokens.get_text_tokens();
    if (raw_prompt.size() != input_tokens.size()) {
        slot.diag_kv_snap_restore_status = "skip_media";
        return false;
    }
    const size_t n_stable_prefix = server_kv_snapshot_stable_prefix(vocab, input_tokens);
    const bool has_stable_prefix = n_stable_prefix >= k_kv_snapshot_stable_min_tokens;
    if (raw_prompt.size() < (has_stable_prefix ? k_kv_snapshot_stable_min_tokens : min_tokens)) {
        slot.diag_kv_snap_restore_status = "skip_below_min_tokens";
        return false;
    }

    const size_t raw_lcp = slot.task->params.cache_prompt
        ? (size_t) slot.prompt.tokens.get_common_prefix(input_tokens)
        : 0u;
    const size_t in_ram_prefix = effective_ram_prefix_tokens(slot, input_tokens, raw_lcp);
    if (in_ram_prefix + 1u >= raw_prompt.size()) {
        slot.diag_kv_snap_restore_status = "skip_ram_covered";
        return false;
    }

    const auto spec = build_kv_snapshot_spec();
    const std::string want_spec_hash = llama_kv_snapshot_store::compute_spec_hash(spec);
    const bool has_dft_ctx = (ctx_dft != nullptr);
    const auto dft_spec = has_dft_ctx ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
    const std::string want_dft_spec_hash = has_dft_ctx
        ? llama_kv_snapshot_store::compute_spec_hash(dft_spec)
        : std::string();
    auto entries = snap_store->list_entries();
    if (entries.empty()) {
        slot.diag_kv_snap_restore_status = "skip_no_entries";
        return false;
    }

    // Longest matching prefix first (bounded to <= max_entries, default 8).
    std::sort(entries.begin(), entries.end(),
        [](const llama_kv_snapshot_entry_info & a, const llama_kv_snapshot_entry_info & b) {
            if (a.n_tokens != b.n_tokens) {
                return a.n_tokens > b.n_tokens;
            }
            return a.last_used_epoch_ms > b.last_used_epoch_ms;
        });

    const bool require_dft = draft_requires_kv_snapshot(raw_prompt.size());
    const bool require_strict_prefix = server_kv_snapshot_requires_strict_prefix(
        ctx_tgt_seq_rm_type, require_dft, ctx_dft_seq_rm_type);

    bool saw_spec_mismatch   = false;
    bool saw_ram_covered     = false;
    bool saw_strict_prefix   = false;
    bool saw_draft_mismatch  = false;
    bool saw_key_miss        = false;

    for (const auto & e : entries) {
        if (e.spec_hash != want_spec_hash ||
            e.n_ctx     != spec.n_ctx ||
            e.type_k    != spec.type_k ||
            e.type_v    != spec.type_v) {
            saw_spec_mismatch = true;
            continue;
        }
        const bool stable_snapshot = has_stable_prefix && e.n_tokens == n_stable_prefix;
        if (e.n_tokens < (stable_snapshot ? k_kv_snapshot_stable_min_tokens : min_tokens)) {
            continue;
        }
        if (e.n_tokens <= in_ram_prefix) {
            saw_ram_covered = true;
            continue;
        }
        if (e.n_tokens > raw_prompt.size()) {
            continue;
        }
        const std::string cand_key = llama_kv_snapshot_store::compute_key(spec, raw_prompt.data(), e.n_tokens);
        if (cand_key != e.key) {
            saw_key_miss = true;
            continue;
        }
        if (require_strict_prefix && e.n_tokens == raw_prompt.size()) {
            saw_strict_prefix = true;
            continue;
        }

        const bool will_load_dft = server_kv_snapshot_allow_draft_restore_at_length(
                has_dft_ctx, ctx_dft_seq_rm_type, e.n_tokens, raw_prompt.size()) &&
            e.has_draft() &&
            e.dft_spec_hash == want_dft_spec_hash &&
            e.dft_n_ctx     == dft_spec.n_ctx &&
            e.dft_type_k    == dft_spec.type_k &&
            e.dft_type_v    == dft_spec.type_v;
        if (require_dft && !will_load_dft) {
            saw_draft_mismatch = true;
            continue;
        }

        // Before expanding paged KV or reallocating idle-evicted KV buffers for a
        // matched snapshot, shrink any excess MoE growth/fallback slabs above base
        // when live MemAvailable sits below the low-memory floor plus restore headroom.
        // Strictly shrink-only: preserves MoE base windows/chunks, never triggers
        // Tier-2 Flash KV offload, and is a no-op on non-MoE / resident non-paged KV.
        const uint64_t restore_bytes = kv_snap_sat_add_u64(
            e.size_bytes, will_load_dft ? e.dft_size_bytes : 0ULL);
        const llama_memory_t tgt_mem = llama_get_memory(ctx_tgt);
        const auto tgt_pstats = llama_context_get_pressure_stats(ctx_tgt);
        const bool kv_streaming = (tgt_pstats.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING);
        const bool tgt_evicted = (tgt_mem != nullptr && llama_memory_is_evicted(tgt_mem)) ||
            (tgt_pstats.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT);
        const llama_memory_t dft_mem = has_dft_ctx ? llama_get_memory(ctx_dft.get()) : nullptr;
        const bool dft_evicted = has_dft_ctx && (
            (dft_mem != nullptr && llama_memory_is_evicted(dft_mem)) ||
            (llama_context_get_pressure_stats(ctx_dft.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT));
        const bool kv_needs_alloc = params_base.kv_paged || tgt_evicted || dft_evicted;
        const int32_t reclaim_low_mb = server_kv_snapshot_resolve_restore_reclaim_low_mb(
            restore_bytes, kv_needs_alloc, kv_streaming);
        if (reclaim_low_mb > 0) {
            const size_t moe_freed = llama_moe_reclaim_growth(ctx_tgt, reclaim_low_mb);
            if (moe_freed > 0) {
                const std::string reclaim_line = string_format(
                    "[kv-snapshot] pre-restore reclaimed %.2f MiB of MoE growth "
                    "(restore=%.2f MiB, low_mb=%d, paged=%d, evicted=%d)",
                    (double) moe_freed / (1024.0 * 1024.0),
                    (double) restore_bytes / (1024.0 * 1024.0),
                    (int) reclaim_low_mb,
                    params_base.kv_paged ? 1 : 0,
                    (tgt_evicted || dft_evicted) ? 1 : 0);
                LOG_INF("%s\n", reclaim_line.c_str());
                emit_kv_diag_log(reclaim_line);
            }
        }

        if (!ensure_kv_resident_for_server("kv_snapshot_restore")) {
            slot.diag_kv_snap_restore_status = "failed_evicted";
            slot.diag_slot_reset_forced      = true;
            slot.diag_slot_reset_reason      = "kv_evicted_no_snapshot";
            return false;
        }

        const uint64_t corrupt_before = snap_store->stats().corrupt_removed;
        const int64_t t0 = ggml_time_us();
        std::vector<llama_token> loaded_tokens;
        bool dft_restored = false;
        // The store checks the exact target and draft token IDs before loading KV.
        if (snap_store->load_session_snapshot(
                ctx_tgt, slot.id, e.key, spec, &loaded_tokens, raw_prompt.data(), e.n_tokens,
                will_load_dft ? ctx_dft.get() : nullptr,
                will_load_dft ? &dft_spec : nullptr,
                require_dft,
                &dft_restored)) {
            slot.spec_suspended = has_dft_ctx && !dft_is_dspine && !dft_restored;
            if (slot.spec_suspended) {
                if (slots.size() == 1) {
                    llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
                } else {
                    common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
                }
            }
            if (this->spec) {
                common_speculative_begin(this->spec.get(), slot.id, {});
            }
            slot.prompt.tokens.clear();
            slot.prompt.checkpoints.clear();
            slot.spec_ckpt.clear();
            slot.prompt.tokens.insert(loaded_tokens);
            const double load_ms              = (ggml_time_us() - t0) / 1000.0;
            slot.diag_disk_snapshot_restored  = true;
            slot.diag_snapshot_restore_ms     = load_ms;
            slot.diag_kv_snap_restore_status  = "hit";
            slot.diag_kv_snap_restored_tokens = (int32_t) loaded_tokens.size();
            const std::string log_line = string_format(
                "[kv-snapshot] HIT restored %zu tokens in %.1f ms (key=%.12s, draft=%d)",
                loaded_tokens.size(), load_ms, e.key.c_str(), dft_restored ? 1 : 0);
            LOG_INF("%s\n", log_line.c_str());
            emit_kv_diag_log(log_line);
            return true;
        }

        const double fail_ms = (ggml_time_us() - t0) / 1000.0;
        const uint64_t corrupt_after = snap_store->stats().corrupt_removed;
        slot.diag_snapshot_restore_ms    = fail_ms;
        slot.diag_kv_snap_restore_status = "failed_invalidated";
        slot.diag_kv_snap_invalidation   = (corrupt_after > corrupt_before)
            ? "restore_corrupt_cleared"
            : "restore_failed_cleared";
        slot.diag_slot_reset_forced      = true;
        slot.diag_slot_reset_reason      = "restore_failed";
        const std::string fail_line = string_format(
            "[kv-snapshot] RESTORE FAILED key=%.12s in %.1f ms (invalidation=%s)",
            e.key.c_str(), fail_ms, slot.diag_kv_snap_invalidation.c_str());
        LOG_WRN("%s\n", fail_line.c_str());
        emit_kv_diag_log(fail_line);

        // Failed restore: leave slot + context cleanly empty for normal prefill.
        if (slots.size() == 1) {
            llama_memory_clear(llama_get_memory(ctx_tgt), true);
        } else {
            common_context_seq_rm(ctx_tgt, slot.id, -1, -1);
        }
        if (ctx_dft) {
            if (slots.size() == 1) {
                llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
            } else {
                common_context_seq_rm(ctx_dft.get(), slot.id, -1, -1);
            }
        }
        if (this->spec) {
            common_speculative_begin(this->spec.get(), slot.id, {});
        }
        slot.prompt.tokens.clear();
        slot.prompt.checkpoints.clear();
        slot.spec_ckpt.clear();
        return false;
    }

    if (saw_draft_mismatch) {
        slot.diag_kv_snap_restore_status = "skip_draft_mismatch";
    } else if (saw_strict_prefix) {
        slot.diag_kv_snap_restore_status = "skip_strict_prefix";
    } else if (saw_key_miss) {
        slot.diag_kv_snap_restore_status = "miss";
    } else if (saw_ram_covered) {
        slot.diag_kv_snap_restore_status = "skip_ram_covered";
    } else if (saw_spec_mismatch) {
        slot.diag_kv_snap_restore_status = "skip_spec_mismatch";
    } else {
        slot.diag_kv_snap_restore_status = "miss";
    }
    return false;
}

void server_context_impl::try_create_post_prefill_checkpoint(server_slot & slot) {
    if (params_base.n_ctx_checkpoints <= 0 || !ctx_tgt || !slot.task) {
        return;
    }
    if (slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
        !slot.task->params.cache_prompt ||
        slot.prompt.tokens.has_media()) {
        return;
    }
    const bool needs_ckpt =
        n_swa == 0 &&
        (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
         ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS);
    if (!needs_ckpt) {
        return;
    }
    const bool streaming_ultra_long =
        llama_n_ctx(ctx_tgt) > 131072u ||
        llama_context_get_pressure_stats(ctx_tgt).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING;
    if (streaming_ultra_long) {
        return;
    }

    const auto memory  = llama_get_memory(ctx_tgt);
    const auto pos_min = llama_memory_seq_pos_min(memory, slot.id);
    const auto pos_max = llama_memory_seq_pos_max(memory, slot.id);
    if (pos_min < 0 || pos_max + 1 != slot.prompt.tokens.pos_next()) {
        return;
    }
    if (!slot.prompt.checkpoints.empty() &&
        slot.prompt.n_tokens() <= slot.prompt.checkpoints.back().n_tokens) {
        return;
    }
    // If we already placed a pre-<think> checkpoint right before the trailing
    // generation thinking tag (for templates that strip <think> from history),
    // keep it instead of overwriting or evicting earlier checkpoints for 1-4 tokens.
    if (slot.task->params.n_before_gen_think > 0 &&
        !slot.prompt.checkpoints.empty() &&
        slot.prompt.checkpoints.back().n_tokens == slot.task->params.n_before_gen_think) {
        return;
    }

    const int64_t t0 = ggml_time_us();
    create_checkpoint(slot, /*n_tokens_cur=*/ 0, pos_min, pos_max);
    const int64_t ckpt_us = ggml_time_us() - t0;
    if (slot.t_start_generation > 0 && ckpt_us > 0) {
        slot.t_start_generation += ckpt_us;
    }
}

// The last user boundary advances on every chat turn. Both that boundary
// and the full prompt must observe the same resave interval. Check the
// actual store: a slot can change conversations, inherit a parent's prompt,
// or outlive a cleared/evicted entry. Only hash lengths inside the interval.
bool server_context_impl::has_recent_kv_snapshot_prefix(
        const llama_kv_snapshot_store & store,
        const llama_kv_snapshot_context_spec & spec,
        const llama_kv_snapshot_context_spec * required_draft,
        const llama_tokens & prompt, size_t n_tokens, uint32_t min_tokens) const {
    const size_t resave_delta = server_kv_snapshot_resolve_resave_delta(
        n_tokens, (size_t) k_kv_snapshot_min_new_tokens_resave);
    const auto spec_hash = llama_kv_snapshot_store::compute_spec_hash(spec);
    for (const auto & e : store.list_entries()) {
        if (e.spec_hash != spec_hash || e.n_tokens < min_tokens || e.n_tokens >= n_tokens ||
            e.n_tokens > prompt.size() ||
            n_tokens - e.n_tokens >= resave_delta) {
            continue;
        }
        if (llama_kv_snapshot_store::compute_key(spec, prompt.data(), e.n_tokens) == e.key &&
            store.has_snapshot(e.key, spec, required_draft, required_draft != nullptr)) {
            return true;
        }
    }
    return false;
}

void server_context_impl::try_save_kv_snapshot_prefix(server_slot & slot, int32_t n_prefix) {
    slot.kv_snapshot_prefix_pending = false;
    uint32_t min_tokens = k_llama_kv_snapshot_default_min_tokens;
    auto snap_store = acquire_active_kv_snapshot_store(&min_tokens);
    if (!snap_store || !ctx_tgt || !slot.task || n_prefix <= 0) {
        return;
    }
    const bool stable_snapshot = (uint32_t) n_prefix >= k_kv_snapshot_stable_min_tokens &&
        n_prefix == server_kv_snapshot_stable_prefix(vocab, slot.task->tokens);
    if (slot.task->type != SERVER_TASK_TYPE_COMPLETION ||
        slot.task->tokens.has_media() || slot.prompt.tokens.has_media() ||
        n_swa != 0 ||
        (uint32_t) n_prefix < (stable_snapshot ? k_kv_snapshot_stable_min_tokens : min_tokens)) {
        return;
    }
    const llama_tokens raw_prompt = slot.prompt.tokens.get_text_tokens();
    if (raw_prompt.size() != slot.prompt.tokens.size() ||
        raw_prompt.size() < (size_t) n_prefix ||
        slot.prompt.tokens.get_common_prefix(slot.task->tokens) < (size_t) n_prefix) {
        return;
    }
    const auto spec = build_kv_snapshot_spec();
    if (kv_snapshot_weights_drifted.load(std::memory_order_acquire)) {
        return; // building the spec just detected changed weight files
    }
    const bool require_dft = draft_requires_kv_snapshot((size_t) n_prefix);
    const bool save_dft    = draft_state_ready_for_snapshot(slot, (size_t) n_prefix);
    if (require_dft && !save_dft) {
        return;
    }
    const auto dft_spec = save_dft ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
    const std::string key = llama_kv_snapshot_store::compute_key(spec, raw_prompt.data(), (size_t) n_prefix);
    if (snap_store->has_snapshot(key, spec, save_dft ? &dft_spec : nullptr, require_dft) ||
        (!stable_snapshot &&
         has_recent_kv_snapshot_prefix(*snap_store, spec, require_dft ? &dft_spec : nullptr,
                                       raw_prompt, (size_t) n_prefix, min_tokens))) {
        return;
    }

    const auto store_stats = snap_store->stats();
    const uint64_t est_min_bytes = kv_snap_estimate_total_save_min_bytes(
        ctx_tgt,
        save_dft ? ctx_dft.get() : nullptr,
        slot.id,
        (size_t) n_prefix,
        spec,
        save_dft ? &dft_spec : nullptr,
        /*allow_dft_kv_payload=*/ (dft_n_swa_active == 0 && dft_ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT));
    if (store_stats.max_entries == 0 || store_stats.max_bytes == 0 || est_min_bytes > store_stats.max_bytes) {
        if (slot.diag_kv_snap_save_status != "saved_prefix") {
            slot.diag_kv_snap_save_status = "skip_over_budget";
        }
        const std::string skip_line = string_format(
            "[kv-snapshot] SKIP prefix over budget %d tokens (min_est=%" PRIu64 " bytes, budget=%" PRIu64 " bytes, max_entries=%zu)",
            n_prefix,
            est_min_bytes, store_stats.max_bytes,
            store_stats.max_entries);
        LOG_INF("%s\n", skip_line.c_str());
        emit_kv_diag_log(skip_line);
        return;
    }

    const int64_t t0 = ggml_time_us();
    std::string saved_key;
    uint64_t saved_bytes = 0;
    uint64_t saved_dft_bytes = 0;
    const bool ok = snap_store->save_session_snapshot(
        ctx_tgt, slot.id, raw_prompt.data(), (size_t) n_prefix, spec, &saved_key, &saved_bytes,
        save_dft ? ctx_dft.get() : nullptr,
        save_dft ? &dft_spec : nullptr,
        &saved_dft_bytes);
    const int64_t save_us = ggml_time_us() - t0;
    if (ok) {
        slot.diag_kv_snap_save_status  = "saved_prefix";
        slot.diag_kv_snap_saved_tokens = n_prefix;
        slot.diag_snapshot_save_ms    += save_us / 1000.0;
        const std::string log_line = string_format(
            "[kv-snapshot] SAVED prefix %d tokens (%.2f MiB, draft %.2f MiB in %.1f ms, key=%.12s)",
            n_prefix,
            (double) saved_bytes / (1024.0 * 1024.0),
            (double) saved_dft_bytes / (1024.0 * 1024.0),
            save_us / 1000.0,
            saved_key.c_str());
        LOG_INF("%s\n", log_line.c_str());
        emit_kv_diag_log(log_line);
    }
}

void server_context_impl::try_save_kv_snapshot_after_prefill(server_slot & slot) {
    const auto snap_state = inspect_kv_snapshot_state();
    const uint32_t min_tokens = snap_state.min_tokens;
    const bool already_saved_prefix = (slot.diag_kv_snap_save_status == "saved_prefix");
    auto set_skip = [&](const char * reason) {
        if (!already_saved_prefix) {
            slot.diag_kv_snap_save_status = reason;
        }
    };
    if (!snap_state.enabled) {
        set_skip("skip_disabled");
        return;
    }
    if (!snap_state.propagated || !snap_state.store) {
        set_skip("skip_unattached");
        return;
    }
    auto & snap_store = snap_state.store;
    if (!ctx_tgt || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        set_skip("skip_non_completion");
        return;
    }
    if (slot.task->tokens.has_media() || slot.prompt.tokens.has_media()) {
        set_skip("skip_media");
        return;
    }
    if (n_swa != 0) {
        set_skip("skip_swa");
        return;
    }
    const llama_tokens raw_prompt = slot.prompt.tokens.get_text_tokens();
    if (raw_prompt.size() != slot.prompt.tokens.size()) {
        set_skip("skip_media");
        return;
    }
    if (raw_prompt.size() < min_tokens) {
        set_skip("skip_below_min_tokens");
        return;
    }
    const auto spec = build_kv_snapshot_spec();
    if (kv_snapshot_weights_drifted.load(std::memory_order_acquire)) {
        set_skip("skip_weights_changed"); // building the spec just detected changed weight files
        return;
    }
    const bool require_dft = draft_requires_kv_snapshot(raw_prompt.size());
    const bool save_dft    = draft_state_ready_for_snapshot(slot, raw_prompt.size());
    if (require_dft && !save_dft) {
        set_skip("skip_draft_not_ready");
        return;
    }
    const auto dft_spec = save_dft ? build_kv_snapshot_draft_spec() : llama_kv_snapshot_context_spec{};
    const std::string key = llama_kv_snapshot_store::compute_key(spec, raw_prompt.data(), raw_prompt.size());
    if (snap_store->has_snapshot(key, spec, save_dft ? &dft_spec : nullptr, require_dft)) {
        set_skip("already_present");
        return;
    }
    if (has_recent_kv_snapshot_prefix(*snap_store, spec, require_dft ? &dft_spec : nullptr,
                                      raw_prompt, raw_prompt.size(), min_tokens)) {
        set_skip("skip_resave_delta");
        return;
    }

    const auto store_stats = snap_store->stats();
    const uint64_t est_min_bytes = kv_snap_estimate_total_save_min_bytes(
        ctx_tgt,
        save_dft ? ctx_dft.get() : nullptr,
        slot.id,
        raw_prompt.size(),
        spec,
        save_dft ? &dft_spec : nullptr,
        /*allow_dft_kv_payload=*/ (dft_n_swa_active == 0 && dft_ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT));
    if (store_stats.max_entries == 0 || store_stats.max_bytes == 0 || est_min_bytes > store_stats.max_bytes) {
        set_skip("skip_over_budget");
        const std::string skip_line = string_format(
            "[kv-snapshot] SKIP over budget %zu tokens (min_est=%" PRIu64 " bytes, budget=%" PRIu64 " bytes, max_entries=%zu)",
            raw_prompt.size(),
            est_min_bytes, store_stats.max_bytes,
            store_stats.max_entries);
        LOG_INF("%s\n", skip_line.c_str());
        emit_kv_diag_log(skip_line);
        return;
    }

    const int64_t t0 = ggml_time_us();
    std::string saved_key;
    uint64_t saved_bytes = 0;
    uint64_t saved_dft_bytes = 0;
    const bool ok = snap_store->save_session_snapshot(
        ctx_tgt, slot.id, raw_prompt.data(), raw_prompt.size(), spec, &saved_key, &saved_bytes,
        save_dft ? ctx_dft.get() : nullptr,
        save_dft ? &dft_spec : nullptr,
        &saved_dft_bytes);
    const int64_t save_us = ggml_time_us() - t0;
    if (slot.t_start_generation > 0 && save_us > 0) {
        slot.t_start_generation += save_us;
    }
    if (ok) {
        slot.diag_kv_snap_save_status  = "saved";
        slot.diag_kv_snap_saved_tokens = (int32_t) raw_prompt.size();
        slot.diag_snapshot_save_ms    += save_us / 1000.0;
        const std::string log_line = string_format(
            "[kv-snapshot] SAVED %zu tokens (%.2f MiB, draft %.2f MiB in %.1f ms, key=%.12s)",
            raw_prompt.size(),
            (double) saved_bytes / (1024.0 * 1024.0),
            (double) saved_dft_bytes / (1024.0 * 1024.0),
            save_us / 1000.0,
            saved_key.c_str());
        LOG_INF("%s\n", log_line.c_str());
        emit_kv_diag_log(log_line);
    } else {
        if (!already_saved_prefix) {
            slot.diag_kv_snap_save_status = "failed";
        }
        slot.diag_snapshot_save_ms   += save_us / 1000.0;
        const std::string fail_line = string_format(
            "[kv-snapshot] SAVE FAILED %zu tokens in %.1f ms (key=%.12s)",
            raw_prompt.size(), save_us / 1000.0, key.c_str());
        LOG_WRN("%s\n", fail_line.c_str());
        emit_kv_diag_log(fail_line);
    }
}

bool server_context_impl::are_all_slots_idle() const {
    for (const auto & slot : slots) {
        if (slot.is_processing()) {
            return false;
        }
    }
    return true;
}

void server_context_impl::maybe_trim_kv_memory() {
    if (!kv_trim_pending) {
        return;
    }
    kv_trim_pending = false;

    // llama_memory_trim() is an O(1) no-op when paged KV is disabled,
    // preserves all live cells via order-preserving compaction, and
    // reclaims free physical pages back to the backend/OS.
    size_t freed_tgt = 0;
    if (ctx_tgt) {
        freed_tgt = llama_memory_trim(llama_get_memory(ctx_tgt));
    }
    size_t freed_dft = 0;
    if (ctx_dft) {
        freed_dft = llama_memory_trim(llama_get_memory(ctx_dft.get()));
    }
    if (freed_tgt > 0 || freed_dft > 0) {
        SRV_INF("paged KV idle trim reclaimed %.2f MiB (target: %.2f MiB, draft: %.2f MiB)\n",
                (double) (freed_tgt + freed_dft) / (1024.0 * 1024.0),
                (double) freed_tgt / (1024.0 * 1024.0),
                (double) freed_dft / (1024.0 * 1024.0));
    }
}

// Clear cached slot prompts/checkpoints after an unrecoverable idle-evict
// restore failure (or unexpected eviction) so active/next turns re-prefill
// cleanly from pos 0 instead of hitting pos_min == -1.
void server_context_impl::invalidate_all_slots_kv(const char * reason, bool clear_tgt, bool clear_dft) {
    SRV_WRN("%s: %s — clearing cached slot prompts and checkpoints for clean re-prefill\n",
            __func__, reason);
    if (clear_tgt && ctx_tgt) {
        if (llama_memory_t mem = llama_get_memory(ctx_tgt)) {
            llama_memory_clear(mem, false);
        }
        // Flush any stale IDLE_EVICT metadata & backing file now that clear_gen incremented.
        (void) llama_context_kv_ensure_resident(ctx_tgt);
    }
    if (clear_dft && ctx_dft) {
        if (llama_memory_t mem = llama_get_memory(ctx_dft.get())) {
            llama_memory_clear(mem, false);
        }
        (void) llama_context_kv_ensure_resident(ctx_dft.get());
    }
    for (auto & s : slots) {
        if (clear_tgt) {
            if (s.spec) {
                common_speculative_begin(s.spec, s.id, {});
            }
            s.prompt.tokens.clear();
            s.prompt.checkpoints.clear();
            s.spec_ckpt.clear();
            s.n_prompt_tokens_cache = 0;
            s.diag_kv_evicted_before_start = true;
            if (s.state == SLOT_STATE_PROCESSING_PROMPT) {
                s.n_prompt_tokens_processed = 0;
            } else if (s.state == SLOT_STATE_GENERATING) {
                send_error(s, "KV cache lost after failed idle restore", ERROR_TYPE_SERVER);
                s.release();
            }
        } else if (clear_dft) {
            if (s.spec) {
                common_speculative_begin(s.spec, s.id, {});
            }
            for (auto & ckpt : s.prompt.checkpoints) {
                ckpt.clear_dft();
            }
            s.spec_ckpt.clear_dft();
        }
    }
}

// Ensure target and draft KV/recurrent buffers are resident when resuming
// from LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT (leaving STREAMING mode untouched).
// Returns true if memory is intact/resident; returns false if restore failed
// (after gracefully invalidating affected slots so callers never abort).
bool server_context_impl::ensure_kv_resident_for_server(const char * caller) {
    bool ok = true;

    auto ensure_one = [&](llama_context * ctx, const char * label, bool is_tgt) {
        if (!ctx) {
            return;
        }
        llama_memory_t mem = llama_get_memory(ctx);
        if (!mem) {
            return;
        }
        const bool was_evicted = llama_memory_is_evicted(mem);
        const auto pstats      = llama_context_get_pressure_stats(ctx);
        const bool was_idle    = (pstats.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT);
        if (!was_evicted && !was_idle) {
            return;
        }
        if (!llama_context_kv_ensure_resident(ctx)) {
            SRV_WRN("%s: failed to restore %s KV from IDLE_EVICT\n", caller, label);
            invalidate_all_slots_kv(
                    is_tgt ? "target IDLE_EVICT restore failed" : "draft IDLE_EVICT restore failed",
                    is_tgt, is_tgt ? (ctx_dft != nullptr) : true);
            ok = false;
            return;
        }
        if (llama_memory_is_evicted(mem)) {
            bool any_cached = false;
            for (const auto & s : slots) {
                if (s.prompt.n_tokens() > 0 || !s.prompt.checkpoints.empty()) {
                    any_cached = true;
                    break;
                }
            }
            if (any_cached) {
                SRV_WRN("%s: %s memory remains evicted without a restorable snapshot\n", caller, label);
                invalidate_all_slots_kv(
                        is_tgt ? "target KV evicted without snapshot" : "draft KV evicted without snapshot",
                        is_tgt, is_tgt ? (ctx_dft != nullptr) : true);
                ok = false;
            }
        }
    };

    ensure_one(ctx_tgt,       "target", true);
    ensure_one(ctx_dft.get(), "draft",  false);
    return ok;
}

void server_context_impl::slot_save_and_clear(server_slot & slot) {
    if (slot.prompt.n_tokens() == 0) {
        return;
    }
    if (slot.prompt_cacheable) {
        if (!ensure_kv_resident_for_server("slot_save_and_clear") || slot.prompt.n_tokens() == 0) {
            return;
        }
        SLT_INF(slot, "%s", "saving idle slot to prompt cache\n");
        SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
        slot.prompt_save(*prompt_cache);
        prompt_cache->update();
    }
    slot.prompt_clear(false);
    kv_trim_pending = true;
}

// n_tokens_cur: the number of tokens added to the batch for the current slot
bool server_context_impl::create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
    if (slot.skip_ram_checkpoints || params_base.n_ctx_checkpoints <= 0) {
        return false;
    }
    while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
        // make room for the new checkpoint, if needed
        const auto & cur = slot.prompt.checkpoints.front();

        SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

        slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
    }

    const bool dft_aligned = ctx_dft &&
        llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), slot.id) == pos_max;
    // This cache is optional. Check the combined target and aligned draft
    // before allocating either, and never expose a partially saved entry.
    auto skip = [&]() {
        slot.skip_ram_checkpoints = true;
        slot.prompt.checkpoints.clear();
        return false;
    };
    try {
        const size_t budget = checkpoint_budget_cb ? checkpoint_budget_cb() : SIZE_MAX;
        common_prompt_checkpoint next{};
        next.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);
        if (!next.try_save_prompt(ctx_tgt, dft_aligned ? ctx_dft.get() : nullptr, slot.id, budget)) {
            SLT_WRN(slot, "skipping optional RAM checkpoint (budget=%zu bytes or incomplete state)\n", budget);
            return skip();
        }
        slot.prompt.checkpoints.emplace_back(std::move(next));
    } catch (const std::bad_alloc &) {
        SLT_WRN(slot, "%s", "skipping optional RAM checkpoint after allocation failure\n");
        return skip();
    }

    const auto & cur = slot.prompt.checkpoints.back();
    SLT_INF(slot,
            "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
            (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
            cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    return true;
}
