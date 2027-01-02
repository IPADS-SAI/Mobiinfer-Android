#pragma once

//
// Disk-backed LRU Session KV Snapshot Store
//
// Persists serialized llama_context sequence KV/recurrent/QSA-indexer states
// under a canonical root directory with:
//   - Collision-free SHA-256 cache keys over (model fingerprint, n_ctx, type_k,
//     type_v, format/state versions, prompt prefix tokens) so mismatched models,
//     quants, n_ctx, or KV types can never load stale snapshots.
//   - Strict LRU byte budget (default 2.5 GiB) and entry cap (default 8).
//   - Crash-safe atomic .tmp + rename() writes for both snapshot payloads and
//     the SHA-256-checksummed binary metadata index, plus orphan .tmp and
//     untracked snapshot cleanup on open.
//   - Strict path safety: canonical root containment, filename allow-list,
//     symlink rejection, and exception-free std::error_code filesystem calls.
//   - Full compatibility with Qwen4 Hybrid (Full-Attn + GDN + QSA Indexer-K,
//     both resident and flash-streaming KV) via llama_state_seq_{save,load}_file.
//

#include "ggml.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr uint64_t k_llama_kv_snapshot_default_max_bytes   = 2560ULL * 1024ULL * 1024ULL; // 2.5 GiB default
static constexpr size_t   k_llama_kv_snapshot_default_max_entries = 8;
static constexpr uint32_t k_llama_kv_snapshot_default_min_tokens  = 4096;

struct llama_kv_snapshot_store_config {
    std::string snapshot_dir;
    uint64_t    max_bytes   = k_llama_kv_snapshot_default_max_bytes;
    size_t      max_entries = k_llama_kv_snapshot_default_max_entries;
};

struct llama_kv_snapshot_context_spec {
    std::string model_fingerprint; // Caller model ID/hash/size/mtime or make_spec() derived digest
    uint32_t    n_ctx      = 0;
    ggml_type   type_k     = GGML_TYPE_F16;
    ggml_type   type_v     = GGML_TYPE_F16;
    uint32_t    format_ver = 1;
};

// Host captures, including the state_seq_get_data memory magic and sequence ID.
struct llama_kv_snapshot_capture {
    std::vector<uint8_t> target, draft;
};

struct llama_kv_snapshot_entry_info {
    std::string key;
    std::string spec_hash;
    uint32_t    n_ctx              = 0;
    ggml_type   type_k             = GGML_TYPE_F16;
    ggml_type   type_v             = GGML_TYPE_F16;
    uint32_t    n_tokens           = 0;
    uint64_t    size_bytes         = 0;
    std::string dft_spec_hash;
    uint32_t    dft_n_ctx          = 0;
    ggml_type   dft_type_k         = GGML_TYPE_F16;
    ggml_type   dft_type_v         = GGML_TYPE_F16;
    uint64_t    dft_size_bytes     = 0;
    uint64_t    created_epoch_ms   = 0;
    uint64_t    last_used_epoch_ms = 0;

    bool has_draft() const {
        return dft_size_bytes > 0 && !dft_spec_hash.empty();
    }

    uint64_t total_size_bytes() const {
        return size_bytes + dft_size_bytes;
    }
};

struct llama_kv_snapshot_stats {
    uint64_t total_bytes     = 0;
    uint64_t max_bytes       = 0;
    size_t   entry_count     = 0;
    size_t   max_entries     = 0;
    uint64_t hits            = 0;
    uint64_t misses          = 0;
    uint64_t saves           = 0;
    uint64_t evictions       = 0;
    uint64_t corrupt_removed = 0;
};

class LLAMA_API llama_kv_snapshot_store {
public:
    explicit llama_kv_snapshot_store(const llama_kv_snapshot_store_config & cfg);
    ~llama_kv_snapshot_store() = default;

    llama_kv_snapshot_store(const llama_kv_snapshot_store &) = delete;
    llama_kv_snapshot_store & operator=(const llama_kv_snapshot_store &) = delete;

    // True iff snapshot_dir was validated/canonicalized and the store is ready.
    bool is_open() const;

    // Derive a strict compatibility spec from a live llama_context + caller model_id
    // and KV cache types. Incorporates model descriptor, layer/head/embedding dimensions,
    // parameter count, model size, n_ctx, RoPE parameters, and KV types.
    static llama_kv_snapshot_context_spec make_spec(
            const llama_context * ctx,
            const std::string   & model_id,
            ggml_type             type_k,
            ggml_type             type_v);

    // Opt-in stricter spec: effective memory types, batching, SWA and recurrent execution config.
    static llama_kv_snapshot_context_spec make_runtime_spec(
            const llama_context * ctx, const std::string & model_id, ggml_type type_k, ggml_type type_v);

    // Compute a 64-hex-char SHA-256 digest of the context compatibility spec.
    static std::string compute_spec_hash(const llama_kv_snapshot_context_spec & spec);

    // Compute a deterministic 64-hex-char SHA-256 snapshot key over spec + prompt prefix tokens.
    static std::string compute_key(
            const llama_kv_snapshot_context_spec & spec,
            const llama_token                    * tokens,
            size_t                                 n_tokens);

    // Check whether a valid, spec-matching snapshot currently exists for `key`.
    // When `require_draft` is true, also requires a valid, spec-matching draft sidecar.
    bool has_snapshot(
            const std::string                    & key,
            const llama_kv_snapshot_context_spec & spec,
            const llama_kv_snapshot_context_spec * dft_spec      = nullptr,
            bool                                   require_draft = false) const;

    // Atomically serialize sequence `seq_id` from `ctx` (and optionally its paired
    // draft context `ctx_dft` as a `.dft.bin` sidecar) into the LRU store under the
    // deterministic key for `(spec, tokens[0..n_tokens))`. Evicts oldest LRU entries as
    // needed to stay strictly within `max_bytes` (counting target + draft bytes) and
    // `max_entries`. Returns false if the store is closed, inputs are invalid, the
    // snapshot exceeds max_bytes, or serialization/IO fails (leaving existing entries intact).
    bool save_session_snapshot(
            llama_context                        * ctx,
            llama_seq_id                           seq_id,
            const llama_token                    * tokens,
            size_t                                 n_tokens,
            const llama_kv_snapshot_context_spec & spec,
            std::string                          * out_key       = nullptr,
            uint64_t                             * out_bytes     = nullptr,
            llama_context                        * ctx_dft       = nullptr,
            const llama_kv_snapshot_context_spec * dft_spec      = nullptr,
            uint64_t                             * out_dft_bytes = nullptr);

    // Persist immutable state_seq_get_data() captures without touching live contexts.
    // Caller guarantees tokens/spec describe the captures (flags=0, sequence 0).
    bool save_captured_snapshot(
            const std::vector<uint8_t> & state, const std::vector<llama_token> & tokens,
            const llama_kv_snapshot_context_spec & spec,
            const std::vector<uint8_t> & draft = {},
            const llama_kv_snapshot_context_spec * dft_spec = nullptr);

    // Validate compatibility spec, path containment, file integrity, and load sequence
    // `seq_id` into `ctx` (and optionally `ctx_dft` when a matching `.dft.bin` sidecar
    // exists). On success, updates LRU last_used timestamp, populates `out_tokens` (if
    // non-null), sets `out_dft_restored` (if non-null), and returns true.
    // When `require_draft` is true and `ctx_dft`/`dft_spec` are provided, a missing or
    // spec-mismatched draft sidecar is rejected cleanly as a miss without mutating `ctx`.
    // If `expected_tokens` is non-null, verifies exact token-for-token equality with the
    // snapshot header before succeeding.
    // Corrupt/truncated/mismatched files are rejected cleanly (and corrupt files removed
    // from disk/index) without leaving partial sequence state in `ctx` or `ctx_dft`.
    // With out_capture, read each validated file once and restore from those bytes.
    // Outputs are published only after successful restoration; empty on failure.
    bool load_session_snapshot(
            llama_context                        * ctx,
            llama_seq_id                           seq_id,
            const std::string                    & key,
            const llama_kv_snapshot_context_spec & spec,
            std::vector<llama_token>             * out_tokens        = nullptr,
            const llama_token                    * expected_tokens   = nullptr,
            size_t                                 expected_n_tokens = 0,
            llama_context                        * ctx_dft           = nullptr,
            const llama_kv_snapshot_context_spec * dft_spec          = nullptr,
            bool                                   require_draft     = false,
            bool                                 * out_dft_restored  = nullptr,
            llama_kv_snapshot_capture            * out_capture       = nullptr);

    // Remove a single snapshot by key. Returns true if an entry existed and was removed.
    bool remove_snapshot(const std::string & key);

    // Evict oldest LRU entries until total_bytes <= target_max_bytes and
    // entry_count <= target_max_entries. Passing defaults uses the configured limits.
    // Returns the number of evicted entries.
    size_t evict_to_budget(
            uint64_t target_max_bytes   = (std::numeric_limits<uint64_t>::max)(),
            size_t   target_max_entries = (std::numeric_limits<size_t>::max)());

    // Delete all tracked snapshots and persist an empty index.
    void clear_all();

    // Return a point-in-time snapshot of store usage and counters.
    llama_kv_snapshot_stats stats() const;

    // Return metadata for all tracked entries sorted MRU-first.
    std::vector<llama_kv_snapshot_entry_info> list_entries() const;

private:
    bool save_snapshot_impl(
            llama_context * ctx, llama_seq_id seq_id, const llama_token * tokens, size_t n_tokens,
            const llama_kv_snapshot_context_spec & spec, std::string * out_key, uint64_t * out_bytes,
            llama_context * ctx_dft, const llama_kv_snapshot_context_spec * dft_spec, uint64_t * out_dft_bytes,
            const std::vector<uint8_t> * state = nullptr, const std::vector<uint8_t> * draft = nullptr);

    struct entry_record {
        std::string key;
        std::string spec_hash;
        uint32_t    n_ctx              = 0;
        ggml_type   type_k             = GGML_TYPE_F16;
        ggml_type   type_v             = GGML_TYPE_F16;
        uint32_t    n_tokens           = 0;
        uint64_t    size_bytes         = 0;
        std::string dft_spec_hash;
        uint32_t    dft_n_ctx          = 0;
        ggml_type   dft_type_k         = GGML_TYPE_F16;
        ggml_type   dft_type_v         = GGML_TYPE_F16;
        uint64_t    dft_size_bytes     = 0;
        uint64_t    created_epoch_ms   = 0;
        uint64_t    last_used_epoch_ms = 0;

        uint64_t total_bytes() const {
            return size_bytes + dft_size_bytes;
        }
    };

    static bool        is_valid_hex_key(const std::string & key);
    static std::string snapshot_filename_for_key(const std::string & key);
    static std::string stage_filename_for_key(const std::string & key);
    static std::string draft_snapshot_filename_for_key(const std::string & key);
    static std::string draft_stage_filename_for_key(const std::string & key);

    bool resolve_safe_child_locked(const std::string & filename, std::string & out_path) const;
    bool prepare_safe_tmp_path_locked(const std::string & full_path) const;
    bool verify_regular_contained_file_locked(const std::string & full_path, uint64_t * out_size) const;

    uint64_t next_timestamp_ms_locked();
    void     sweep_orphans_locked();
    bool     load_index_locked();
    bool     persist_index_locked() const;
    size_t   evict_to_budget_locked(uint64_t target_max_bytes, size_t target_max_entries, const std::string & protected_key);
    void     remove_entry_and_file_locked(const std::string & key, bool count_as_corrupt);

    mutable std::mutex mutex_;
    bool               open_              = false;
    std::string        canonical_root_;
    uint64_t           max_bytes_         = 0;
    size_t             max_entries_       = 0;
    uint64_t           total_bytes_       = 0;
    uint64_t           last_ts_ms_        = 0;

    uint64_t           hits_              = 0;
    uint64_t           misses_            = 0;
    uint64_t           saves_             = 0;
    uint64_t           evictions_         = 0;
    uint64_t           corrupt_removed_   = 0;

    std::unordered_map<std::string, entry_record> entries_;
};
