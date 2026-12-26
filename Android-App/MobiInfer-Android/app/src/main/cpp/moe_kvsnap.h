#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace mobiinfer {

// Deterministic SHA-256 hex digest (64 lowercase hex characters).
std::string kvsnap_sha256_hex(const void * data, size_t len);
std::string kvsnap_sha256_hex(const std::string & text);

// Computes SHA-256 hex digest of a regular file (returns empty string on I/O error).
std::string kvsnap_sha256_file(const std::string & path, uint64_t * out_size = nullptr);

// Complete cache key fingerprint for a persisted System Prompt KV+GDN snapshot.
// Every field that can change KV/GDN binary layout or token prefix enters the
// length-prefixed SHA-256 key so stale or cross-model/cross-ctx hits are impossible.
struct KvSnapFingerprint {
    std::string model_path;
    uint64_t    model_size = 0;
    int64_t     model_mtime_ns = 0;
    std::string draft_model_path;
    uint64_t    draft_model_size = 0;
    int64_t     draft_model_mtime_ns = 0;
    std::string speculative_mode;
    int32_t     n_ctx = 0;
    std::string kv_type_k;
    std::string kv_type_v;
    bool        kv_paged = false;
    int32_t     attn_rot_k = 0;
    int32_t     attn_rot_v = 0;
    std::string system_prompt;
    std::string chat_template_hash;

    std::string compute_key() const;
};

struct KvSnapConfig {
    size_t max_entries = 3;
    // Hybrid GDN models (e.g. 35B with 30 recurrent layers) produce ~64 MiB per snapshot,
    // so 256 MiB holds 3 entries cleanly while still enforcing a strict disk cap.
    uint64_t max_total_bytes = 256ULL * 1024ULL * 1024ULL;
};

struct KvSnapEntry {
    std::string key;
    std::string snap_path;
    uint64_t    file_size = 0;
    uint64_t    dft_size = 0;
    uint64_t    n_tokens = 0;
    int64_t     last_used_ms = 0;
    std::string file_sha256;
    std::string dft_sha256;

    uint64_t total_size() const { return file_size + dft_size; }
};

struct KvSnapStats {
    size_t   entry_count = 0;
    uint64_t total_bytes = 0;
};

// Bounded, atomic, integrity-checked on-disk store for System Prompt `.kvsnap`
// snapshots (`<cache_dir>/kvsnap/<sha256>.kvsnap` + `<sha256>.meta`).
class KvSnapStore {
public:
    explicit KvSnapStore(std::string root_dir, KvSnapConfig config = {});

    const std::string & root_dir() const { return root_dir_; }
    const KvSnapConfig & config() const { return config_; }

    // Generates a unique temporary staging path inside `root_dir_` for atomic
    // snapshot creation (caller writes to this path, then calls commit_staged).
    std::string make_staging_path(const std::string & key);

    // Atomically promotes `staged_path` to `<key>.kvsnap`, writes `<key>.meta`
    // with full SHA-256 + byte size, and enforces LRU count/byte quotas.
    // On failure or quota overflow (single file > max_total_bytes), deletes
    // `staged_path` and returns false without disturbing existing snapshots.
    bool commit_staged(const std::string & key,
                       const std::string & staged_path,
                       uint64_t n_tokens,
                       int64_t now_ms = 0);

    // Looks up `<key>.kvsnap` + `<key>.meta` and verifies:
    //   1) strict 64-hex key,
    //   2) valid metadata version & key match,
    //   3) exact file size match,
    //   4) full SHA-256 content match.
    // On any mismatch or corruption, silently deletes both files and returns false.
    // On hit, updates LRU timestamp (`last_used_ms`) and fills `out_entry`.
    bool lookup_and_validate(const std::string & key,
                             KvSnapEntry & out_entry,
                             int64_t now_ms = 0);

    // Explicitly removes `<key>.kvsnap` and `<key>.meta` (e.g., if llama restore fails).
    void invalidate(const std::string & key);

    // Sweeps stray temporary/orphan files and evicts oldest entries until
    // count <= max_entries and total_bytes <= max_total_bytes.
    size_t evict_to_quota(const std::string & protect_key = {});

    // Removes all leftover `*.tmp*` staging files (safe at startup when idle).
    void sweep_temp_files();

    // Removes all snapshot, draft sidecar, metadata, and temporary files in `root_dir_`.
    // Returns the number of files deleted.
    size_t clear_all();

    // Returns current valid entry count and byte total.
    KvSnapStats stats() const;

    static bool is_valid_key(const std::string & key);
    static int64_t wall_time_ms();

private:
    std::string snap_path_for(const std::string & key) const;
    std::string dft_path_for(const std::string & key) const;
    std::string meta_path_for(const std::string & key) const;
    bool ensure_dir_locked() const;
    bool read_meta_locked(const std::string & meta_path, KvSnapEntry & out) const;
    bool write_meta_atomic_locked(const KvSnapEntry & entry);
    void remove_pair_locked(const std::string & key) const;
    size_t evict_to_quota_locked(const std::string & protect_key);

    std::string root_dir_;
    KvSnapConfig config_;
    mutable std::mutex mutex_;
    uint64_t tmp_seq_ = 0;
};

} // namespace mobiinfer
