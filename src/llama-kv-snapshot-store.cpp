#include "llama-kv-snapshot-store.h"

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-io.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace {

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (zero external dependencies)
// ---------------------------------------------------------------------------
struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;

    sha256_ctx() {
        reset();
    }

    void reset() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        bitlen   = 0;
        buflen   = 0;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4 + 0] << 24) |
                   ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] << 8)  |
                   ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19)  ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + K[i] + w[i];
            const uint32_t s0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        if (buflen > 0 && buflen + len >= 64u) {
            const size_t take = 64u - buflen;
            std::memcpy(buf + buflen, p, take);
            transform(buf);
            bitlen += 512u;
            buflen  = 0;
            p      += take;
            len    -= take;
        }
        while (len >= 64u && buflen == 0) {
            transform(p);
            bitlen += 512u;
            p      += 64u;
            len    -= 64u;
        }
        if (len > 0) {
            std::memcpy(buf + buflen, p, len);
            buflen += len;
        }
    }

    void update_u32(uint32_t v) {
        uint8_t le[4] = {
            (uint8_t) (v & 0xffu),
            (uint8_t) ((v >> 8) & 0xffu),
            (uint8_t) ((v >> 16) & 0xffu),
            (uint8_t) ((v >> 24) & 0xffu),
        };
        update(le, sizeof(le));
    }

    void update_u64(uint64_t v) {
        update_u32((uint32_t) (v & 0xffffffffu));
        update_u32((uint32_t) (v >> 32));
    }

    void update_f32_bits(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(uint32_t));
        update_u32(bits);
    }

    void update_str(const std::string & s) {
        update_u64((uint64_t) s.size());
        if (!s.empty()) {
            update(s.data(), s.size());
        }
    }

    std::array<uint8_t, 32> finish() {
        bitlen += (uint64_t) buflen * 8u;
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            std::memset(buf + buflen, 0, 64u - buflen);
            transform(buf);
            buflen = 0;
        }
        std::memset(buf + buflen, 0, 56u - buflen);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = (uint8_t) ((bitlen >> (56 - i * 8)) & 0xffu);
        }
        transform(buf);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t) ((state[i] >> 24) & 0xffu);
            out[i * 4 + 1] = (uint8_t) ((state[i] >> 16) & 0xffu);
            out[i * 4 + 2] = (uint8_t) ((state[i] >> 8)  & 0xffu);
            out[i * 4 + 3] = (uint8_t) (state[i] & 0xffu);
        }
        return out;
    }

    std::string finish_hex() {
        static constexpr char HEX[17] = "0123456789abcdef";
        const auto digest = finish();
        std::string hex(64u, '0');
        for (size_t i = 0; i < 32u; ++i) {
            hex[i * 2 + 0] = HEX[(digest[i] >> 4) & 0x0fu];
            hex[i * 2 + 1] = HEX[digest[i] & 0x0fu];
        }
        return hex;
    }
};

constexpr char     k_index_filename[]     = "index.bin";
constexpr char     k_index_tmp_filename[] = "index.bin.tmp";
constexpr char     k_index_magic[8]       = { 'M', 'K', 'V', 'S', 'I', 'D', 'X', '1' };
constexpr uint32_t k_index_version_v1     = 1u;
constexpr uint32_t k_index_version        = 2u;
constexpr uint32_t k_max_index_entries    = 4096u;
constexpr uint32_t k_state_seq_magic      = LLAMA_STATE_SEQ_MAGIC;
constexpr uint32_t k_state_seq_version    = LLAMA_STATE_SEQ_VERSION;

uint64_t wall_epoch_ms() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

void append_u32(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back((uint8_t) (v & 0xffu));
    buf.push_back((uint8_t) ((v >> 8) & 0xffu));
    buf.push_back((uint8_t) ((v >> 16) & 0xffu));
    buf.push_back((uint8_t) ((v >> 24) & 0xffu));
}

void append_u64(std::vector<uint8_t> & buf, uint64_t v) {
    append_u32(buf, (uint32_t) (v & 0xffffffffu));
    append_u32(buf, (uint32_t) (v >> 32));
}

bool read_u32(const uint8_t * data, size_t len, size_t & off, uint32_t & out) {
    if (off + 4u > len) {
        return false;
    }
    out = ((uint32_t) data[off + 0])       |
          ((uint32_t) data[off + 1] << 8)  |
          ((uint32_t) data[off + 2] << 16) |
          ((uint32_t) data[off + 3] << 24);
    off += 4u;
    return true;
}

bool read_u64(const uint8_t * data, size_t len, size_t & off, uint64_t & out) {
    uint32_t lo = 0, hi = 0;
    if (!read_u32(data, len, off, lo) || !read_u32(data, len, off, hi)) {
        return false;
    }
    out = ((uint64_t) hi << 32) | (uint64_t) lo;
    return true;
}

bool has_suffix(const std::string & s, const char * suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    const uint64_t hi = (std::numeric_limits<uint64_t>::max)();
    return (a > hi - b) ? hi : (a + b);
}

std::string strip_trailing_slashes(const std::string & dir) {
    std::string out = dir;
    while (out.size() > 1u &&
           (out.back() == '/'
#if defined(_WIN32)
            || out.back() == '\\'
#endif
           )) {
#if defined(_WIN32)
        // Preserve Windows drive roots such as "C:\" or "C:/"
        if (out.size() == 3u && out[1] == ':') {
            break;
        }
#endif
        out.pop_back();
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Static key / spec helpers
// ---------------------------------------------------------------------------

bool llama_kv_snapshot_store::is_valid_hex_key(const std::string & key) {
    if (key.size() != 64u) {
        return false;
    }
    for (char c : key) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::string llama_kv_snapshot_store::snapshot_filename_for_key(const std::string & key) {
    return "snap_" + key + ".bin";
}

std::string llama_kv_snapshot_store::stage_filename_for_key(const std::string & key) {
    return "snap_" + key + ".stage.tmp";
}

std::string llama_kv_snapshot_store::draft_snapshot_filename_for_key(const std::string & key) {
    return "snap_" + key + ".dft.bin";
}

std::string llama_kv_snapshot_store::draft_stage_filename_for_key(const std::string & key) {
    return "snap_" + key + ".dft.stage.tmp";
}

llama_kv_snapshot_context_spec llama_kv_snapshot_store::make_spec(
        const llama_context * ctx,
        const std::string   & model_id,
        ggml_type             type_k,
        ggml_type             type_v) {
    llama_kv_snapshot_context_spec spec;
    spec.type_k     = type_k;
    spec.type_v     = type_v;
    spec.format_ver = 1u;

    sha256_ctx h;
    h.update("MOBI_KV_SNAP_MODEL_V1", 21);
    h.update_str(model_id);

    if (ctx != nullptr) {
        const llama_model   & model   = ctx->get_model();
        const llama_cparams & cparams = ctx->get_cparams();
        const llama_hparams & hparams = model.hparams;

        spec.n_ctx = ctx->n_ctx();

        char desc[256] = { 0 };
        llama_model_desc(&model, desc, sizeof(desc));

        h.update_str(std::string(desc));
        h.update_u32((uint32_t) model.arch);
        h.update_u64(llama_model_n_params(&model));
        h.update_u64(llama_model_size(&model));
        h.update_u32(hparams.n_layer);
        h.update_u32(hparams.n_embd);
        h.update_u32(hparams.n_embd_head_k());
        h.update_u32(hparams.n_embd_head_v());
        h.update_u32(hparams.n_head());
        h.update_u32(hparams.n_head_kv());
        h.update_u32(hparams.indexer_top_k);
        h.update_u32(hparams.indexer_n_head);
        h.update_u32(hparams.indexer_head_size);
        h.update_u32(hparams.ssm_d_state);
        h.update_u32(hparams.ssm_d_inner);
        h.update_u32(hparams.ssm_d_conv);
        h.update_u32(cparams.n_ctx_seq);
        h.update_u32(cparams.flash_attn ? 1u : 0u);
        h.update_u32(cparams.kv_unified ? 1u : 0u);
        h.update_u32((uint32_t) hparams.rope_scaling_type_train);
        h.update_u32(cparams.n_ctx_orig_yarn);
        h.update_f32_bits(cparams.rope_freq_base);
        h.update_f32_bits(cparams.rope_freq_scale);
        h.update_f32_bits(cparams.yarn_ext_factor);
        h.update_f32_bits(cparams.yarn_attn_factor);
        h.update_f32_bits(cparams.yarn_beta_fast);
        h.update_f32_bits(cparams.yarn_beta_slow);
        int32_t rot_k = 0;
        int32_t rot_v = 0;
        llama_kv_attn_rot_dims(ctx, &rot_k, &rot_v);
        h.update_u32((uint32_t) rot_k);
        h.update_u32((uint32_t) rot_v);
    }

    spec.model_fingerprint = h.finish_hex();
    return spec;
}

llama_kv_snapshot_context_spec llama_kv_snapshot_store::make_runtime_spec(
        const llama_context * ctx, const std::string & model_id, ggml_type type_k, ggml_type type_v) {
    auto spec = make_spec(ctx, model_id, type_k, type_v);
    if (!ctx) return spec;
    const auto & cparams = ctx->get_cparams();
    const auto & hparams = ctx->get_model().hparams;
    sha256_ctx h;
    h.update_str(spec.model_fingerprint);
    // Use effective types, including backend/context overrides.
    auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(ctx->get_memory());
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory())) kv = hybrid->get_mem_attn();
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid_iswa *>(ctx->get_memory())) iswa = hybrid->get_mem_attn();
    if (iswa) kv = iswa->get_base() ? iswa->get_base() : iswa->get_swa();
    if (kv) { spec.type_k = kv->type_k(); spec.type_v = kv->type_v(); h.update_u32(kv->get_size()); }
    if (iswa && iswa->get_swa()) h.update_u32(iswa->get_swa()->get_size());
    h.update_u32(cparams.n_seq_max);
    h.update_u32(cparams.n_rs_seq);
    h.update_u32(cparams.offload_kqv);
    h.update_u32(cparams.n_batch);
    h.update_u32(cparams.n_ubatch);
    h.update_u32(cparams.n_expert_used);
    h.update_u32(hparams.n_swa);
    h.update_u32(hparams.n_swa_sink);
    h.update_u32(cparams.fused_gdn_ar);
    h.update_u32(cparams.fused_gdn_ch);
    spec.model_fingerprint = h.finish_hex();
    return spec;
}

std::string llama_kv_snapshot_store::compute_spec_hash(const llama_kv_snapshot_context_spec & spec) {
    sha256_ctx h;
    h.update("MOBI_KV_SNAP_SPEC_V1", 20);
    h.update_u32(spec.format_ver);
    h.update_u32(k_state_seq_magic);
    h.update_u32(k_state_seq_version);
    h.update_str(spec.model_fingerprint);
    h.update_u32(spec.n_ctx);
    h.update_u32((uint32_t) spec.type_k);
    h.update_u32((uint32_t) spec.type_v);
    return h.finish_hex();
}

std::string llama_kv_snapshot_store::compute_key(
        const llama_kv_snapshot_context_spec & spec,
        const llama_token                    * tokens,
        size_t                                 n_tokens) {
    sha256_ctx h;
    h.update("MOBI_KV_SNAP_KEY_V1", 19);
    h.update_str(compute_spec_hash(spec));
    h.update_u64((uint64_t) n_tokens);
    if (tokens != nullptr && n_tokens > 0) {
        const uint32_t endian_probe = 1u;
        const bool is_little_endian = (*reinterpret_cast<const uint8_t *>(&endian_probe) == 1u);
        if (is_little_endian && sizeof(llama_token) == sizeof(uint32_t)) {
            h.update(tokens, n_tokens * sizeof(llama_token));
        } else {
            for (size_t i = 0; i < n_tokens; ++i) {
                h.update_u32((uint32_t) tokens[i]);
            }
        }
    }
    return h.finish_hex();
}

// ---------------------------------------------------------------------------
// Path safety helpers (all std::filesystem calls pass std::error_code)
// ---------------------------------------------------------------------------

bool llama_kv_snapshot_store::resolve_safe_child_locked(const std::string & filename, std::string & out_path) const {
    if (!open_ || canonical_root_.empty() || filename.empty()) {
        return false;
    }
    if (filename.find('/') != std::string::npos ||
        filename.find('\\') != std::string::npos ||
        filename.find('\0') != std::string::npos ||
        filename == "." || filename == ".." ||
        filename.find("..") != std::string::npos) {
        return false;
    }

    const bool is_index = (filename == k_index_filename || filename == k_index_tmp_filename);
    bool is_snap = false;
    if (filename.size() == 5u + 64u + 4u &&
        filename.compare(0, 5, "snap_") == 0 &&
        has_suffix(filename, ".bin")) {
        is_snap = is_valid_hex_key(filename.substr(5, 64));
    }
    bool is_dft_snap = false;
    if (filename.size() == 5u + 64u + 8u &&
        filename.compare(0, 5, "snap_") == 0 &&
        has_suffix(filename, ".dft.bin")) {
        is_dft_snap = is_valid_hex_key(filename.substr(5, 64));
    }
    bool is_stage = false;
    if (filename.size() == 5u + 64u + 10u &&
        filename.compare(0, 5, "snap_") == 0 &&
        has_suffix(filename, ".stage.tmp")) {
        is_stage = is_valid_hex_key(filename.substr(5, 64));
    }
    bool is_dft_stage = false;
    if (filename.size() == 5u + 64u + 14u &&
        filename.compare(0, 5, "snap_") == 0 &&
        has_suffix(filename, ".dft.stage.tmp")) {
        is_dft_stage = is_valid_hex_key(filename.substr(5, 64));
    }
    if (!is_index && !is_snap && !is_dft_snap && !is_stage && !is_dft_stage) {
        return false;
    }

    namespace fs = std::filesystem;
    const fs::path root(canonical_root_);
    const fs::path candidate = root / filename;

    std::error_code ec;
    const fs::file_status st = fs::symlink_status(candidate, ec);
    if (!ec && fs::exists(st)) {
        if (fs::is_symlink(st) || !fs::is_regular_file(st)) {
            return false;
        }
    }

    // Verify canonical parent matches canonical_root_ (no directory swap/escape).
    const fs::path parent_canon = fs::canonical(candidate.parent_path(), ec);
    if (ec || parent_canon != root) {
        return false;
    }

    out_path = candidate.string();
    return true;
}

bool llama_kv_snapshot_store::prepare_safe_tmp_path_locked(const std::string & full_path) const {
    if (!open_ || canonical_root_.empty() || full_path.empty()) {
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(full_path);

    const fs::path parent_canon = fs::canonical(p.parent_path(), ec);
    if (ec || parent_canon != fs::path(canonical_root_)) {
        return false;
    }

    const fs::file_status st = fs::symlink_status(p, ec);
    if (!ec && fs::exists(st)) {
        if (fs::is_symlink(st) || !fs::is_regular_file(st)) {
            return false;
        }
        fs::remove(p, ec);
        if (ec) {
            return false;
        }
    }
    return true;
}

bool llama_kv_snapshot_store::verify_regular_contained_file_locked(const std::string & full_path, uint64_t * out_size) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(full_path);

    const fs::file_status st = fs::symlink_status(p, ec);
    if (ec || !fs::exists(st) || fs::is_symlink(st) || !fs::is_regular_file(st)) {
        return false;
    }

    const fs::path canon = fs::canonical(p, ec);
    if (ec || canon.parent_path() != fs::path(canonical_root_)) {
        return false;
    }

    const uintmax_t sz = fs::file_size(canon, ec);
    if (ec) {
        return false;
    }
    if (out_size != nullptr) {
        *out_size = (uint64_t) sz;
    }
    return true;
}

uint64_t llama_kv_snapshot_store::next_timestamp_ms_locked() {
    const uint64_t now = wall_epoch_ms();
    last_ts_ms_ = (now > last_ts_ms_) ? now : (last_ts_ms_ + 1u);
    return last_ts_ms_;
}

// ---------------------------------------------------------------------------
// Store lifecycle & index persistence
// ---------------------------------------------------------------------------

llama_kv_snapshot_store::llama_kv_snapshot_store(const llama_kv_snapshot_store_config & cfg)
    : max_bytes_(cfg.max_bytes), max_entries_(cfg.max_entries) {
    if (cfg.snapshot_dir.empty()) {
        LLAMA_LOG_ERROR("%s: empty snapshot_dir\n", __func__);
        return;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    // Strip trailing slashes before symlink_status() so POSIX lstat inspects the
    // link itself rather than following a symlinked directory path.
    const std::string clean_dir = strip_trailing_slashes(cfg.snapshot_dir);
    const fs::path raw_dir(clean_dir);

    // Reject if the target path already exists as a symlink or non-directory.
    const fs::file_status pre_st = fs::symlink_status(raw_dir, ec);
    if (!ec && fs::exists(pre_st)) {
        if (fs::is_symlink(pre_st) || !fs::is_directory(pre_st)) {
            LLAMA_LOG_ERROR("%s: snapshot_dir '%s' is a symlink or non-directory\n", __func__, cfg.snapshot_dir.c_str());
            return;
        }
    } else {
        fs::create_directories(raw_dir, ec);
        if (ec) {
            LLAMA_LOG_ERROR("%s: failed to create snapshot_dir '%s': %s\n", __func__, cfg.snapshot_dir.c_str(), ec.message().c_str());
            return;
        }
    }

    // Re-check symlink status after creation and canonicalize.
    const fs::file_status post_st = fs::symlink_status(raw_dir, ec);
    if (ec || fs::is_symlink(post_st) || !fs::is_directory(post_st)) {
        LLAMA_LOG_ERROR("%s: snapshot_dir '%s' failed post-create validation\n", __func__, cfg.snapshot_dir.c_str());
        return;
    }

    const fs::path canon = fs::canonical(raw_dir, ec);
    if (ec || canon.empty()) {
        LLAMA_LOG_ERROR("%s: failed to canonicalize snapshot_dir '%s': %s\n", __func__, cfg.snapshot_dir.c_str(), ec.message().c_str());
        return;
    }

    canonical_root_ = canon.string();
    open_           = true;

    load_index_locked();
    sweep_orphans_locked();
    evict_to_budget_locked(max_bytes_, max_entries_, "");
    persist_index_locked();
}

bool llama_kv_snapshot_store::is_open() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return open_;
}

bool llama_kv_snapshot_store::load_index_locked() {
    entries_.clear();
    total_bytes_ = 0;

    std::string idx_path;
    if (!resolve_safe_child_locked(k_index_filename, idx_path)) {
        return false;
    }

    uint64_t idx_size = 0;
    if (!verify_regular_contained_file_locked(idx_path, &idx_size)) {
        return false;
    }

    // Header: magic(8) + version(4) + count(4) + sha256(32) = 48 bytes minimum.
    constexpr size_t k_hdr_size = 8u + 4u + 4u + 32u;
    if (idx_size < k_hdr_size || idx_size > 16ULL * 1024ULL * 1024ULL) {
        LLAMA_LOG_WARN("%s: corrupt index.bin size (%llu bytes), resetting index\n",
                       __func__, (unsigned long long) idx_size);
        std::error_code ec;
        std::filesystem::remove(idx_path, ec);
        return false;
    }

    std::vector<uint8_t> raw((size_t) idx_size);
    {
        std::ifstream f(idx_path, std::ios::binary);
        if (!f || !f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) raw.size())) {
            return false;
        }
    }

    if (std::memcmp(raw.data(), k_index_magic, 8u) != 0) {
        LLAMA_LOG_WARN("%s: invalid index.bin magic, resetting index\n", __func__);
        std::error_code ec;
        std::filesystem::remove(idx_path, ec);
        return false;
    }

    size_t off = 8u;
    uint32_t ver = 0, count = 0;
    if (!read_u32(raw.data(), raw.size(), off, ver) ||
        !read_u32(raw.data(), raw.size(), off, count) ||
        (ver != k_index_version_v1 && ver != k_index_version) || count > k_max_index_entries) {
        LLAMA_LOG_WARN("%s: invalid index.bin header (ver=%u count=%u), resetting index\n", __func__, ver, count);
        std::error_code ec;
        std::filesystem::remove(idx_path, ec);
        return false;
    }

    // Verify SHA-256 over [0..16) + [48..end).
    sha256_ctx h;
    h.update(raw.data(), 16u);
    if (raw.size() > k_hdr_size) {
        h.update(raw.data() + k_hdr_size, raw.size() - k_hdr_size);
    }
    const auto expected_digest = h.finish();
    if (std::memcmp(expected_digest.data(), raw.data() + 16u, 32u) != 0) {
        LLAMA_LOG_WARN("%s: index.bin SHA-256 mismatch, resetting index\n", __func__);
        std::error_code ec;
        std::filesystem::remove(idx_path, ec);
        return false;
    }

    off = k_hdr_size;
    // v1 entry: key(64) + spec_hash(64) + n_ctx(4) + type_k(4) + type_v(4) + n_tokens(4)
    //           + size_bytes(8) + created_ms(8) + last_used_ms(8) = 168 bytes.
    // v2 entry: v1 + dft_spec_hash(64) + dft_n_ctx(4) + dft_type_k(4) + dft_type_v(4)
    //           + dft_size_bytes(8) = 252 bytes.
    constexpr size_t k_rec_size_v1 = 64u + 64u + 4u * 4u + 8u * 3u;
    constexpr size_t k_rec_size_v2 = k_rec_size_v1 + 64u + 4u * 3u + 8u;
    const size_t rec_size = (ver == k_index_version_v1) ? k_rec_size_v1 : k_rec_size_v2;
    if (raw.size() != k_hdr_size + (size_t) count * rec_size) {
        LLAMA_LOG_WARN("%s: index.bin truncated/trailing bytes, resetting index\n", __func__);
        std::error_code ec;
        std::filesystem::remove(idx_path, ec);
        return false;
    }

    auto remove_contained_file = [](const std::string & path) {
        if (path.empty()) {
            return;
        }
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(path, ec);
        if (!ec && std::filesystem::exists(st) && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st)) {
            std::filesystem::remove(path, ec);
        }
    };

    for (uint32_t i = 0; i < count; ++i) {
        entry_record rec;
        rec.key.assign(reinterpret_cast<const char *>(raw.data() + off), 64u);
        off += 64u;
        rec.spec_hash.assign(reinterpret_cast<const char *>(raw.data() + off), 64u);
        off += 64u;

        uint32_t tk = 0, tv = 0;
        if (!read_u32(raw.data(), raw.size(), off, rec.n_ctx) ||
            !read_u32(raw.data(), raw.size(), off, tk) ||
            !read_u32(raw.data(), raw.size(), off, tv) ||
            !read_u32(raw.data(), raw.size(), off, rec.n_tokens) ||
            !read_u64(raw.data(), raw.size(), off, rec.size_bytes) ||
            !read_u64(raw.data(), raw.size(), off, rec.created_epoch_ms) ||
            !read_u64(raw.data(), raw.size(), off, rec.last_used_epoch_ms)) {
            break;
        }
        rec.type_k = (ggml_type) tk;
        rec.type_v = (ggml_type) tv;

        if (ver >= k_index_version) {
            rec.dft_spec_hash.assign(reinterpret_cast<const char *>(raw.data() + off), 64u);
            off += 64u;
            uint32_t dtk = 0, dtv = 0;
            if (!read_u32(raw.data(), raw.size(), off, rec.dft_n_ctx) ||
                !read_u32(raw.data(), raw.size(), off, dtk) ||
                !read_u32(raw.data(), raw.size(), off, dtv) ||
                !read_u64(raw.data(), raw.size(), off, rec.dft_size_bytes)) {
                break;
            }
            rec.dft_type_k = (ggml_type) dtk;
            rec.dft_type_v = (ggml_type) dtv;
            if (rec.dft_size_bytes == 0) {
                rec.dft_spec_hash.clear();
                rec.dft_n_ctx = 0;
            }
        }

        if (!is_valid_hex_key(rec.key) || !is_valid_hex_key(rec.spec_hash) || rec.size_bytes == 0) {
            corrupt_removed_++;
            continue;
        }
        if (rec.dft_size_bytes > 0 && (!is_valid_hex_key(rec.dft_spec_hash) || rec.dft_n_ctx == 0)) {
            corrupt_removed_++;
            continue;
        }

        // Reconcile against disk: must be regular contained non-symlink file(s) matching exact byte sizes.
        std::string snap_path, dft_path;
        uint64_t disk_size = 0;
        bool disk_ok = resolve_safe_child_locked(snapshot_filename_for_key(rec.key), snap_path) &&
                       verify_regular_contained_file_locked(snap_path, &disk_size) &&
                       disk_size == rec.size_bytes;
        if (disk_ok && rec.dft_size_bytes > 0) {
            uint64_t dft_disk_size = 0;
            disk_ok = resolve_safe_child_locked(draft_snapshot_filename_for_key(rec.key), dft_path) &&
                      verify_regular_contained_file_locked(dft_path, &dft_disk_size) &&
                      dft_disk_size == rec.dft_size_bytes;
        }
        if (!disk_ok) {
            corrupt_removed_++;
            remove_contained_file(snap_path);
            if (dft_path.empty()) {
                (void) resolve_safe_child_locked(draft_snapshot_filename_for_key(rec.key), dft_path);
            }
            remove_contained_file(dft_path);
            continue;
        }

        if (rec.last_used_epoch_ms > last_ts_ms_) {
            last_ts_ms_ = rec.last_used_epoch_ms;
        }
        if (entries_.find(rec.key) == entries_.end()) {
            total_bytes_ = sat_add_u64(total_bytes_, rec.total_bytes());
            entries_.emplace(rec.key, std::move(rec));
        }
    }

    return true;
}

bool llama_kv_snapshot_store::persist_index_locked() const {
    if (!open_) {
        return false;
    }
    std::string tmp_path, final_path;
    if (!resolve_safe_child_locked(k_index_tmp_filename, tmp_path) ||
        !resolve_safe_child_locked(k_index_filename, final_path)) {
        return false;
    }

    std::vector<const entry_record *> ordered;
    ordered.reserve(entries_.size());
    for (const auto & kv : entries_) {
        ordered.push_back(&kv.second);
    }
    std::sort(ordered.begin(), ordered.end(), [](const entry_record * a, const entry_record * b) {
        if (a->last_used_epoch_ms != b->last_used_epoch_ms) {
            return a->last_used_epoch_ms > b->last_used_epoch_ms;
        }
        return a->key < b->key;
    });

    std::vector<uint8_t> body;
    body.reserve(ordered.size() * 252u);
    static const std::string k_empty_hash(64u, '0');
    for (const entry_record * rec : ordered) {
        body.insert(body.end(), rec->key.begin(), rec->key.end());
        body.insert(body.end(), rec->spec_hash.begin(), rec->spec_hash.end());
        append_u32(body, rec->n_ctx);
        append_u32(body, (uint32_t) rec->type_k);
        append_u32(body, (uint32_t) rec->type_v);
        append_u32(body, rec->n_tokens);
        append_u64(body, rec->size_bytes);
        append_u64(body, rec->created_epoch_ms);
        append_u64(body, rec->last_used_epoch_ms);
        const std::string & dhash = (rec->dft_size_bytes > 0 && rec->dft_spec_hash.size() == 64u)
            ? rec->dft_spec_hash
            : k_empty_hash;
        body.insert(body.end(), dhash.begin(), dhash.end());
        append_u32(body, rec->dft_size_bytes > 0 ? rec->dft_n_ctx : 0u);
        append_u32(body, rec->dft_size_bytes > 0 ? (uint32_t) rec->dft_type_k : (uint32_t) GGML_TYPE_F16);
        append_u32(body, rec->dft_size_bytes > 0 ? (uint32_t) rec->dft_type_v : (uint32_t) GGML_TYPE_F16);
        append_u64(body, rec->dft_size_bytes);
    }

    std::vector<uint8_t> header;
    header.reserve(48u);
    header.insert(header.end(), k_index_magic, k_index_magic + 8u);
    append_u32(header, k_index_version);
    append_u32(header, (uint32_t) ordered.size());

    sha256_ctx h;
    h.update(header.data(), header.size());
    if (!body.empty()) {
        h.update(body.data(), body.size());
    }
    const auto digest = h.finish();
    header.insert(header.end(), digest.begin(), digest.end());

    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) {
            return false;
        }
        f.write(reinterpret_cast<const char *>(header.data()), (std::streamsize) header.size());
        if (!body.empty()) {
            f.write(reinterpret_cast<const char *>(body.data()), (std::streamsize) body.size());
        }
        f.flush();
        if (!f.good()) {
            f.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }

    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    return true;
}

void llama_kv_snapshot_store::sweep_orphans_locked() {
    if (!open_) {
        return;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::directory_iterator it(canonical_root_, fs::directory_options::skip_permission_denied, ec);
    if (ec) {
        return;
    }

    for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::error_code entry_ec;
        const fs::path p = it->path();
        const fs::file_status st = fs::symlink_status(p, entry_ec);
        if (entry_ec || fs::is_symlink(st) || !fs::is_regular_file(st)) {
            continue;
        }
        const std::string name = p.filename().string();
        if (has_suffix(name, ".tmp")) {
            fs::remove(p, entry_ec);
            continue;
        }
        if (name.size() == 5u + 64u + 4u &&
            name.compare(0, 5, "snap_") == 0 &&
            has_suffix(name, ".bin")) {
            const std::string key = name.substr(5, 64);
            if (!is_valid_hex_key(key) || entries_.find(key) == entries_.end()) {
                fs::remove(p, entry_ec);
            }
        } else if (name.size() == 5u + 64u + 8u &&
            name.compare(0, 5, "snap_") == 0 &&
            has_suffix(name, ".dft.bin")) {
            const std::string key = name.substr(5, 64);
            const auto it_e = is_valid_hex_key(key) ? entries_.find(key) : entries_.end();
            if (it_e == entries_.end() || it_e->second.dft_size_bytes == 0) {
                fs::remove(p, entry_ec);
            }
        }
    }
}

void llama_kv_snapshot_store::remove_entry_and_file_locked(const std::string & key, bool count_as_corrupt) {
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        const uint64_t entry_bytes = it->second.total_bytes();
        if (total_bytes_ >= entry_bytes) {
            total_bytes_ -= entry_bytes;
        } else {
            total_bytes_ = 0;
        }
        entries_.erase(it);
    }
    if (count_as_corrupt) {
        corrupt_removed_++;
    }

    auto remove_file_if_contained = [&](const std::string & filename) {
        std::string full_path;
        if (resolve_safe_child_locked(filename, full_path)) {
            std::error_code ec;
            const auto st = std::filesystem::symlink_status(full_path, ec);
            if (!ec && std::filesystem::exists(st) && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st)) {
                std::filesystem::remove(full_path, ec);
            }
        }
    };
    remove_file_if_contained(snapshot_filename_for_key(key));
    remove_file_if_contained(draft_snapshot_filename_for_key(key));
}

size_t llama_kv_snapshot_store::evict_to_budget_locked(
        uint64_t target_max_bytes,
        size_t   target_max_entries,
        const std::string & protected_key) {
    if (total_bytes_ <= target_max_bytes && entries_.size() <= target_max_entries) {
        return 0;
    }

    std::vector<const entry_record *> victims;
    victims.reserve(entries_.size());
    for (const auto & kv : entries_) {
        if (!protected_key.empty() && kv.first == protected_key) {
            continue;
        }
        victims.push_back(&kv.second);
    }

    // Oldest last_used_epoch_ms first (strict LRU), deterministic tie-break on created_epoch_ms & key.
    std::sort(victims.begin(), victims.end(), [](const entry_record * a, const entry_record * b) {
        if (a->last_used_epoch_ms != b->last_used_epoch_ms) {
            return a->last_used_epoch_ms < b->last_used_epoch_ms;
        }
        if (a->created_epoch_ms != b->created_epoch_ms) {
            return a->created_epoch_ms < b->created_epoch_ms;
        }
        return a->key < b->key;
    });

    size_t evicted = 0;
    for (const entry_record * v : victims) {
        if (total_bytes_ <= target_max_bytes && entries_.size() <= target_max_entries) {
            break;
        }
        const std::string vkey = v->key;
        remove_entry_and_file_locked(vkey, /*count_as_corrupt=*/false);
        evictions_++;
        evicted++;
    }
    return evicted;
}

// ---------------------------------------------------------------------------
// Public operations
// ---------------------------------------------------------------------------

bool llama_kv_snapshot_store::has_snapshot(
        const std::string                    & key,
        const llama_kv_snapshot_context_spec & spec,
        const llama_kv_snapshot_context_spec * dft_spec,
        bool                                   require_draft) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_ || !is_valid_hex_key(key)) {
        return false;
    }
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        return false;
    }
    const entry_record & rec = it->second;
    if (rec.spec_hash != compute_spec_hash(spec) ||
        rec.n_ctx     != spec.n_ctx ||
        rec.type_k    != spec.type_k ||
        rec.type_v    != spec.type_v) {
        return false;
    }
    std::string snap_path;
    uint64_t disk_size = 0;
    if (!resolve_safe_child_locked(snapshot_filename_for_key(key), snap_path) ||
        !verify_regular_contained_file_locked(snap_path, &disk_size) ||
        disk_size != rec.size_bytes) {
        return false;
    }
    if (require_draft) {
        if (dft_spec == nullptr || dft_spec->model_fingerprint.empty() || dft_spec->n_ctx == 0) {
            return false;
        }
        if (rec.dft_size_bytes == 0 ||
            rec.dft_spec_hash != compute_spec_hash(*dft_spec) ||
            rec.dft_n_ctx     != dft_spec->n_ctx ||
            rec.dft_type_k    != dft_spec->type_k ||
            rec.dft_type_v    != dft_spec->type_v) {
            return false;
        }
        std::string dft_path;
        uint64_t dft_disk_size = 0;
        if (!resolve_safe_child_locked(draft_snapshot_filename_for_key(key), dft_path) ||
            !verify_regular_contained_file_locked(dft_path, &dft_disk_size) ||
            dft_disk_size != rec.dft_size_bytes) {
            return false;
        }
    }
    return true;
}

bool llama_kv_snapshot_store::save_session_snapshot(
        llama_context                        * ctx,
        llama_seq_id                           seq_id,
        const llama_token                    * tokens,
        size_t                                 n_tokens,
        const llama_kv_snapshot_context_spec & spec,
        std::string                          * out_key,
        uint64_t                             * out_bytes,
        llama_context                        * ctx_dft,
        const llama_kv_snapshot_context_spec * dft_spec,
        uint64_t                             * out_dft_bytes) {
    return save_snapshot_impl(ctx, seq_id, tokens, n_tokens, spec, out_key, out_bytes,
                              ctx_dft, dft_spec, out_dft_bytes);
}

bool llama_kv_snapshot_store::save_captured_snapshot(
        const std::vector<uint8_t> & state, const std::vector<llama_token> & tokens,
        const llama_kv_snapshot_context_spec & spec, const std::vector<uint8_t> & draft,
        const llama_kv_snapshot_context_spec * dft_spec) {
    if (state.empty() || (!draft.empty() && !dft_spec)) return false;
    return save_snapshot_impl(nullptr, 0, tokens.data(), tokens.size(), spec, nullptr, nullptr,
                              nullptr, dft_spec, nullptr, &state, draft.empty() ? nullptr : &draft);
}

bool llama_kv_snapshot_store::save_snapshot_impl(
        llama_context * ctx, llama_seq_id seq_id, const llama_token * tokens, size_t n_tokens,
        const llama_kv_snapshot_context_spec & spec, std::string * out_key, uint64_t * out_bytes,
        llama_context * ctx_dft, const llama_kv_snapshot_context_spec * dft_spec, uint64_t * out_dft_bytes,
        const std::vector<uint8_t> * state, const std::vector<uint8_t> * draft) {
    if (out_dft_bytes != nullptr) {
        *out_dft_bytes = 0;
    }
    if ((ctx == nullptr && state == nullptr) || (n_tokens > 0 && tokens == nullptr) || spec.model_fingerprint.empty() || spec.n_ctx == 0) {
        return false;
    }
    if (n_tokens > (size_t) (std::numeric_limits<uint32_t>::max)()) {
        return false;
    }
    if (ctx && ctx->n_ctx() != spec.n_ctx) {
        LLAMA_LOG_WARN("%s: spec n_ctx (%u) != context n_ctx (%u)\n", __func__, spec.n_ctx, ctx->n_ctx());
        return false;
    }
    if (ctx && !llama_context_kv_ensure_resident(ctx)) {
        LLAMA_LOG_WARN("%s: failed to ensure resident KV before snapshot save\n", __func__);
        return false;
    }

    bool save_dft = false;
    std::string dft_spec_hash;
    if (ctx_dft != nullptr) {
        if (dft_spec == nullptr || dft_spec->model_fingerprint.empty() || dft_spec->n_ctx == 0) {
            LLAMA_LOG_WARN("%s: invalid draft spec for ctx_dft\n", __func__);
            return false;
        }
        if (ctx_dft->n_ctx() != dft_spec->n_ctx) {
            LLAMA_LOG_WARN("%s: draft spec n_ctx (%u) != draft context n_ctx (%u)\n",
                           __func__, dft_spec->n_ctx, ctx_dft->n_ctx());
            return false;
        }
        if (!llama_context_kv_ensure_resident(ctx_dft)) {
            LLAMA_LOG_WARN("%s: failed to ensure resident draft KV before snapshot save\n", __func__);
            return false;
        }
        const llama_memory_t dft_mem = llama_get_memory(ctx_dft);
        if (dft_mem != nullptr && llama_memory_seq_pos_max(dft_mem, seq_id) >= 0) {
            save_dft = true;
            dft_spec_hash = compute_spec_hash(*dft_spec);
        }
    }

    if (draft) {
        if (!dft_spec || dft_spec->model_fingerprint.empty() || dft_spec->n_ctx == 0) return false;
        save_dft = true;
        dft_spec_hash = compute_spec_hash(*dft_spec);
    }
    // Same header and payload layout as llama_context::state_seq_save_file().
    const auto write_capture = [&](const std::string & path, const std::vector<uint8_t> & bytes) -> size_t {
        // get_data includes an in-memory header; state_seq_save_file does not.
        constexpr size_t capture_header = sizeof(uint32_t) + sizeof(llama_seq_id);
        if (bytes.size() <= capture_header) return 0;
        uint32_t magic;
        llama_seq_id captured_seq;
        std::memcpy(&magic, bytes.data(), sizeof(magic));
        std::memcpy(&captured_seq, bytes.data() + sizeof(magic), sizeof(captured_seq));
        if (magic != LLAMA_STATE_SEQ_MEMORY_MAGIC || captured_seq != seq_id) return 0;
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        const uint32_t header[] = {LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, (uint32_t) n_tokens};
        file.write(reinterpret_cast<const char *>(header), sizeof(header));
        if (n_tokens) file.write(reinterpret_cast<const char *>(tokens), n_tokens * sizeof(llama_token));
        file.write(reinterpret_cast<const char *>(bytes.data() + capture_header), bytes.size() - capture_header);
        file.flush();
        return file.good() ? sizeof(header) + n_tokens * sizeof(llama_token) + bytes.size() - capture_header : 0;
    };

    const std::string spec_hash = compute_spec_hash(spec);
    const std::string key       = compute_key(spec, tokens, n_tokens);

    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_ || max_bytes_ == 0 || max_entries_ == 0) {
        return false;
    }

    std::string snap_path, stage_path, dft_path, dft_stage_path;
    if (!resolve_safe_child_locked(snapshot_filename_for_key(key), snap_path) ||
        !resolve_safe_child_locked(stage_filename_for_key(key), stage_path) ||
        !resolve_safe_child_locked(draft_snapshot_filename_for_key(key), dft_path) ||
        !resolve_safe_child_locked(draft_stage_filename_for_key(key), dft_stage_path)) {
        return false;
    }

    // Guard against symlinked or non-regular staging / .tmp paths before any write.
    const std::string stage_inner_tmp     = stage_path + ".tmp";
    const std::string snap_inner_tmp      = snap_path + ".tmp";
    const std::string dft_stage_inner_tmp = dft_stage_path + ".tmp";
    const std::string dft_snap_inner_tmp  = dft_path + ".tmp";
    if (!prepare_safe_tmp_path_locked(stage_path) ||
        !prepare_safe_tmp_path_locked(stage_inner_tmp) ||
        !prepare_safe_tmp_path_locked(snap_inner_tmp) ||
        !prepare_safe_tmp_path_locked(dft_stage_path) ||
        !prepare_safe_tmp_path_locked(dft_stage_inner_tmp) ||
        !prepare_safe_tmp_path_locked(dft_snap_inner_tmp)) {
        LLAMA_LOG_ERROR("%s: unsafe staging/tmp path (symlink or non-regular) for key %s\n", __func__, key.c_str());
        return false;
    }

    // Estimate serialized file size before writing.
    const size_t state_bytes = state ? state->size() : llama_state_seq_get_size(ctx, seq_id);
    if (state_bytes == 0) {
        LLAMA_LOG_WARN("%s: llama_state_seq_get_size returned 0 for seq %d\n", __func__, seq_id);
        return false;
    }
    const uint64_t tok_bytes = (uint64_t) n_tokens * sizeof(llama_token);
    const uint64_t est_bytes = sat_add_u64((uint64_t) state_bytes, sat_add_u64(12ULL, tok_bytes));

    uint64_t dft_est_bytes = 0;
    if (save_dft) {
        const size_t dft_state_bytes = draft ? draft->size() : llama_state_seq_get_size(ctx_dft, seq_id);
        if (dft_state_bytes == 0) {
            save_dft = false;
            dft_spec_hash.clear();
        } else {
            dft_est_bytes = sat_add_u64((uint64_t) dft_state_bytes, sat_add_u64(12ULL, tok_bytes));
        }
    }

    const uint64_t total_est_bytes = sat_add_u64(est_bytes, dft_est_bytes);
    if (total_est_bytes > max_bytes_) {
        LLAMA_LOG_WARN("%s: snapshot size %.2f MiB (draft %.2f MiB) exceeds store budget %.2f MiB (refusing without evicting)\n",
                       __func__,
                       (double) total_est_bytes / (1024.0 * 1024.0),
                       (double) dft_est_bytes / (1024.0 * 1024.0),
                       (double) max_bytes_ / (1024.0 * 1024.0));
        return false;
    }

    auto remove_stage_file = [](const std::string & p) {
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(p, ec);
        if (!ec && std::filesystem::exists(st) && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st)) {
            std::filesystem::remove(p, ec);
        }
    };
    auto cleanup_stages = [&]() {
        remove_stage_file(stage_path);
        remove_stage_file(dft_stage_path);
    };

    // Write-before-evict: serialize directly to the store's private staging files (skipping
    // state_seq_save_file's inner ".tmp" double-rename since we atomically commit
    // stage_path -> snap_path after validation & LRU eviction).
    size_t written = 0;
    try {
        written = state ? write_capture(stage_path, *state) : ctx->state_seq_save_file(
                seq_id, stage_path.c_str(), tokens, n_tokens, /*flags=*/ 0,
                (size_t) std::min<uint64_t>(est_bytes, (uint64_t) (std::numeric_limits<size_t>::max)()),
                /*atomic_rename=*/ false);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: state_seq_save_file threw for key %s: %s\n", __func__, key.c_str(), err.what());
        written = 0;
    }
    if (written == 0) {
        LLAMA_LOG_ERROR("%s: llama_state_seq_save_file failed for key %s\n", __func__, key.c_str());
        cleanup_stages();
        return false;
    }

    uint64_t disk_size = 0;
    if (!verify_regular_contained_file_locked(stage_path, &disk_size) || disk_size == 0) {
        LLAMA_LOG_ERROR("%s: post-save staging validation failed for key %s\n", __func__, key.c_str());
        cleanup_stages();
        return false;
    }

    uint64_t dft_disk_size = 0;
    if (save_dft) {
        size_t dft_written = 0;
        try {
            dft_written = draft ? write_capture(dft_stage_path, *draft) : ctx_dft->state_seq_save_file(
                    seq_id, dft_stage_path.c_str(), tokens, n_tokens, /*flags=*/ 0,
                    (size_t) std::min<uint64_t>(dft_est_bytes, (uint64_t) (std::numeric_limits<size_t>::max)()),
                    /*atomic_rename=*/ false);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: draft state_seq_save_file threw for key %s: %s\n", __func__, key.c_str(), err.what());
            dft_written = 0;
        }
        if (dft_written == 0 ||
            !verify_regular_contained_file_locked(dft_stage_path, &dft_disk_size) ||
            dft_disk_size == 0) {
            LLAMA_LOG_ERROR("%s: draft snapshot staging failed for key %s\n", __func__, key.c_str());
            cleanup_stages();
            return false;
        }
    }

    const uint64_t new_total_size = sat_add_u64(disk_size, dft_disk_size);
    if (new_total_size > max_bytes_) {
        LLAMA_LOG_WARN("%s: actual snapshot size (%llu B) exceeded max_bytes (%llu B), refusing without evicting\n",
                       __func__, (unsigned long long) new_total_size, (unsigned long long) max_bytes_);
        cleanup_stages();
        return false;
    }

    // Now evict oldest LRU entries to fit exact new_total_size (saturating math prevents UINT64_MAX wrap).
    const auto existing_it = entries_.find(key);
    const bool has_existing = (existing_it != entries_.end());
    const uint64_t existing_bytes = has_existing ? existing_it->second.total_bytes() : 0;
    const uint64_t max_other_bytes = max_bytes_ - new_total_size;
    const size_t   max_other_entries = has_existing ? max_entries_ : (max_entries_ - 1u);

    if (has_existing) {
        const uint64_t target_with_existing = sat_add_u64(max_other_bytes, existing_bytes);
        evict_to_budget_locked(target_with_existing, max_other_entries, key);
    } else {
        evict_to_budget_locked(max_other_bytes, max_other_entries, "");
    }

    // Re-check destination path safety right before atomic commit.
    if (!resolve_safe_child_locked(snapshot_filename_for_key(key), snap_path) ||
        !resolve_safe_child_locked(draft_snapshot_filename_for_key(key), dft_path)) {
        cleanup_stages();
        persist_index_locked();
        return false;
    }

    if (std::rename(stage_path.c_str(), snap_path.c_str()) != 0) {
        LLAMA_LOG_ERROR("%s: failed to atomically commit staging snapshot for key %s\n", __func__, key.c_str());
        cleanup_stages();
        persist_index_locked();
        return false;
    }

    uint64_t committed_size = 0;
    if (!verify_regular_contained_file_locked(snap_path, &committed_size) || committed_size != disk_size) {
        LLAMA_LOG_ERROR("%s: post-commit validation failed for key %s\n", __func__, key.c_str());
        cleanup_stages();
        remove_entry_and_file_locked(key, /*count_as_corrupt=*/false);
        persist_index_locked();
        return false;
    }

    uint64_t committed_dft_size = 0;
    if (save_dft) {
        if (std::rename(dft_stage_path.c_str(), dft_path.c_str()) != 0 ||
            !verify_regular_contained_file_locked(dft_path, &committed_dft_size) ||
            committed_dft_size != dft_disk_size) {
            LLAMA_LOG_ERROR("%s: failed to atomically commit draft snapshot for key %s\n", __func__, key.c_str());
            cleanup_stages();
            remove_entry_and_file_locked(key, /*count_as_corrupt=*/false);
            persist_index_locked();
            return false;
        }
    } else {
        remove_stage_file(dft_path);
    }

    const uint64_t now_ms = next_timestamp_ms_locked();
    const uint64_t committed_total = sat_add_u64(committed_size, committed_dft_size);
    auto cur_it = entries_.find(key);
    if (cur_it != entries_.end()) {
        const uint64_t prev_total = cur_it->second.total_bytes();
        if (total_bytes_ >= prev_total) {
            total_bytes_ -= prev_total;
        } else {
            total_bytes_ = 0;
        }
        cur_it->second.spec_hash          = spec_hash;
        cur_it->second.n_ctx              = spec.n_ctx;
        cur_it->second.type_k             = spec.type_k;
        cur_it->second.type_v             = spec.type_v;
        cur_it->second.n_tokens           = (uint32_t) n_tokens;
        cur_it->second.size_bytes         = committed_size;
        cur_it->second.dft_spec_hash      = save_dft ? dft_spec_hash : std::string();
        cur_it->second.dft_n_ctx          = save_dft ? dft_spec->n_ctx : 0u;
        cur_it->second.dft_type_k         = save_dft ? dft_spec->type_k : GGML_TYPE_F16;
        cur_it->second.dft_type_v         = save_dft ? dft_spec->type_v : GGML_TYPE_F16;
        cur_it->second.dft_size_bytes     = committed_dft_size;
        cur_it->second.last_used_epoch_ms = now_ms;
        total_bytes_ = sat_add_u64(total_bytes_, committed_total);
    } else {
        entry_record rec;
        rec.key                = key;
        rec.spec_hash          = spec_hash;
        rec.n_ctx              = spec.n_ctx;
        rec.type_k             = spec.type_k;
        rec.type_v             = spec.type_v;
        rec.n_tokens           = (uint32_t) n_tokens;
        rec.size_bytes         = committed_size;
        rec.dft_spec_hash      = save_dft ? dft_spec_hash : std::string();
        rec.dft_n_ctx          = save_dft ? dft_spec->n_ctx : 0u;
        rec.dft_type_k         = save_dft ? dft_spec->type_k : GGML_TYPE_F16;
        rec.dft_type_v         = save_dft ? dft_spec->type_v : GGML_TYPE_F16;
        rec.dft_size_bytes     = committed_dft_size;
        rec.created_epoch_ms   = now_ms;
        rec.last_used_epoch_ms = now_ms;
        total_bytes_ = sat_add_u64(total_bytes_, committed_total);
        entries_.emplace(key, std::move(rec));
    }

    evict_to_budget_locked(max_bytes_, max_entries_, key);
    persist_index_locked();
    saves_++;

    if (out_key != nullptr) {
        *out_key = key;
    }
    if (out_bytes != nullptr) {
        *out_bytes = committed_size;
    }
    if (out_dft_bytes != nullptr) {
        *out_dft_bytes = committed_dft_size;
    }
    return true;
}

bool llama_kv_snapshot_store::load_session_snapshot(
        llama_context                        * ctx,
        llama_seq_id                           seq_id,
        const std::string                    & key,
        const llama_kv_snapshot_context_spec & spec,
        std::vector<llama_token>             * out_tokens,
        const llama_token                    * expected_tokens,
        size_t                                 expected_n_tokens,
        llama_context                        * ctx_dft,
        const llama_kv_snapshot_context_spec * dft_spec,
        bool                                   require_draft,
        bool                                 * out_dft_restored,
        llama_kv_snapshot_capture            * out_capture) {
    if (out_capture) *out_capture = {};
    llama_kv_snapshot_capture capture;
    if (out_dft_restored != nullptr) {
        *out_dft_restored = false;
    }
    if (ctx != nullptr && !llama_context_kv_ensure_resident(ctx)) {
        LLAMA_LOG_WARN("%s: failed to ensure resident KV before snapshot load\n", __func__);
        std::lock_guard<std::mutex> lock(mutex_);
        misses_++;
        return false;
    }
    if (ctx_dft != nullptr && !llama_context_kv_ensure_resident(ctx_dft)) {
        LLAMA_LOG_WARN("%s: failed to ensure resident draft KV before snapshot load\n", __func__);
        if (require_draft) {
            std::lock_guard<std::mutex> lock(mutex_);
            misses_++;
            return false;
        }
        ctx_dft = nullptr;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_ || ctx == nullptr || !is_valid_hex_key(key) || spec.model_fingerprint.empty() || spec.n_ctx == 0) {
        misses_++;
        return false;
    }
    if (ctx->n_ctx() != spec.n_ctx) {
        LLAMA_LOG_WARN("%s: spec n_ctx (%u) != context n_ctx (%u)\n", __func__, spec.n_ctx, ctx->n_ctx());
        misses_++;
        return false;
    }

    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        misses_++;
        return false;
    }

    const entry_record rec = it->second;
    const std::string want_spec_hash = compute_spec_hash(spec);
    if (rec.spec_hash != want_spec_hash ||
        rec.n_ctx     != spec.n_ctx ||
        rec.type_k    != spec.type_k ||
        rec.type_v    != spec.type_v) {
        LLAMA_LOG_WARN("%s: snapshot %s spec mismatch (rejecting stale/incompatible snapshot)\n", __func__, key.c_str());
        misses_++;
        return false;
    }

    if (expected_tokens != nullptr) {
        if (expected_n_tokens != (size_t) rec.n_tokens ||
            compute_key(spec, expected_tokens, expected_n_tokens) != key) {
            misses_++;
            return false;
        }
    }

    const bool want_dft = (ctx_dft != nullptr && dft_spec != nullptr &&
                           !dft_spec->model_fingerprint.empty() && dft_spec->n_ctx > 0);
    const bool dft_spec_matches = want_dft &&
        rec.dft_size_bytes > 0 &&
        !rec.dft_spec_hash.empty() &&
        rec.dft_spec_hash == compute_spec_hash(*dft_spec) &&
        rec.dft_n_ctx     == dft_spec->n_ctx &&
        rec.dft_type_k    == dft_spec->type_k &&
        rec.dft_type_v    == dft_spec->type_v;

    if (require_draft && !dft_spec_matches) {
        misses_++;
        return false;
    }
    if (dft_spec_matches && ctx_dft->n_ctx() != dft_spec->n_ctx) {
        LLAMA_LOG_WARN("%s: draft spec n_ctx (%u) != draft context n_ctx (%u)\n",
                       __func__, dft_spec->n_ctx, ctx_dft->n_ctx());
        misses_++;
        return false;
    }

    std::string snap_path;
    uint64_t disk_size = 0;
    if (!resolve_safe_child_locked(snapshot_filename_for_key(key), snap_path) ||
        !verify_regular_contained_file_locked(snap_path, &disk_size)) {
        LLAMA_LOG_WARN("%s: snapshot %s failed path/symlink containment check, removing entry\n", __func__, key.c_str());
        remove_entry_and_file_locked(key, /*count_as_corrupt=*/true);
        persist_index_locked();
        misses_++;
        return false;
    }

    if (disk_size != rec.size_bytes) {
        LLAMA_LOG_WARN("%s: snapshot %s truncated/modified on disk (%llu != %llu), removing\n",
                       __func__, key.c_str(), (unsigned long long) disk_size, (unsigned long long) rec.size_bytes);
        remove_entry_and_file_locked(key, /*count_as_corrupt=*/true);
        persist_index_locked();
        misses_++;
        return false;
    }

    auto validate_header = [&](const std::string & path, uint64_t file_size, std::vector<llama_token> & tok_buf,
                               std::vector<uint8_t> & state) -> bool {
        const uint64_t hdr_bytes = 12ULL + (uint64_t) rec.n_tokens * sizeof(llama_token);
        if (file_size < hdr_bytes) {
            return false;
        }
        std::ifstream hf(path, std::ios::binary);
        uint8_t hdr[12] = { 0 };
        if (!hf || !hf.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
            return false;
        }
        size_t hoff = 0;
        uint32_t magic = 0, ver = 0, tok_cnt = 0;
        read_u32(hdr, sizeof(hdr), hoff, magic);
        read_u32(hdr, sizeof(hdr), hoff, ver);
        read_u32(hdr, sizeof(hdr), hoff, tok_cnt);
        if (magic != k_state_seq_magic || ver != k_state_seq_version || tok_cnt != rec.n_tokens) {
            return false;
        }
        if ((expected_tokens != nullptr || out_capture) && tok_cnt > 0) {
            if (!hf.read(reinterpret_cast<char *>(tok_buf.data()),
                         (std::streamsize) ((size_t) tok_cnt * sizeof(llama_token))) ||
                (expected_tokens && std::memcmp(tok_buf.data(), expected_tokens, (size_t) tok_cnt * sizeof(llama_token)) != 0)) {
                return false;
            }
        }
        if (out_capture) {
            const size_t memory_header = sizeof(uint32_t) + sizeof(seq_id);
            const uint64_t payload = file_size - hdr_bytes;
            if (payload == 0 || payload > max_bytes_ ||
                payload > (std::numeric_limits<size_t>::max)() - memory_header ||
                payload > (uint64_t) (std::numeric_limits<std::streamsize>::max)()) return false;
            state.resize(memory_header + (size_t) payload);
            const uint32_t magic = LLAMA_STATE_SEQ_MEMORY_MAGIC;
            std::memcpy(state.data(), &magic, sizeof(magic));
            std::memcpy(state.data() + sizeof(magic), &seq_id, sizeof(seq_id));
            if (!hf.read(reinterpret_cast<char *>(state.data() + memory_header), (std::streamsize) payload) ||
                hf.peek() != std::char_traits<char>::eof()) return false;
        }
        return true;
    };

    std::vector<llama_token> loaded_tokens((size_t) rec.n_tokens);
    if (!validate_header(snap_path, disk_size, loaded_tokens, capture.target)) {
        LLAMA_LOG_WARN("%s: snapshot %s failed header integrity check, removing\n", __func__, key.c_str());
        remove_entry_and_file_locked(key, /*count_as_corrupt=*/true);
        persist_index_locked();
        misses_++;
        return false;
    }

    std::string dft_path;
    uint64_t dft_disk_size = 0;
    std::vector<llama_token> dft_loaded_tokens;
    if (dft_spec_matches) {
        dft_loaded_tokens.resize((size_t) rec.n_tokens);
        if (!resolve_safe_child_locked(draft_snapshot_filename_for_key(key), dft_path) ||
            !verify_regular_contained_file_locked(dft_path, &dft_disk_size) ||
            dft_disk_size != rec.dft_size_bytes ||
            !validate_header(dft_path, dft_disk_size, dft_loaded_tokens, capture.draft)) {
            LLAMA_LOG_WARN("%s: draft snapshot %s missing/truncated/corrupt, removing entry\n", __func__, key.c_str());
            remove_entry_and_file_locked(key, /*count_as_corrupt=*/true);
            persist_index_locked();
            misses_++;
            return false;
        }
    }

    auto load = [&](llama_context * context, const std::string & path, std::vector<llama_token> & toks,
                    const std::vector<uint8_t> & state, size_t & count) {
        if (out_capture) {
            const size_t read = llama_state_seq_set_data(context, state.data(), state.size(), seq_id);
            count = toks.size();
            return read == state.size() ? read : size_t(0);
        }
        return llama_state_seq_load_file(context, path.c_str(), seq_id,
            toks.empty() ? nullptr : toks.data(), toks.size(), &count);
    };
    size_t loaded_n_tokens = 0;
    const size_t nread = load(ctx, snap_path, loaded_tokens, capture.target, loaded_n_tokens);

    if (nread == 0 || loaded_n_tokens != (size_t) rec.n_tokens) {
        LLAMA_LOG_WARN("%s: snapshot %s transient load failure (nread=%zu, loaded=%zu, expected=%u); keeping file intact\n",
                       __func__, key.c_str(), nread, loaded_n_tokens, rec.n_tokens);
        llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
        misses_++;
        return false;
    }

    if (expected_tokens != nullptr && loaded_n_tokens > 0 &&
        std::memcmp(loaded_tokens.data(), expected_tokens, loaded_n_tokens * sizeof(llama_token)) != 0) {
        LLAMA_LOG_WARN("%s: snapshot %s token payload mismatch after load, removing\n", __func__, key.c_str());
        llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
        remove_entry_and_file_locked(key, /*count_as_corrupt=*/true);
        persist_index_locked();
        misses_++;
        return false;
    }

    bool dft_restored = false;
    if (dft_spec_matches) {
        size_t dft_loaded_n_tokens = 0;
        const size_t dft_nread = load(ctx_dft, dft_path, dft_loaded_tokens, capture.draft, dft_loaded_n_tokens);
        const bool dft_tokens_ok = (dft_nread > 0 && dft_loaded_n_tokens == (size_t) rec.n_tokens) &&
            (loaded_n_tokens == 0 ||
             std::memcmp(dft_loaded_tokens.data(), loaded_tokens.data(), loaded_n_tokens * sizeof(llama_token)) == 0);
        if (!dft_tokens_ok) {
            LLAMA_LOG_WARN("%s: draft snapshot %s load failed (nread=%zu, loaded=%zu, expected=%u)\n",
                           __func__, key.c_str(), dft_nread, dft_loaded_n_tokens, rec.n_tokens);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
            if (dft_nread > 0) {
                // Corrupt/mismatched draft token payload after load: roll back restored target
                // state, remove the corrupt entry, and return immediately (never use erased `it`).
                llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
                remove_entry_and_file_locked(key, /*count_as_corrupt=*/true);
                persist_index_locked();
                misses_++;
                return false;
            }
            if (require_draft) {
                llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
                misses_++;
                return false;
            }
        } else {
            dft_restored = true;
        }
    } else if (ctx_dft != nullptr) {
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
    }

    it->second.last_used_epoch_ms = next_timestamp_ms_locked();
    hits_++;
    persist_index_locked();

    if (out_tokens != nullptr) {
        *out_tokens = std::move(loaded_tokens);
    }
    if (out_dft_restored != nullptr) {
        *out_dft_restored = dft_restored;
    }
    if (out_capture) {
        if (!dft_restored) capture.draft.clear();
        *out_capture = std::move(capture);
    }
    return true;
}

bool llama_kv_snapshot_store::remove_snapshot(const std::string & key) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_ || !is_valid_hex_key(key)) {
        return false;
    }
    if (entries_.find(key) == entries_.end()) {
        return false;
    }
    remove_entry_and_file_locked(key, /*count_as_corrupt=*/false);
    persist_index_locked();
    return true;
}

size_t llama_kv_snapshot_store::evict_to_budget(uint64_t target_max_bytes, size_t target_max_entries) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_) {
        return 0;
    }
    const uint64_t eff_bytes   = (target_max_bytes   == (std::numeric_limits<uint64_t>::max)()) ? max_bytes_   : target_max_bytes;
    const size_t   eff_entries = (target_max_entries == (std::numeric_limits<size_t>::max)())   ? max_entries_ : target_max_entries;
    const size_t evicted = evict_to_budget_locked(eff_bytes, eff_entries, "");
    if (evicted > 0) {
        persist_index_locked();
    }
    return evicted;
}

void llama_kv_snapshot_store::clear_all() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_) {
        return;
    }
    std::vector<std::string> keys;
    keys.reserve(entries_.size());
    for (const auto & kv : entries_) {
        keys.push_back(kv.first);
    }
    for (const auto & k : keys) {
        remove_entry_and_file_locked(k, /*count_as_corrupt=*/false);
    }
    sweep_orphans_locked();
    persist_index_locked();
}

llama_kv_snapshot_stats llama_kv_snapshot_store::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    llama_kv_snapshot_stats st;
    st.total_bytes     = total_bytes_;
    st.max_bytes       = max_bytes_;
    st.entry_count     = entries_.size();
    st.max_entries     = max_entries_;
    st.hits            = hits_;
    st.misses          = misses_;
    st.saves           = saves_;
    st.evictions       = evictions_;
    st.corrupt_removed = corrupt_removed_;
    return st;
}

std::vector<llama_kv_snapshot_entry_info> llama_kv_snapshot_store::list_entries() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<llama_kv_snapshot_entry_info> out;
    out.reserve(entries_.size());
    for (const auto & kv : entries_) {
        const auto & r = kv.second;
        llama_kv_snapshot_entry_info info;
        info.key                = r.key;
        info.spec_hash          = r.spec_hash;
        info.n_ctx              = r.n_ctx;
        info.type_k             = r.type_k;
        info.type_v             = r.type_v;
        info.n_tokens           = r.n_tokens;
        info.size_bytes         = r.size_bytes;
        info.dft_spec_hash      = r.dft_spec_hash;
        info.dft_n_ctx          = r.dft_n_ctx;
        info.dft_type_k         = r.dft_type_k;
        info.dft_type_v         = r.dft_type_v;
        info.dft_size_bytes     = r.dft_size_bytes;
        info.created_epoch_ms   = r.created_epoch_ms;
        info.last_used_epoch_ms = r.last_used_epoch_ms;
        out.push_back(std::move(info));
    }
    std::sort(out.begin(), out.end(), [](const llama_kv_snapshot_entry_info & a, const llama_kv_snapshot_entry_info & b) {
        if (a.last_used_epoch_ms != b.last_used_epoch_ms) {
            return a.last_used_epoch_ms > b.last_used_epoch_ms;
        }
        return a.key < b.key;
    });
    return out;
}
