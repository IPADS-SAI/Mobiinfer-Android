#include "moss_tts_runtime.h"

#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace moss_tts {

namespace {

constexpr size_t   kMaxReferenceSamplesPerChannel = 16u * 1000u * 1000u;
constexpr uint32_t kMaxReferenceSeconds           = 300u;
constexpr uint32_t kMaxWavChannels                = 8u;
constexpr int32_t  kMaxGenerationFrames           = 16384;

bool set_err(std::string * err, const std::string & msg) {
    if (err != nullptr) {
        *err = msg;
    }
    return false;
}

bool checked_mul_size(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

bool all_finite_f32(const float * data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

std::string trim_ascii(const std::string & s) {
    size_t start = 0;
    while (start < s.size() &&
           (s[start] == ' ' || s[start] == '\t' || s[start] == '\n' || s[start] == '\r' ||
            s[start] == '\f' || s[start] == '\v')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start &&
           (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\n' || s[end - 1] == '\r' ||
            s[end - 1] == '\f' || s[end - 1] == '\v')) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string normalize_template_field(const std::string & value) {
    const std::string trimmed = trim_ascii(value);
    return trimmed.empty() ? std::string("None") : trimmed;
}

std::string render_user_prompt_after_reference(const MossTtsPromptRequest & req) {
    const std::string tokens_str = (req.tokens >= 0) ? std::to_string(req.tokens) : std::string("None");
    std::string       out;
    out.reserve(256);
    out += "\n- Instruction:\n";
    out += normalize_template_field(req.instruction);
    out += "\n- Tokens:\n";
    out += tokens_str;
    out += "\n- Quality:\n";
    out += normalize_template_field(req.quality);
    out += "\n- Sound Event:\n";
    out += normalize_template_field(req.sound_event);
    out += "\n- Ambient Sound:\n";
    out += normalize_template_field(req.ambient_sound);
    out += "\n- Language:\n";
    out += normalize_template_field(req.language);
    out += "\n- Text:\n";
    return out;
}

struct FileCloser {
    void operator()(std::FILE * f) const noexcept {
        if (f != nullptr) {
            std::fclose(f);
        }
    }
};

struct GgufDeleter {
    void operator()(gguf_context * ctx) const noexcept {
        if (ctx != nullptr) {
            gguf_free(ctx);
        }
    }
};

struct GgmlCtxDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct LlamaModelDeleter {
    void operator()(llama_model * m) const noexcept {
        if (m != nullptr) {
            llama_model_free(m);
        }
    }
};

struct LlamaContextDeleter {
    void operator()(llama_context * c) const noexcept {
        if (c != nullptr) {
            llama_free(c);
        }
    }
};

using UniqueFile         = std::unique_ptr<std::FILE, FileCloser>;
using UniqueGguf         = std::unique_ptr<gguf_context, GgufDeleter>;
using UniqueGgmlCtx      = std::unique_ptr<ggml_context, GgmlCtxDeleter>;
using UniqueLlamaModel   = std::unique_ptr<llama_model, LlamaModelDeleter>;
using UniqueLlamaContext = std::unique_ptr<llama_context, LlamaContextDeleter>;

bool file_seek_u64(std::FILE * fp, uint64_t offset) {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        return false;
    }
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

bool file_size_u64(std::FILE * fp, uint64_t & out_size) {
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        return false;
    }
    const __int64 pos = _ftelli64(fp);
    if (pos < 0) {
        return false;
    }
    out_size = static_cast<uint64_t>(pos);
    return _fseeki64(fp, 0, SEEK_SET) == 0;
#else
    if (fseeko(fp, 0, SEEK_END) != 0) {
        return false;
    }
    const off_t pos = ftello(fp);
    if (pos < 0) {
        return false;
    }
    out_size = static_cast<uint64_t>(pos);
    return fseeko(fp, 0, SEEK_SET) == 0;
#endif
}

// Lightweight CPU reader for token_embd.weight straight from the GGUF file (zero extra
// resident buffer copy; supports F32, F16, BF16, Q8_0, Q4_0, IQ4_NL, Q4_K, etc.).
struct TokenEmbeddingTable {
    std::string path;
    uint64_t    data_offset = 0;
    size_t      row_bytes   = 0;
    uint32_t    n_embd      = 0;
    int32_t     n_vocab     = 0;
    ggml_type   type        = GGML_TYPE_COUNT;

    bool init(const std::string & gguf_path, uint32_t expected_embd, std::string * err) {
        clear();
        UniqueFile fp(std::fopen(gguf_path.c_str(), "rb"));
        if (!fp) {
            return set_err(err, "failed to open GGUF for token_embd.weight: " + gguf_path);
        }
        uint64_t file_size = 0;
        if (!file_size_u64(fp.get(), file_size) || file_size == 0) {
            return set_err(err, "failed to determine GGUF file size for token_embd.weight");
        }

        ggml_context *   meta_raw = nullptr;
        gguf_init_params gparams{};
        gparams.no_alloc = true;
        gparams.ctx      = &meta_raw;

        UniqueGguf    ctx_gguf(gguf_init_from_file(gguf_path.c_str(), gparams));
        UniqueGgmlCtx meta_ctx(meta_raw);
        if (!ctx_gguf || !meta_ctx) {
            return set_err(err, "failed to parse GGUF header for token_embd.weight");
        }

        const int64_t tid = gguf_find_tensor(ctx_gguf.get(), "token_embd.weight");
        if (tid < 0) {
            return set_err(err, "missing token_embd.weight in MOSS-TTS GGUF");
        }
        ggml_tensor * t = ggml_get_tensor(meta_ctx.get(), "token_embd.weight");
        if (t == nullptr || ggml_n_dims(t) != 2 || t->ne[0] != static_cast<int64_t>(expected_embd) || t->ne[1] <= 0 ||
            t->ne[1] > std::numeric_limits<int32_t>::max()) {
            return set_err(err, "invalid token_embd.weight shape");
        }

        const ggml_type_traits * traits = ggml_get_type_traits(t->type);
        if (t->type != GGML_TYPE_F32 && (traits == nullptr || traits->to_float == nullptr)) {
            return set_err(err, "unsupported token_embd.weight dtype");
        }

        const size_t   rb      = ggml_row_size(t->type, t->ne[0]);
        const uint64_t d_off   = static_cast<uint64_t>(gguf_get_data_offset(ctx_gguf.get()));
        const uint64_t rel_off = static_cast<uint64_t>(gguf_get_tensor_offset(ctx_gguf.get(), tid));
        uint64_t       abs_off = 0;
        uint64_t       end_off = 0;
        size_t         tbytes  = 0;
        if (!checked_mul_size(static_cast<size_t>(t->ne[1]), rb, tbytes) ||
            !checked_add_u64(d_off, rel_off, abs_off) ||
            !checked_add_u64(abs_off, static_cast<uint64_t>(tbytes), end_off) ||
            end_off > file_size) {
            return set_err(err, "token_embd.weight exceeds GGUF file size");
        }

        path        = gguf_path;
        data_offset = abs_off;
        row_bytes   = rb;
        n_embd      = static_cast<uint32_t>(t->ne[0]);
        n_vocab     = static_cast<int32_t>(t->ne[1]);
        type        = t->type;
        return true;
    }

    void clear() {
        path.clear();
        data_offset = 0;
        row_bytes   = 0;
        n_embd      = 0;
        n_vocab     = 0;
        type        = GGML_TYPE_COUNT;
    }

    bool read_rows(const int32_t * token_ids, size_t n_tokens, float * dst, std::string * err) const {
        if (path.empty() || n_embd == 0 || n_vocab <= 0 || row_bytes == 0) {
            return set_err(err, "token embedding table is not initialized");
        }
        if (n_tokens == 0) {
            return true;
        }
        if (token_ids == nullptr || dst == nullptr) {
            return set_err(err, "null pointer passed to TokenEmbeddingTable::read_rows");
        }

        UniqueFile fp(std::fopen(path.c_str(), "rb"));
        if (!fp) {
            return set_err(err, "failed to open GGUF for token embedding lookup: " + path);
        }

        const ggml_type_traits * traits = (type == GGML_TYPE_F32) ? nullptr : ggml_get_type_traits(type);
        if (type != GGML_TYPE_F32 && (traits == nullptr || traits->to_float == nullptr)) {
            return set_err(err, "unsupported token_embd.weight dtype");
        }

        std::vector<uint8_t> raw_row(row_bytes);
        for (size_t i = 0; i < n_tokens; ++i) {
            const int32_t tid = token_ids[i];
            if (tid < 0 || tid >= n_vocab) {
                return set_err(err, "text token id " + std::to_string(tid) + " out of vocab range [0, " +
                                        std::to_string(n_vocab) + ")");
            }
            const uint64_t row_off = data_offset + static_cast<uint64_t>(tid) * static_cast<uint64_t>(row_bytes);
            if (!file_seek_u64(fp.get(), row_off)) {
                return set_err(err, "failed to seek to token embedding row");
            }
            if (std::fread(raw_row.data(), 1, row_bytes, fp.get()) != row_bytes) {
                return set_err(err, "failed to read token embedding row");
            }
            float * out_row = dst + i * static_cast<size_t>(n_embd);
            if (type == GGML_TYPE_F32) {
                std::memcpy(out_row, raw_row.data(), row_bytes);
            } else {
                traits->to_float(raw_row.data(), out_row, static_cast<int64_t>(n_embd));
            }
            if (!all_finite_f32(out_row, n_embd)) {
                return set_err(err, "non-finite (NaN/Inf) value in token_embd.weight row " + std::to_string(tid));
            }
        }
        return true;
    }
};

uint16_t read_le16(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t read_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

void write_le16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void write_le32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

} // namespace

// =============================================================================
// Public Utility Functions
// =============================================================================

bool build_moss_tts_prompt_input_ids(const MossLocalDepthConfig & cfg,
                                     const MossTtsPromptRequest & request,
                                     const MossTtsTokenizerFn &   tokenize_fn,
                                     std::vector<int32_t> &       out_input_ids,
                                     size_t &                     out_n_tokens,
                                     std::string *                err) {
    out_input_ids.clear();
    out_n_tokens = 0;

    if (cfg.n_vq == 0) {
        return set_err(err, "invalid config: n_vq == 0");
    }
    if (!tokenize_fn) {
        return set_err(err, "null tokenize_fn provided to build_moss_tts_prompt_input_ids");
    }

    const size_t  n_vq     = static_cast<size_t>(cfg.n_vq);
    const size_t  n_cols   = n_vq + 1u;
    const int32_t pad_code = static_cast<int32_t>(cfg.audio_pad_token_id);

    std::vector<int32_t> rows;
    auto append_text_ids = [&](const std::vector<int32_t> & ids) {
        const size_t base = rows.size();
        rows.resize(base + ids.size() * n_cols, pad_code);
        for (size_t i = 0; i < ids.size(); ++i) {
            rows[base + i * n_cols] = ids[i];
        }
    };
    auto append_single_text_id = [&](int32_t id) {
        const size_t base = rows.size();
        rows.resize(base + n_cols, pad_code);
        rows[base] = id;
    };
    auto encode_and_append = [&](const std::string & s) -> bool {
        if (s.empty()) {
            return true;
        }
        std::vector<int32_t> ids;
        if (!tokenize_fn(s, ids, err)) {
            return false;
        }
        append_text_ids(ids);
        return true;
    };
    auto append_audio_rows = [&](const std::vector<int32_t> & codes_fm, int32_t slot_token_id) -> bool {
        if (codes_fm.size() % n_vq != 0) {
            return set_err(err, "audio codes length is not a multiple of n_vq");
        }
        const size_t n_frames = codes_fm.size() / n_vq;
        for (size_t t = 0; t < n_frames; ++t) {
            const size_t base = rows.size();
            rows.resize(base + n_cols, pad_code);
            rows[base] = slot_token_id;
            for (size_t k = 0; k < n_vq; ++k) {
                const int32_t code = codes_fm[t * n_vq + k];
                if (code != pad_code) {
                    const uint32_t cb_sz = (k < cfg.audio_codebook_sizes.size()) ? cfg.audio_codebook_sizes[k]
                                                                                  : cfg.audio_vocab_size;
                    if (code < 0 || static_cast<uint32_t>(code) >= cb_sz) {
                        return set_err(err, "audio code out of range in prompt audio rows");
                    }
                }
                rows[base + 1u + k] = code;
            }
        }
        return true;
    };

    // _user_prompt_prefix_ids():
    //   [im_start_token_id] + encode("user\n") + encode("<user_inst>\n- Reference(s):\n")
    if (request.mode == MossTtsPromptMode::GENERATION && !request.continuation_audio_codes.empty()) {
        return set_err(err, "continuation_audio_codes cannot be set in GENERATION mode");
    }
    if (request.mode == MossTtsPromptMode::CONTINUATION && !request.reference_audio_codes.empty()) {
        return set_err(err, "reference_audio_codes cannot be set in CONTINUATION mode");
    }

    append_single_text_id(cfg.im_start_token_id);
    if (!encode_and_append("user\n") || !encode_and_append("<user_inst>\n- Reference(s):\n")) {
        return false;
    }

    if (request.mode == MossTtsPromptMode::GENERATION && !request.reference_audio_codes.empty()) {
        for (const auto & ref_codes : request.reference_audio_codes) {
            append_single_text_id(cfg.audio_start_token_id);
            if (!append_audio_rows(ref_codes, cfg.audio_user_slot_token_id)) {
                return false;
            }
            append_single_text_id(cfg.audio_end_token_id);
        }
    } else {
        if (!encode_and_append("None")) {
            return false;
        }
    }

    // _user_prompt_after_reference_ids() + encode(text)
    if (!encode_and_append(render_user_prompt_after_reference(request))) {
        return false;
    }
    if (!encode_and_append(request.text)) {
        return false;
    }

    // _assistant_prompt_prefix_ids():
    //   encode("\n</user_inst>") + [im_end] + encode("\n") + [im_start] + encode("assistant\n")
    if (!encode_and_append("\n</user_inst>")) {
        return false;
    }
    append_single_text_id(cfg.im_end_token_id);
    if (!encode_and_append("\n")) {
        return false;
    }
    append_single_text_id(cfg.im_start_token_id);
    if (!encode_and_append("assistant\n")) {
        return false;
    }

    // Trailing audio_start token
    append_single_text_id(cfg.audio_start_token_id);

    // Continuation mode appends assistant-slot prompt audio rows right after <|audio_start|>.
    if (request.mode == MossTtsPromptMode::CONTINUATION && !request.continuation_audio_codes.empty()) {
        if (!append_audio_rows(request.continuation_audio_codes, cfg.audio_assistant_slot_token_id)) {
            return false;
        }
    }

    out_n_tokens  = rows.size() / n_cols;
    out_input_ids = std::move(rows);
    return true;
}

bool sample_next_token(const float *                logits,
                       size_t                       vocab_size,
                       bool                         do_sample,
                       float                        temperature,
                       int32_t                      top_k,
                       float                        top_p,
                       const std::vector<int32_t> * previous_tokens,
                       float                        repetition_penalty,
                       std::mt19937_64 &            rng,
                       int32_t &                    out_token,
                       std::string *                err) {
    if (logits == nullptr || vocab_size == 0) {
        return set_err(err, "empty logits passed to sample_next_token");
    }
    if (vocab_size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return set_err(err, "vocab_size exceeds int32 range");
    }
    if (!all_finite_f32(logits, vocab_size)) {
        return set_err(err, "non-finite (NaN/Inf) logits passed to sample_next_token");
    }
    if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) {
        return set_err(err, "repetition_penalty must be finite and > 0");
    }

    std::vector<float> scores(logits, logits + vocab_size);

    // 1. Repetition penalty on unique previously generated token IDs (matches HF / modeling_moss_tts.py).
    if (previous_tokens != nullptr && !previous_tokens->empty() && repetition_penalty != 1.0f) {
        std::unordered_set<int32_t> unique_ids;
        unique_ids.reserve(previous_tokens->size());
        for (int32_t tid : *previous_tokens) {
            if (tid >= 0 && static_cast<size_t>(tid) < vocab_size) {
                unique_ids.insert(tid);
            }
        }
        for (int32_t tid : unique_ids) {
            float & s = scores[static_cast<size_t>(tid)];
            s         = (s < 0.0f) ? (s * repetition_penalty) : (s / repetition_penalty);
            if (!std::isfinite(s)) {
                return set_err(err, "non-finite score after repetition_penalty");
            }
        }
    }

    // 2. Greedy argmax
    if (!do_sample) {
        size_t best_idx = 0;
        float  best_val = scores[0];
        for (size_t i = 1; i < vocab_size; ++i) {
            if (scores[i] > best_val) {
                best_val = scores[i];
                best_idx = i;
            }
        }
        out_token = static_cast<int32_t>(best_idx);
        return true;
    }

    // 3. Validate stochastic sampling parameters
    if (!std::isfinite(temperature) || temperature <= 0.0f) {
        return set_err(err, "temperature must be finite and > 0 when do_sample=true");
    }
    if (top_k < 0) {
        return set_err(err, "top_k must be >= 0");
    }
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
        return set_err(err, "top_p must be in (0, 1]");
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);
    std::vector<double> scaled(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        scaled[i] = static_cast<double>(scores[i]) * inv_temp;
        if (!std::isfinite(scaled[i])) {
            return set_err(err, "non-finite score after temperature scaling");
        }
    }

    // Build descending sorted index list (stable tie-breaking by smaller token id).
    std::vector<size_t> order(vocab_size);
    std::iota(order.begin(), order.end(), static_cast<size_t>(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scaled[a] > scaled[b]; });

    // Top-k filtering: keep all elements >= kth largest score (exact match to PyTorch scores < kth mask).
    size_t keep_count = vocab_size;
    if (top_k > 0 && static_cast<size_t>(top_k) < vocab_size) {
        const double kth = scaled[order[static_cast<size_t>(top_k) - 1u]];
        keep_count       = static_cast<size_t>(top_k);
        while (keep_count < vocab_size && scaled[order[keep_count]] >= kth) {
            ++keep_count;
        }
    }

    // Softmax over top-k kept candidates (double precision for numerical stability).
    const double max_s = scaled[order[0]];
    std::vector<double> probs(keep_count, 0.0);
    double sum_exp = 0.0;
    for (size_t i = 0; i < keep_count; ++i) {
        probs[i] = std::exp(scaled[order[i]] - max_s);
        sum_exp += probs[i];
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0) {
        return set_err(err, "degenerate probability distribution in sample_next_token");
    }
    for (double & p : probs) {
        p /= sum_exp;
    }

    // Top-p (nucleus) filtering matching modeling_moss_tts.py:
    //   cumulative_probs > top_p, shifted right by 1, index 0 always kept.
    if (top_p < 1.0f) {
        double cumsum = 0.0;
        size_t cutoff = keep_count;
        for (size_t i = 0; i < keep_count; ++i) {
            cumsum += probs[i];
            if (cumsum > static_cast<double>(top_p)) {
                cutoff = std::max<size_t>(1u, i + 1u);
                break;
            }
        }
        keep_count = cutoff;
        double renorm = 0.0;
        for (size_t i = 0; i < keep_count; ++i) {
            renorm += probs[i];
        }
        if (!std::isfinite(renorm) || renorm <= 0.0) {
            out_token = static_cast<int32_t>(order[0]);
            return true;
        }
        for (size_t i = 0; i < keep_count; ++i) {
            probs[i] /= renorm;
        }
    }

    // Categorical draw from [0, 1)
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng);
    double acc = 0.0;
    size_t chosen = keep_count - 1u;
    for (size_t i = 0; i < keep_count; ++i) {
        acc += probs[i];
        if (u < acc) {
            chosen = i;
            break;
        }
    }

    out_token = static_cast<int32_t>(order[chosen]);
    return true;
}

bool prepare_reference_audio(const float *        pcm_planar,
                             uint32_t             num_channels,
                             size_t               n_samples_per_channel,
                             uint32_t             sample_rate,
                             uint32_t             target_sample_rate,
                             std::vector<float> & out_stereo_planar,
                             size_t &             out_samples_per_channel,
                             float                target_dbfs,
                             float                min_gain_db,
                             float                max_gain_db,
                             std::string *        err) {
    out_stereo_planar.clear();
    out_samples_per_channel = 0;

    if (pcm_planar == nullptr || num_channels == 0 || n_samples_per_channel == 0) {
        return set_err(err, "empty or null reference audio");
    }
    if (sample_rate == 0 || target_sample_rate == 0) {
        return set_err(err, "invalid reference or target sample_rate");
    }
    if (!std::isfinite(target_dbfs) || !std::isfinite(min_gain_db) || !std::isfinite(max_gain_db) ||
        min_gain_db > max_gain_db) {
        return set_err(err, "invalid loudness normalization parameters");
    }
    if (static_cast<uint64_t>(n_samples_per_channel) >
        static_cast<uint64_t>(sample_rate) * static_cast<uint64_t>(kMaxReferenceSeconds)) {
        return set_err(err, "reference audio exceeds maximum allowed duration");
    }

    size_t total_in = 0;
    if (!checked_mul_size(static_cast<size_t>(num_channels), n_samples_per_channel, total_in)) {
        return set_err(err, "reference audio size overflow");
    }
    if (!all_finite_f32(pcm_planar, total_in)) {
        return set_err(err, "non-finite (NaN/Inf) sample in reference audio");
    }

    // Compute resampled sample count with overflow check.
    size_t out_n = n_samples_per_channel;
    if (sample_rate != target_sample_rate) {
        const uint64_t src_sr = static_cast<uint64_t>(sample_rate);
        const uint64_t dst_sr = static_cast<uint64_t>(target_sample_rate);
        if (static_cast<uint64_t>(n_samples_per_channel) >
            (static_cast<uint64_t>(kMaxReferenceSamplesPerChannel) * src_sr) / dst_sr) {
            return set_err(err, "resampled reference audio exceeds sample cap");
        }
        out_n = static_cast<size_t>((static_cast<uint64_t>(n_samples_per_channel) * dst_sr + src_sr - 1u) / src_sr);
    }
    if (out_n == 0 || out_n > kMaxReferenceSamplesPerChannel) {
        return set_err(err, "invalid resampled reference sample count");
    }

    // Stereo conversion (1ch -> duplicate L/R; >=2ch -> take first 2 channels) + linear resample.
    size_t out_total = 0;
    if (!checked_mul_size(static_cast<size_t>(2u), out_n, out_total)) {
        return set_err(err, "stereo reference buffer size overflow");
    }
    std::vector<float> stereo(out_total, 0.0f);

    for (size_t ch = 0; ch < 2u; ++ch) {
        const size_t  src_ch  = (num_channels == 1u) ? 0u : ch;
        const float * src_ptr = pcm_planar + src_ch * n_samples_per_channel;
        float *       dst_ptr = stereo.data() + ch * out_n;

        if (sample_rate == target_sample_rate) {
            std::memcpy(dst_ptr, src_ptr, out_n * sizeof(float));
        } else if (n_samples_per_channel == 1u) {
            std::fill(dst_ptr, dst_ptr + out_n, src_ptr[0]);
        } else {
            const double step = static_cast<double>(sample_rate) / static_cast<double>(target_sample_rate);
            for (size_t i = 0; i < out_n; ++i) {
                const double pos  = static_cast<double>(i) * step;
                const size_t i0   = std::min<size_t>(static_cast<size_t>(pos), n_samples_per_channel - 1u);
                const size_t i1   = std::min<size_t>(i0 + 1u, n_samples_per_channel - 1u);
                const float  frac = static_cast<float>(pos - static_cast<double>(i0));
                dst_ptr[i]        = src_ptr[i0] + (src_ptr[i1] - src_ptr[i0]) * frac;
            }
        }
    }

    // Loudness normalization matching MossTTSLocalProcessor.loudness_normalize:
    //   current_dbfs = 10 * log10(mean(wav^2) + 1e-9)
    //   gain = clamp(target_dbfs - current_dbfs, min_gain_db, max_gain_db)
    //   wav *= 10^(gain / 20)
    double sum_sq = 0.0;
    for (float v : stereo) {
        const double dv = static_cast<double>(v);
        sum_sq += dv * dv;
    }
    const double mean_sq      = sum_sq / static_cast<double>(stereo.size());
    const double current_dbfs = 10.0 * std::log10(mean_sq + 1e-9);
    const double gain_db      = std::max<double>(
        static_cast<double>(min_gain_db),
        std::min<double>(static_cast<double>(target_dbfs) - current_dbfs, static_cast<double>(max_gain_db)));
    const float scale = static_cast<float>(std::pow(10.0, gain_db / 20.0));
    for (float & v : stereo) {
        v *= scale;
    }
    if (!all_finite_f32(stereo.data(), stereo.size())) {
        return set_err(err, "non-finite value after reference loudness normalization");
    }

    out_stereo_planar       = std::move(stereo);
    out_samples_per_channel = out_n;
    return true;
}

bool write_wav_i16(const std::string & path,
                   const float *       pcm_planar,
                   uint32_t            num_channels,
                   size_t              n_samples_per_channel,
                   uint32_t            sample_rate,
                   std::string *       err) {
    if (path.empty()) {
        return set_err(err, "empty WAV output path");
    }
    if (num_channels == 0 || num_channels > kMaxWavChannels || sample_rate == 0) {
        return set_err(err, "invalid WAV channel count or sample rate");
    }
    if (n_samples_per_channel > 0 && pcm_planar == nullptr) {
        return set_err(err, "null PCM buffer for non-empty WAV write");
    }

    size_t total_samples = 0;
    if (!checked_mul_size(static_cast<size_t>(num_channels), n_samples_per_channel, total_samples)) {
        return set_err(err, "WAV sample count overflow");
    }
    if (total_samples > 0 && !all_finite_f32(pcm_planar, total_samples)) {
        return set_err(err, "refusing to write non-finite (NaN/Inf) samples to WAV");
    }

    size_t data_bytes_sz = 0;
    if (!checked_mul_size(total_samples, sizeof(int16_t), data_bytes_sz) ||
        data_bytes_sz > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 36u)) {
        return set_err(err, "WAV payload exceeds 32-bit RIFF size limit");
    }

    const uint32_t data_bytes  = static_cast<uint32_t>(data_bytes_sz);
    const uint32_t chunk_size  = 36u + data_bytes;
    const uint16_t block_align = static_cast<uint16_t>(num_channels * 2u);
    if (sample_rate > std::numeric_limits<uint32_t>::max() / static_cast<uint32_t>(block_align)) {
        return set_err(err, "WAV byte_rate overflows 32-bit RIFF header");
    }
    const uint32_t byte_rate = sample_rate * static_cast<uint32_t>(block_align);

    uint8_t header[44];
    std::memcpy(header + 0, "RIFF", 4);
    write_le32(header + 4, chunk_size);
    std::memcpy(header + 8, "WAVE", 4);
    std::memcpy(header + 12, "fmt ", 4);
    write_le32(header + 16, 16u);
    write_le16(header + 20, 1u); // PCM
    write_le16(header + 22, static_cast<uint16_t>(num_channels));
    write_le32(header + 24, sample_rate);
    write_le32(header + 28, byte_rate);
    write_le16(header + 32, block_align);
    write_le16(header + 34, 16u); // 16-bit
    std::memcpy(header + 36, "data", 4);
    write_le32(header + 40, data_bytes);

    UniqueFile fp(std::fopen(path.c_str(), "wb"));
    if (!fp) {
        return set_err(err, "failed to create WAV file: " + path);
    }
    if (std::fwrite(header, 1, sizeof(header), fp.get()) != sizeof(header)) {
        return set_err(err, "failed to write WAV header: " + path);
    }

    constexpr size_t     kBlockFrames = 4096u;
    std::vector<uint8_t> out_buf(kBlockFrames * static_cast<size_t>(num_channels) * sizeof(int16_t));

    size_t pos = 0;
    while (pos < n_samples_per_channel) {
        const size_t n = std::min(kBlockFrames, n_samples_per_channel - pos);
        size_t       w = 0;
        for (size_t t = 0; t < n; ++t) {
            for (uint32_t ch = 0; ch < num_channels; ++ch) {
                const float   v = std::max(-1.0f, std::min(1.0f, pcm_planar[ch * n_samples_per_channel + pos + t]));
                const int32_t q = static_cast<int32_t>(std::lrint(static_cast<double>(v) * 32767.0));
                const int16_t s = static_cast<int16_t>(std::max<int32_t>(-32768, std::min<int32_t>(32767, q)));
                write_le16(out_buf.data() + w, static_cast<uint16_t>(s));
                w += 2u;
            }
        }
        if (std::fwrite(out_buf.data(), 1, w, fp.get()) != w) {
            return set_err(err, "failed to write WAV audio data: " + path);
        }
        pos += n;
    }

    if (std::fflush(fp.get()) != 0) {
        return set_err(err, "failed to flush WAV file: " + path);
    }
    return true;
}

bool read_wav_f32(const std::string &  path,
                  std::vector<float> & out_pcm_planar,
                  uint32_t &           out_num_channels,
                  size_t &             out_n_samples_per_channel,
                  uint32_t &           out_sample_rate,
                  std::string *        err) {
    out_pcm_planar.clear();
    out_num_channels          = 0;
    out_n_samples_per_channel = 0;
    out_sample_rate           = 0;

    if (path.empty()) {
        return set_err(err, "empty WAV input path");
    }
    UniqueFile fp(std::fopen(path.c_str(), "rb"));
    if (!fp) {
        return set_err(err, "failed to open WAV file: " + path);
    }
    uint64_t file_size = 0;
    if (!file_size_u64(fp.get(), file_size) || file_size < 44u) {
        return set_err(err, "WAV file is too small or unreadable: " + path);
    }

    uint8_t riff[12];
    if (std::fread(riff, 1, sizeof(riff), fp.get()) != sizeof(riff) ||
        std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        return set_err(err, "invalid RIFF/WAVE header: " + path);
    }

    bool     have_fmt        = false;
    bool     have_data       = false;
    uint16_t audio_format    = 0;
    uint16_t num_channels    = 0;
    uint32_t sample_rate     = 0;
    uint16_t bits_per_sample = 0;
    uint64_t data_offset     = 0;
    uint32_t data_size       = 0;
    uint64_t cursor          = 12u;

    while (cursor + 8u <= file_size) {
        uint8_t chdr[8];
        if (!file_seek_u64(fp.get(), cursor) || std::fread(chdr, 1, 8, fp.get()) != 8u) {
            return set_err(err, "truncated WAV chunk header: " + path);
        }
        const uint32_t csize = read_le32(chdr + 4);
        uint64_t       cend  = 0;
        if (!checked_add_u64(cursor + 8u, static_cast<uint64_t>(csize), cend) || cend > file_size) {
            return set_err(err, "WAV chunk extends past EOF: " + path);
        }

        if (std::memcmp(chdr, "fmt ", 4) == 0) {
            if (csize < 16u) {
                return set_err(err, "invalid WAV fmt chunk size");
            }
            uint8_t fmt[16];
            if (std::fread(fmt, 1, 16, fp.get()) != 16u) {
                return set_err(err, "failed to read WAV fmt chunk");
            }
            audio_format    = read_le16(fmt + 0);
            num_channels    = read_le16(fmt + 2);
            sample_rate     = read_le32(fmt + 4);
            bits_per_sample = read_le16(fmt + 14);
            have_fmt        = true;
            if (have_fmt && have_data) {
                break;
            }
        } else if (std::memcmp(chdr, "data", 4) == 0) {
            data_offset = cursor + 8u;
            data_size   = csize;
            have_data   = true;
            if (have_fmt && have_data) {
                break;
            }
        }

        const uint64_t pad = (csize & 1u) ? 1u : 0u;
        if (!checked_add_u64(cend, pad, cursor)) {
            return set_err(err, "WAV cursor overflow");
        }
    }

    if (!have_fmt || !have_data) {
        return set_err(err, "WAV file missing fmt or data chunk: " + path);
    }
    if (audio_format != 1u || bits_per_sample != 16u) {
        return set_err(err, "only 16-bit PCM WAV files are supported");
    }
    if (num_channels == 0 || num_channels > kMaxWavChannels || sample_rate == 0) {
        return set_err(err, "unsupported WAV channel count or sample rate");
    }
    const uint32_t frame_bytes = static_cast<uint32_t>(num_channels) * 2u;
    if ((data_size % frame_bytes) != 0u) {
        return set_err(err, "WAV data size is not aligned to channel frame size");
    }

    const size_t n_frames = static_cast<size_t>(data_size / frame_bytes);
    if (n_frames > kMaxReferenceSamplesPerChannel) {
        return set_err(err, "WAV file exceeds maximum sample count");
    }
    size_t total_samples = 0;
    if (!checked_mul_size(static_cast<size_t>(num_channels), n_frames, total_samples)) {
        return set_err(err, "WAV decoded buffer size overflow");
    }

    if (!file_seek_u64(fp.get(), data_offset)) {
        return set_err(err, "failed to seek to WAV data chunk");
    }
    std::vector<uint8_t> raw(data_size);
    if (data_size > 0 && std::fread(raw.data(), 1, data_size, fp.get()) != data_size) {
        return set_err(err, "failed to read WAV PCM payload");
    }

    std::vector<float> planar(total_samples, 0.0f);
    for (size_t t = 0; t < n_frames; ++t) {
        for (uint16_t ch = 0; ch < num_channels; ++ch) {
            const size_t   byte_off = (t * static_cast<size_t>(num_channels) + static_cast<size_t>(ch)) * 2u;
            const int16_t  s        = static_cast<int16_t>(read_le16(raw.data() + byte_off));
            planar[static_cast<size_t>(ch) * n_frames + t] = static_cast<float>(s) / 32768.0f;
        }
    }

    out_pcm_planar            = std::move(planar);
    out_num_channels          = num_channels;
    out_n_samples_per_channel = n_frames;
    out_sample_rate           = sample_rate;
    return true;
}

// =============================================================================
// MossTtsRuntime Implementation
// =============================================================================

struct MossTtsRuntime::Impl {
    bool                 loaded          = false;
    uint32_t             global_n_embd   = 0;
    uint32_t             n_ctx           = 2048;
    uint32_t             n_batch         = 512;
    int32_t              n_vocab         = 0;
    UniqueLlamaModel     global_model;
    UniqueLlamaContext   global_ctx;
    const llama_vocab *  vocab = nullptr;
    TokenEmbeddingTable  token_embd;
    std::vector<float>   cached_assistant_slot_embd;

    MossLocalDepth local_depth;

    MossAudioCodec audio_decoder;
    MossAudioCodec audio_encoder;
    bool           encoder_shares_decoder = false;

    void clear() {
        loaded = false;
        cached_assistant_slot_embd.clear();
        token_embd.clear();
        local_depth.unload();
        audio_encoder.unload();
        audio_decoder.unload();
        encoder_shares_decoder = false;
        vocab                  = nullptr;
        global_ctx.reset();
        global_model.reset();
        global_n_embd = 0;
        n_vocab       = 0;
    }

    MossAudioCodec * active_encoder() {
        if (audio_encoder.is_loaded() && audio_encoder.has_encoder()) {
            return &audio_encoder;
        }
        if (encoder_shares_decoder && audio_decoder.is_loaded() && audio_decoder.has_encoder()) {
            return &audio_decoder;
        }
        return nullptr;
    }

    const MossAudioCodec * active_encoder() const {
        if (audio_encoder.is_loaded() && audio_encoder.has_encoder()) {
            return &audio_encoder;
        }
        if (encoder_shares_decoder && audio_decoder.is_loaded() && audio_decoder.has_encoder()) {
            return &audio_decoder;
        }
        return nullptr;
    }

    bool load_all(const std::string &          tts_gguf_path,
                  const std::string &          decoder_gguf_path,
                  const std::string &          encoder_gguf_path,
                  const MossTtsRuntimeParams & params,
                  std::string *                err) {
        if (tts_gguf_path.empty()) {
            return set_err(err, "empty MOSS-TTS GGUF path");
        }
        if (params.n_ctx == 0 || params.n_batch == 0) {
            return set_err(err, "n_ctx and n_batch must be > 0");
        }

        // 1. Load Local Depth Transformer & validate moss_tts.* metadata first (fast fail-closed).
        MossLocalDepthParams lparams{};
        lparams.n_threads = std::max(1, params.n_threads);
        lparams.backend   = params.local_backend;
        lparams.kv_type   = params.local_kv_type;
        if (!local_depth.load(tts_gguf_path, lparams, err)) {
            return false;
        }

        const auto & lcfg = local_depth.config();
        if (lcfg.local_text_head_mode != "binary") {
            return set_err(err, "MossTtsRuntime currently supports binary local_text_head_mode (v1.5)");
        }

        // 2. Load Global Qwen3 backbone via llama.cpp with partial_load=true (skips sibling moss_tts.* tensors
        //    and skips redundant 389M lm_head via moss_tts.global.skip_lm_head=true in qwen3.cpp).
        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers       = params.n_gpu_layers;
        mparams.use_mmap           = params.use_mmap;
        mparams.partial_load       = true;

        global_model.reset(llama_model_load_from_file(tts_gguf_path.c_str(), mparams));
        if (!global_model) {
            return set_err(err, "failed to load Global Qwen3 backbone from GGUF: " + tts_gguf_path);
        }

        const int32_t model_embd = llama_model_n_embd(global_model.get());
        if (model_embd <= 0 || static_cast<uint32_t>(model_embd) != lcfg.embedding_length) {
            return set_err(err, "Global Backbone embedding_length does not match Local Depth embedding_length");
        }
        global_n_embd = static_cast<uint32_t>(model_embd);

        vocab   = llama_model_get_vocab(global_model.get());
        n_vocab = vocab != nullptr ? llama_vocab_n_tokens(vocab) : 0;
        if (vocab == nullptr || n_vocab <= 0) {
            return set_err(err, "Global Qwen3 model missing vocabulary");
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx                = params.n_ctx;
        cparams.n_batch              = std::min(params.n_ctx, params.n_batch);
        cparams.n_ubatch             = std::min(cparams.n_batch, params.n_ubatch > 0 ? params.n_ubatch : cparams.n_batch);
        cparams.n_seq_max            = 1;
        cparams.n_threads            = std::max(1, params.n_threads);
        cparams.n_threads_batch      = std::max(1, params.n_threads);
        cparams.embeddings           = true;
        cparams.pooling_type         = LLAMA_POOLING_TYPE_NONE;
        cparams.attention_type       = LLAMA_ATTENTION_TYPE_CAUSAL;
        cparams.offload_kqv          = (params.n_gpu_layers != 0);
        cparams.no_perf              = true;

        global_ctx.reset(llama_init_from_model(global_model.get(), cparams));
        if (!global_ctx) {
            return set_err(err, "failed to create Global Qwen3 llama_context (embeddings/hidden-state mode)");
        }
        // Switch to masked hidden-state extraction so multi-token prefill only computes and
        // copies the final token's output row instead of all tokens in the batch.
        llama_set_embeddings(global_ctx.get(), false);
        llama_set_embeddings_masked(global_ctx.get(), true);
        n_ctx   = llama_n_ctx(global_ctx.get());
        n_batch = llama_n_batch(global_ctx.get());

        // 3. Initialize CPU-side token_embd.weight reader and cache the assistant slot embedding.
        if (!token_embd.init(tts_gguf_path, global_n_embd, err)) {
            return false;
        }
        if (lcfg.audio_assistant_slot_token_id < 0 || lcfg.audio_assistant_slot_token_id >= token_embd.n_vocab) {
            return set_err(err, "audio_assistant_slot_token_id out of token_embd vocab range");
        }
        cached_assistant_slot_embd.resize(global_n_embd);
        if (!token_embd.read_rows(&lcfg.audio_assistant_slot_token_id, 1u, cached_assistant_slot_embd.data(), err)) {
            return false;
        }

        // 4. Optional Audio Decoder / Encoder GGUF loading via MossAudioCodec.
        MossAudioCodecParams codec_params{};
        codec_params.n_threads = std::max(1, params.n_threads);
        codec_params.backend   = params.codec_backend;
        codec_params.kv_type   = params.codec_kv_type;

        if (!decoder_gguf_path.empty()) {
            if (!audio_decoder.load(decoder_gguf_path, codec_params, err)) {
                return false;
            }
            if (!audio_decoder.has_decoder()) {
                return set_err(err, "decoder GGUF does not contain a decoder: " + decoder_gguf_path);
            }
            const auto & dcfg = audio_decoder.config();
            if (dcfg.num_channels == 0 || dcfg.num_channels > kMaxWavChannels) {
                return set_err(err, "audio decoder num_channels out of supported range");
            }
            if (dcfg.quantizer.num_quantizers < lcfg.n_vq) {
                return set_err(err, "audio decoder has fewer quantizers than MOSS-TTS n_vq");
            }
            for (uint32_t k = 0; k < lcfg.n_vq; ++k) {
                if (dcfg.quantizer.codebook_size < lcfg.audio_codebook_sizes[k]) {
                    return set_err(err, "audio decoder codebook_size is smaller than MOSS-TTS audio_codebook_sizes");
                }
            }
            if (encoder_gguf_path.empty() || encoder_gguf_path == decoder_gguf_path) {
                if (audio_decoder.has_encoder()) {
                    encoder_shares_decoder = true;
                }
            }
        }

        if (!encoder_gguf_path.empty() && !encoder_shares_decoder) {
            if (!audio_encoder.load(encoder_gguf_path, codec_params, err)) {
                return false;
            }
            if (!audio_encoder.has_encoder()) {
                return set_err(err, "encoder GGUF does not contain an encoder: " + encoder_gguf_path);
            }
        }

        if (const MossAudioCodec * enc = active_encoder(); enc != nullptr) {
            const auto & ecfg = enc->config();
            if (ecfg.num_channels != 2u) {
                return set_err(err, "audio encoder must be 2-channel stereo to match MOSS-TTS reference preprocessing");
            }
            if (ecfg.quantizer.num_quantizers < lcfg.n_vq) {
                return set_err(err, "audio encoder has fewer quantizers than MOSS-TTS n_vq");
            }
            for (uint32_t k = 0; k < lcfg.n_vq; ++k) {
                if (ecfg.quantizer.codebook_size == 0 || ecfg.quantizer.codebook_size > lcfg.audio_codebook_sizes[k]) {
                    return set_err(err, "audio encoder codebook_size exceeds MOSS-TTS audio_codebook_sizes");
                }
            }
        }

        loaded = true;
        return true;
    }

    bool tokenize_text(const std::string & text, std::vector<int32_t> & out_ids, std::string * err) const {
        out_ids.clear();
        if (!loaded || vocab == nullptr) {
            return set_err(err, "MossTtsRuntime is not loaded");
        }
        if (text.empty()) {
            return true;
        }
        if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return set_err(err, "input text length overflows int32");
        }
        const int32_t text_len = static_cast<int32_t>(text.size());
        try {
            const int32_t needed = llama_tokenize(vocab, text.data(), text_len, nullptr, 0,
                                                  /*add_special=*/false, /*parse_special=*/true);
            if (needed == 0) {
                return true;
            }
            if (needed == std::numeric_limits<int32_t>::min()) {
                return set_err(err, "tokenization count overflow");
            }
            const int32_t            count = (needed < 0) ? -needed : needed;
            std::vector<llama_token> tmp(static_cast<size_t>(count));
            const int32_t            got = llama_tokenize(vocab, text.data(), text_len, tmp.data(), count,
                                                          /*add_special=*/false, /*parse_special=*/true);
            if (got < 0) {
                return set_err(err, "llama_tokenize failed");
            }
            out_ids.resize(static_cast<size_t>(got));
            for (int32_t i = 0; i < got; ++i) {
                out_ids[static_cast<size_t>(i)] = static_cast<int32_t>(tmp[static_cast<size_t>(i)]);
            }
            return true;
        } catch (const std::exception & ex) {
            return set_err(err, std::string("llama_tokenize threw exception: ") + ex.what());
        }
    }

    bool build_fused_embeddings(const int32_t *      input_ids,
                                size_t               n_tokens,
                                std::vector<float> & out_embeds,
                                std::string *        err) const {
        const auto & lcfg   = local_depth.config();
        const size_t n_vq   = static_cast<size_t>(lcfg.n_vq);
        const size_t n_cols = n_vq + 1u;
        const size_t d      = static_cast<size_t>(global_n_embd);

        size_t total_floats = 0;
        if (!checked_mul_size(n_tokens, d, total_floats)) {
            return set_err(err, "fused embeddings buffer size overflow");
        }
        std::vector<int32_t> text_ids(n_tokens);
        for (size_t t = 0; t < n_tokens; ++t) {
            text_ids[t] = input_ids[t * n_cols];
        }

        std::vector<float> fused(total_floats, 0.0f);
        if (!token_embd.read_rows(text_ids.data(), n_tokens, fused.data(), err)) {
            return false;
        }
        for (size_t t = 0; t < n_tokens; ++t) {
            const int32_t * audio_row = input_ids + t * n_cols + 1u;
            if (!local_depth.add_audio_embeddings_to_row(audio_row, n_vq, fused.data() + t * d, err)) {
                return false;
            }
        }
        out_embeds = std::move(fused);
        return true;
    }

    bool decode_global_chunk(const float *        embd_rows,
                             int32_t              n_tokens,
                             int32_t              pos_start,
                             std::vector<float> & out_last_hidden,
                             std::string *        err) {
        if (n_tokens <= 0) {
            return set_err(err, "n_tokens must be positive");
        }
        if (pos_start < 0 || static_cast<uint64_t>(pos_start) + static_cast<uint64_t>(n_tokens) > n_ctx) {
            return set_err(err, "Global Qwen3 context length (n_ctx=" + std::to_string(n_ctx) + ") exceeded");
        }

        const size_t d = static_cast<size_t>(global_n_embd);
        llama_batch  batch = llama_batch_init(n_tokens, static_cast<int32_t>(d), 1);
        if (batch.embd == nullptr) {
            llama_batch_free(batch);
            return set_err(err, "llama_batch_init failed");
        }
        batch.n_tokens = n_tokens;
        std::memcpy(batch.embd, embd_rows, static_cast<size_t>(n_tokens) * d * sizeof(float));
        for (int32_t i = 0; i < n_tokens; ++i) {
            batch.pos[i]       = pos_start + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (i + 1 == n_tokens) ? 1 : 0; // embeddings_masked=true: extract only tail hidden state
        }

        const int ret = llama_decode(global_ctx.get(), batch);
        llama_batch_free(batch);
        if (ret != 0) {
            return set_err(err, "Global Qwen3 llama_decode failed with code " + std::to_string(ret));
        }

        const float * h = llama_get_embeddings_ith(global_ctx.get(), -1);
        if (h == nullptr) {
            return set_err(err, "llama_get_embeddings_ith(-1) returned null");
        }
        if (!all_finite_f32(h, d)) {
            return set_err(err, "non-finite (NaN/Inf) Global Qwen3 hidden state h_g");
        }
        out_last_hidden.assign(h, h + d);
        return true;
    }

    bool synthesize_from_input_ids(const int32_t *                   prompt_input_ids,
                                   size_t                            n_prompt_tokens,
                                   const MossTtsSamplingParams &     sampling,
                                   MossTtsSynthesisResult &          out_result,
                                   const MossTtsAudioChunkCallback & chunk_cb,
                                   const MossTtsCancelCallback &     cancel_cb,
                                   std::string *                     err) {
        out_result = {};
        if (!loaded) {
            return set_err(err, "MossTtsRuntime is not loaded");
        }
        if (prompt_input_ids == nullptr || n_prompt_tokens == 0) {
            return set_err(err, "empty prompt_input_ids");
        }
        if (sampling.max_new_frames <= 0 || sampling.max_new_frames > kMaxGenerationFrames) {
            return set_err(err, "max_new_frames must be in [1, " + std::to_string(kMaxGenerationFrames) + "]");
        }
        if (sampling.min_new_frames < 0) {
            return set_err(err, "min_new_frames must be >= 0");
        }
        if (sampling.chunk_frames <= 0 || sampling.first_chunk_frames < 0) {
            return set_err(err, "chunk_frames must be > 0 and first_chunk_frames >= 0");
        }

        const auto & lcfg   = local_depth.config();
        const size_t n_vq   = static_cast<size_t>(lcfg.n_vq);
        const size_t n_cols = n_vq + 1u;
        const size_t d      = static_cast<size_t>(global_n_embd);

        if (!sampling.channel_repetition_penalties.empty() &&
            sampling.channel_repetition_penalties.size() != n_vq) {
            return set_err(err, "channel_repetition_penalties size must equal n_vq");
        }

        if (n_prompt_tokens > static_cast<size_t>(n_ctx)) {
            return set_err(err, "prompt length exceeds Global Qwen3 n_ctx");
        }

        // Validate sampling parameters upfront before running Global prefill.
        if (!std::isfinite(sampling.audio_repetition_penalty) || sampling.audio_repetition_penalty <= 0.0f) {
            return set_err(err, "audio_repetition_penalty must be finite and > 0");
        }
        for (float p : sampling.channel_repetition_penalties) {
            if (!std::isfinite(p) || p <= 0.0f) {
                return set_err(err, "channel_repetition_penalties must be finite and > 0");
            }
        }
        if (sampling.do_sample) {
            if (!std::isfinite(sampling.text_temperature) || sampling.text_temperature <= 0.0f ||
                !std::isfinite(sampling.audio_temperature) || sampling.audio_temperature <= 0.0f ||
                sampling.text_top_k < 0 || sampling.audio_top_k < 0 ||
                !std::isfinite(sampling.text_top_p) || sampling.text_top_p <= 0.0f || sampling.text_top_p > 1.0f ||
                !std::isfinite(sampling.audio_top_p) || sampling.audio_top_p <= 0.0f || sampling.audio_top_p > 1.0f) {
                return set_err(err, "invalid stochastic sampling parameters");
            }
        }

        const bool want_decode = sampling.decode_audio && audio_decoder.is_loaded() && audio_decoder.has_decoder();
        MossTtsSynthesisResult tmp_result;
        tmp_result.sample_rate  = want_decode ? audio_decoder.config().sample_rate : lcfg.sampling_rate;
        tmp_result.num_channels = want_decode ? audio_decoder.config().num_channels : 2u;

        // Build fused prompt embeddings before resetting live state so invalid input fails cleanly.
        std::vector<float> prompt_embeds;
        if (!build_fused_embeddings(prompt_input_ids, n_prompt_tokens, prompt_embeds, err)) {
            return false;
        }

        tmp_result.prompt_input_ids.assign(prompt_input_ids, prompt_input_ids + n_prompt_tokens * n_cols);
        tmp_result.prompt_tokens = n_prompt_tokens;
        if (sampling.capture_trace) {
            tmp_result.global_inputs_embeds = prompt_embeds;
        }

        // Reset Global KV, Local Depth KV, and streaming Audio Decoder state for this request.
        llama_memory_clear(llama_get_memory(global_ctx.get()), true);
        local_depth.reset_kv();
        if (want_decode) {
            audio_decoder.reset_decoder();
        }

        // Prefill Global Qwen3 in <= n_batch chunks.
        std::vector<float> h_g;
        size_t             prefilled = 0;
        while (prefilled < n_prompt_tokens) {
            if (cancel_cb && cancel_cb()) {
                tmp_result.cancelled = true;
                out_result           = std::move(tmp_result);
                return true;
            }
            const size_t chunk = std::min<size_t>(static_cast<size_t>(n_batch), n_prompt_tokens - prefilled);
            if (!decode_global_chunk(prompt_embeds.data() + prefilled * d, static_cast<int32_t>(chunk),
                                     static_cast<int32_t>(prefilled), h_g, err)) {
                return false;
            }
            prefilled += chunk;
        }

        int32_t n_past = static_cast<int32_t>(n_prompt_tokens);

        std::mt19937_64                   rng(sampling.seed);
        std::vector<std::vector<int32_t>> channel_history(n_vq);
        std::vector<int32_t>              pending_decode_codes;
        size_t                            pending_decode_frames = 0;
        bool                              emitted_first_chunk   = false;
        bool                              emitted_final_chunk   = false;
        const size_t first_chunk_target =
            static_cast<size_t>(sampling.first_chunk_frames > 0 ? sampling.first_chunk_frames : sampling.chunk_frames);
        const size_t steady_chunk_target = static_cast<size_t>(sampling.chunk_frames);

        std::vector<std::vector<float>> acc_pcm_channels(tmp_result.num_channels);

        auto flush_audio_chunk = [&](bool is_final) -> bool {
            if (!want_decode || pending_decode_frames == 0) {
                return true;
            }
            std::vector<float> chunk_pcm;
            if (!audio_decoder.decode_chunk(pending_decode_codes.data(), pending_decode_frames, n_vq, chunk_pcm, err)) {
                return false;
            }
            const uint32_t n_ch     = audio_decoder.config().num_channels;
            const size_t   n_samp   = chunk_pcm.size() / static_cast<size_t>(n_ch);
            for (uint32_t c = 0; c < n_ch; ++c) {
                const float * src = chunk_pcm.data() + static_cast<size_t>(c) * n_samp;
                acc_pcm_channels[c].insert(acc_pcm_channels[c].end(), src, src + n_samp);
            }
            pending_decode_codes.clear();
            pending_decode_frames = 0;
            emitted_first_chunk   = true;
            if (is_final) {
                emitted_final_chunk = true;
            }

            if (chunk_cb && !chunk_cb(chunk_pcm.data(), n_ch, n_samp, is_final)) {
                tmp_result.cancelled = true;
            }
            return true;
        };

        std::vector<float>   text_logits;
        std::vector<float>   audio_logits;
        std::vector<float>   h_l;
        std::vector<int32_t> frame_codes(n_vq, 0);
        std::vector<float>   next_embd(d, 0.0f);

        const int32_t continue_id = (lcfg.local_text_candidate_ids.size() == 2u)
                                        ? static_cast<int32_t>(lcfg.local_text_candidate_ids[0])
                                        : lcfg.audio_assistant_slot_token_id;
        const int32_t stop_id = (lcfg.local_text_candidate_ids.size() == 2u)
                                    ? static_cast<int32_t>(lcfg.local_text_candidate_ids[1])
                                    : lcfg.audio_end_token_id;

        // 12.5 Hz synchronous frame loop (each frame = 1 Global step + 13 Local logits across 12 Local steps).
        for (int32_t frame = 0; frame < sampling.max_new_frames; ++frame) {
            if (cancel_cb && cancel_cb()) {
                tmp_result.cancelled = true;
                break;
            }

            // Local Step 0: h_g -> h_l0 -> binary text logits + audio channel 0 logits (reusing h_l0).
            if (!local_depth.step_initial(h_g.data(), text_logits, audio_logits,
                                          sampling.capture_trace ? &h_l : nullptr, err)) {
                return false;
            }

            // Enforce min_new_frames unconditionally without magic logit suppression;
            // text_logits finiteness was already verified inside local_depth.step_initial().
            int32_t text_choice = 0;
            if (sampling.force_all_frames || frame >= sampling.min_new_frames) {
                if (!sample_next_token(text_logits.data(), text_logits.size(), sampling.do_sample,
                                       sampling.text_temperature, sampling.text_top_k, sampling.text_top_p,
                                       /*previous_tokens=*/nullptr, 1.0f, rng, text_choice, err)) {
                    return false;
                }
            }
            const int32_t next_text_token = (text_choice == 0) ? continue_id : stop_id;

            if (!sampling.force_all_frames && next_text_token == stop_id) {
                tmp_result.stopped_by_eos = true;
                break;
            }

            if (sampling.capture_trace) {
                tmp_result.global_hidden_states.insert(tmp_result.global_hidden_states.end(), h_g.begin(), h_g.end());
                tmp_result.local_text_logits.insert(tmp_result.local_text_logits.end(), text_logits.begin(),
                                                    text_logits.end());
                tmp_result.local_text_token_ids.push_back(next_text_token);
                tmp_result.local_hidden_steps.insert(tmp_result.local_hidden_steps.end(), h_l.begin(), h_l.end());
            }

            // Sample audio channel 0 from step 0 logits.
            const float rep0 = sampling.channel_repetition_penalties.empty() ? sampling.audio_repetition_penalty
                                                                             : sampling.channel_repetition_penalties[0];
            int32_t a_tok = 0;
            if (!sample_next_token(audio_logits.data(), audio_logits.size(), sampling.do_sample,
                                   sampling.audio_temperature, sampling.audio_top_k, sampling.audio_top_p,
                                   &channel_history[0], rep0, rng, a_tok, err)) {
                return false;
            }
            frame_codes[0] = a_tok;
            channel_history[0].push_back(a_tok);
            if (sampling.capture_trace) {
                tmp_result.local_audio_logits.insert(tmp_result.local_audio_logits.end(), audio_logits.begin(),
                                                     audio_logits.end());
            }

            // Local Steps k = 1 .. n_vq - 1
            for (uint32_t ch = 1; ch < lcfg.n_vq; ++ch) {
                if (!local_depth.step_channel(ch, frame_codes[ch - 1u], audio_logits,
                                              sampling.capture_trace ? &h_l : nullptr, err)) {
                    return false;
                }
                const float rep_k = sampling.channel_repetition_penalties.empty()
                                        ? sampling.audio_repetition_penalty
                                        : sampling.channel_repetition_penalties[ch];
                if (!sample_next_token(audio_logits.data(), audio_logits.size(), sampling.do_sample,
                                       sampling.audio_temperature, sampling.audio_top_k, sampling.audio_top_p,
                                       &channel_history[ch], rep_k, rng, a_tok, err)) {
                    return false;
                }
                frame_codes[ch] = a_tok;
                channel_history[ch].push_back(a_tok);
                if (sampling.capture_trace) {
                    tmp_result.local_hidden_steps.insert(tmp_result.local_hidden_steps.end(), h_l.begin(), h_l.end());
                    tmp_result.local_audio_logits.insert(tmp_result.local_audio_logits.end(), audio_logits.begin(),
                                                         audio_logits.end());
                }
            }

            tmp_result.generated_codes.insert(tmp_result.generated_codes.end(), frame_codes.begin(), frame_codes.end());
            ++tmp_result.generated_frames;

            if (want_decode) {
                pending_decode_codes.insert(pending_decode_codes.end(), frame_codes.begin(), frame_codes.end());
                ++pending_decode_frames;
                const size_t target = emitted_first_chunk ? steady_chunk_target : first_chunk_target;
                if (pending_decode_frames >= target) {
                    const bool is_last_budget = (frame + 1 == sampling.max_new_frames);
                    if (!flush_audio_chunk(is_last_budget)) {
                        return false;
                    }
                    if (tmp_result.cancelled) {
                        break;
                    }
                }
            }

            // Feed next frame [audio_assistant_slot_token_id, a_0..a_{n_vq-1}] into Global Qwen3.
            if (frame + 1 < sampling.max_new_frames) {
                if (static_cast<uint32_t>(n_past) >= n_ctx) {
                    break;
                }
                std::memcpy(next_embd.data(), cached_assistant_slot_embd.data(), d * sizeof(float));
                if (!local_depth.add_audio_embeddings_to_row(frame_codes.data(), n_vq, next_embd.data(), err)) {
                    return false;
                }
                if (!decode_global_chunk(next_embd.data(), 1, n_past, h_g, err)) {
                    return false;
                }
                ++n_past;
            }
        }

        // Flush any remaining decoded audio frames unless cancelled.
        if (want_decode && !tmp_result.cancelled) {
            if (pending_decode_frames > 0) {
                if (!flush_audio_chunk(/*is_final=*/true)) {
                    return false;
                }
            } else if (chunk_cb && emitted_first_chunk && !emitted_final_chunk) {
                if (!chunk_cb(nullptr, tmp_result.num_channels, 0, /*is_final=*/true)) {
                    tmp_result.cancelled = true;
                }
            }
        }

        // Pack planar stereo output [num_channels, num_samples_per_channel].
        if (want_decode && !acc_pcm_channels.empty() && !acc_pcm_channels[0].empty()) {
            const size_t n_samp                = acc_pcm_channels[0].size();
            tmp_result.num_samples_per_channel = n_samp;
            tmp_result.pcm_planar.resize(static_cast<size_t>(tmp_result.num_channels) * n_samp);
            for (uint32_t c = 0; c < tmp_result.num_channels; ++c) {
                std::memcpy(tmp_result.pcm_planar.data() + static_cast<size_t>(c) * n_samp,
                            acc_pcm_channels[c].data(), n_samp * sizeof(float));
            }
        }
        out_result = std::move(tmp_result);
        return true;
    }
};

namespace {

const MossLocalDepthConfig & empty_runtime_local_config() {
    static const MossLocalDepthConfig kEmpty{};
    return kEmpty;
}

} // namespace

MossTtsRuntime::MossTtsRuntime() : impl_(std::make_unique<Impl>()) {}
MossTtsRuntime::~MossTtsRuntime()                                      = default;
MossTtsRuntime::MossTtsRuntime(MossTtsRuntime &&) noexcept             = default;
MossTtsRuntime & MossTtsRuntime::operator=(MossTtsRuntime &&) noexcept = default;

bool MossTtsRuntime::load(const std::string &          tts_gguf_path,
                          const std::string &          decoder_gguf_path,
                          const std::string &          encoder_gguf_path,
                          const MossTtsRuntimeParams & params,
                          std::string *                err) {
    auto fresh = std::make_unique<Impl>();
    if (!fresh->load_all(tts_gguf_path, decoder_gguf_path, encoder_gguf_path, params, err)) {
        return false;
    }
    impl_ = std::move(fresh);
    return true;
}

void MossTtsRuntime::unload() {
    if (impl_ != nullptr) {
        impl_->clear();
    }
}

bool MossTtsRuntime::is_loaded() const {
    return impl_ != nullptr && impl_->loaded;
}

bool MossTtsRuntime::has_audio_decoder() const {
    return impl_ != nullptr && impl_->loaded && impl_->audio_decoder.is_loaded() && impl_->audio_decoder.has_decoder();
}

bool MossTtsRuntime::has_audio_encoder() const {
    return impl_ != nullptr && impl_->loaded && impl_->active_encoder() != nullptr;
}

const MossLocalDepthConfig & MossTtsRuntime::local_config() const {
    return (impl_ != nullptr && impl_->loaded) ? impl_->local_depth.config() : empty_runtime_local_config();
}

uint32_t MossTtsRuntime::global_hidden_size() const {
    return (impl_ != nullptr && impl_->loaded) ? impl_->global_n_embd : 0u;
}

int32_t MossTtsRuntime::vocab_size() const {
    return (impl_ != nullptr && impl_->loaded) ? impl_->n_vocab : 0;
}

bool MossTtsRuntime::tokenize_text(const std::string &    text,
                                   std::vector<int32_t> & out_ids,
                                   std::string *          err) const {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossTtsRuntime is not loaded");
    }
    return impl_->tokenize_text(text, out_ids, err);
}

bool MossTtsRuntime::build_prompt_input_ids(const MossTtsPromptRequest & request,
                                            std::vector<int32_t> &       out_input_ids,
                                            size_t &                     out_n_tokens,
                                            std::string *                err) const {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossTtsRuntime is not loaded");
    }
    auto tok_fn = [this](const std::string & s, std::vector<int32_t> & ids, std::string * e) -> bool {
        return impl_->tokenize_text(s, ids, e);
    };
    return build_moss_tts_prompt_input_ids(impl_->local_depth.config(), request, tok_fn, out_input_ids, out_n_tokens,
                                           err);
}

bool MossTtsRuntime::encode_reference_pcm(const float *          pcm_planar,
                                          uint32_t               num_channels,
                                          size_t                 n_samples_per_channel,
                                          uint32_t               sample_rate,
                                          std::vector<int32_t> & out_codes_fm,
                                          size_t &               out_n_frames,
                                          std::string *          err) {
    out_codes_fm.clear();
    out_n_frames = 0;
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossTtsRuntime is not loaded");
    }
    MossAudioCodec * enc = impl_->active_encoder();
    if (enc == nullptr) {
        return set_err(err, "audio encoder is not loaded");
    }

    const uint32_t enc_ch = enc->config().num_channels;
    if (enc_ch != 2u) {
        return set_err(err, "audio encoder channel count must be 2 for stereo reference preprocessing");
    }

    const uint32_t     target_sr = enc->config().sample_rate;
    std::vector<float> stereo_pcm;
    size_t             stereo_samples = 0;
    if (!prepare_reference_audio(pcm_planar, num_channels, n_samples_per_channel, sample_rate, target_sr, stereo_pcm,
                                 stereo_samples, -20.0f, -3.0f, 3.0f, err)) {
        return false;
    }

    size_t expected_samples = 0;
    if (!checked_mul_size(static_cast<size_t>(enc_ch), stereo_samples, expected_samples) ||
        stereo_pcm.size() != expected_samples) {
        return set_err(err, "prepared reference audio buffer size does not match encoder channel count");
    }

    const size_t n_vq = static_cast<size_t>(impl_->local_depth.config().n_vq);
    if (!enc->encode(stereo_pcm.data(), stereo_samples, n_vq, out_codes_fm, nullptr, err)) {
        return false;
    }
    out_n_frames = out_codes_fm.size() / n_vq;
    return true;
}

bool MossTtsRuntime::encode_reference_wav_file(const std::string &    wav_path,
                                               std::vector<int32_t> & out_codes_fm,
                                               size_t &               out_n_frames,
                                               std::string *          err) {
    std::vector<float> pcm;
    uint32_t           ch = 0;
    size_t             n  = 0;
    uint32_t           sr = 0;
    if (!read_wav_f32(wav_path, pcm, ch, n, sr, err)) {
        return false;
    }
    return encode_reference_pcm(pcm.data(), ch, n, sr, out_codes_fm, out_n_frames, err);
}

bool MossTtsRuntime::synthesize(const MossTtsPromptRequest &      request,
                                const MossTtsSamplingParams &     sampling,
                                MossTtsSynthesisResult &          out_result,
                                const MossTtsAudioChunkCallback & chunk_cb,
                                const MossTtsCancelCallback &     cancel_cb,
                                std::string *                     err) {
    out_result = {};
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossTtsRuntime is not loaded");
    }
    std::vector<int32_t> prompt_ids;
    size_t               n_tokens = 0;
    if (!build_prompt_input_ids(request, prompt_ids, n_tokens, err)) {
        return false;
    }
    return impl_->synthesize_from_input_ids(prompt_ids.data(), n_tokens, sampling, out_result, chunk_cb, cancel_cb,
                                            err);
}

bool MossTtsRuntime::synthesize_from_input_ids(const int32_t *                   prompt_input_ids,
                                               size_t                            n_prompt_tokens,
                                               const MossTtsSamplingParams &     sampling,
                                               MossTtsSynthesisResult &          out_result,
                                               const MossTtsAudioChunkCallback & chunk_cb,
                                               const MossTtsCancelCallback &     cancel_cb,
                                               std::string *                     err) {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossTtsRuntime is not loaded");
    }
    return impl_->synthesize_from_input_ids(prompt_input_ids, n_prompt_tokens, sampling, out_result, chunk_cb,
                                            cancel_cb, err);
}

} // namespace moss_tts
