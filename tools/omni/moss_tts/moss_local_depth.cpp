#include "moss_local_depth.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace moss_tts {

namespace {

constexpr uint32_t kExpectedSchemaVersion = 1;
constexpr uint32_t kMaxLocalLayers        = 256;
constexpr uint32_t kMaxCodebooks          = 128;
constexpr uint32_t kMaxCodebookSize       = 1u << 20;
constexpr uint32_t kMaxSeqLen             = 1u << 16;
constexpr uint32_t kMaxEmbeddingLength    = 1u << 16;
constexpr uint32_t kMaxFeedForwardLength  = 1u << 19;
constexpr uint32_t kHtpQuantAlign         = 32;
constexpr size_t   kFileReadChunkBytes    = 4u * 1024u * 1024u;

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

bool chunk_floats_finite(ggml_type type, const uint8_t * data, size_t nbytes) {
    if (type == GGML_TYPE_F32) {
        const size_t n = nbytes / sizeof(uint32_t);
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, data + i * sizeof(uint32_t), sizeof(uint32_t));
            if ((bits & 0x7F800000u) == 0x7F800000u) {
                return false;
            }
        }
    } else if (type == GGML_TYPE_F16) {
        const size_t n = nbytes / sizeof(uint16_t);
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, data + i * sizeof(uint16_t), sizeof(uint16_t));
            if ((bits & 0x7C00u) == 0x7C00u) {
                return false;
            }
        }
    } else if (type == GGML_TYPE_BF16) {
        const size_t n = nbytes / sizeof(uint16_t);
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, data + i * sizeof(uint16_t), sizeof(uint16_t));
            if ((bits & 0x7F80u) == 0x7F80u) {
                return false;
            }
        }
    }
    return true;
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

struct BackendBufDeleter {
    void operator()(ggml_backend_buffer_t buf) const noexcept {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
};

struct BackendDeleter {
    void operator()(ggml_backend_t backend) const noexcept {
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }
};

struct GallocrDeleter {
    void operator()(ggml_gallocr_t galloc) const noexcept {
        if (galloc != nullptr) {
            ggml_gallocr_free(galloc);
        }
    }
};

struct SchedDeleter {
    void operator()(ggml_backend_sched_t sched) const noexcept {
        if (sched != nullptr) {
            ggml_backend_sched_free(sched);
        }
    }
};

using UniqueFile       = std::unique_ptr<std::FILE, FileCloser>;
using UniqueGguf       = std::unique_ptr<gguf_context, GgufDeleter>;
using UniqueGgmlCtx    = std::unique_ptr<ggml_context, GgmlCtxDeleter>;
using UniqueBackendBuf = std::unique_ptr<ggml_backend_buffer, BackendBufDeleter>;
using UniqueBackend    = std::unique_ptr<ggml_backend, BackendDeleter>;
using UniqueGallocr    = std::unique_ptr<ggml_gallocr, GallocrDeleter>;
using UniqueSched      = std::unique_ptr<ggml_backend_sched, SchedDeleter>;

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

bool read_kv_u32(const gguf_context * ctx, const std::string & key, uint32_t & out, std::string * err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return set_err(err, "missing required GGUF key: " + key);
    }
    const gguf_type t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_UINT32) {
        out = gguf_get_val_u32(ctx, id);
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(ctx, id);
        if (v < 0) {
            return set_err(err, "negative value for GGUF key: " + key);
        }
        out = static_cast<uint32_t>(v);
        return true;
    }
    return set_err(err, "unexpected GGUF integer type for key: " + key);
}

bool read_kv_u32_opt(const gguf_context * ctx,
                     const std::string &  key,
                     uint32_t             default_val,
                     uint32_t &           out,
                     std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        out = default_val;
        return true;
    }
    return read_kv_u32(ctx, key, out, err);
}

bool read_kv_i32_opt(const gguf_context * ctx,
                     const std::string &  key,
                     int32_t              default_val,
                     int32_t &            out,
                     std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        out = default_val;
        return true;
    }
    const gguf_type t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_UINT32) {
        const uint32_t v = gguf_get_val_u32(ctx, id);
        if (v > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            return set_err(err, "token id overflows int32 for key: " + key);
        }
        out = static_cast<int32_t>(v);
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        out = gguf_get_val_i32(ctx, id);
        return true;
    }
    return set_err(err, "unexpected GGUF int32 type for key: " + key);
}

bool read_kv_f32_opt(const gguf_context * ctx,
                     const std::string &  key,
                     float                default_val,
                     float &              out,
                     std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        out = default_val;
        return true;
    }
    const gguf_type t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_FLOAT32) {
        out = gguf_get_val_f32(ctx, id);
        return true;
    }
    if (t == GGUF_TYPE_FLOAT64) {
        out = static_cast<float>(gguf_get_val_f64(ctx, id));
        return true;
    }
    return set_err(err, "unexpected GGUF float type for key: " + key);
}

bool read_kv_bool_opt(const gguf_context * ctx,
                      const std::string &  key,
                      bool                 default_val,
                      bool &               out,
                      std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        out = default_val;
        return true;
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_BOOL) {
        return set_err(err, "unexpected GGUF bool type for key: " + key);
    }
    out = gguf_get_val_bool(ctx, id);
    return true;
}

bool read_kv_str(const gguf_context * ctx, const std::string & key, std::string & out, std::string * err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return set_err(err, "missing required GGUF key: " + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return set_err(err, "unexpected GGUF string type for key: " + key);
    }
    const char * s = gguf_get_val_str(ctx, id);
    out            = s != nullptr ? std::string(s) : std::string();
    return true;
}

bool read_kv_str_opt(const gguf_context * ctx,
                     const std::string &  key,
                     const char *         default_val,
                     std::string &        out,
                     std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        out = default_val;
        return true;
    }
    return read_kv_str(ctx, key, out, err);
}

bool read_kv_u32_array_opt(const gguf_context *    ctx,
                           const std::string &     key,
                           std::vector<uint32_t> & out,
                           bool &                  found,
                           std::string *           err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        found = false;
        out.clear();
        return true;
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return set_err(err, "expected GGUF array for key: " + key);
    }
    const gguf_type elem_type = gguf_get_arr_type(ctx, id);
    const size_t    n         = gguf_get_arr_n(ctx, id);
    out.clear();
    out.reserve(n);
    const void * raw = gguf_get_arr_data(ctx, id);
    if (n > 0 && raw == nullptr) {
        return set_err(err, "null GGUF array payload for key: " + key);
    }
    if (elem_type == GGUF_TYPE_UINT32) {
        const auto * p = static_cast<const uint32_t *>(raw);
        out.assign(p, p + n);
    } else if (elem_type == GGUF_TYPE_INT32) {
        const auto * p = static_cast<const int32_t *>(raw);
        for (size_t i = 0; i < n; ++i) {
            if (p[i] < 0) {
                return set_err(err, "negative element in GGUF array key: " + key);
            }
            out.push_back(static_cast<uint32_t>(p[i]));
        }
    } else {
        return set_err(err, "unexpected element type in GGUF u32 array key: " + key);
    }
    found = true;
    return true;
}

bool read_kv_bool_array_opt(const gguf_context * ctx,
                            const std::string &  key,
                            std::vector<bool> &  out,
                            bool &               found,
                            std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        found = false;
        out.clear();
        return true;
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return set_err(err, "expected GGUF array for key: " + key);
    }
    if (gguf_get_arr_type(ctx, id) != GGUF_TYPE_BOOL) {
        return set_err(err, "expected bool array for key: " + key);
    }
    const size_t n   = gguf_get_arr_n(ctx, id);
    const void * raw = gguf_get_arr_data(ctx, id);
    if (n > 0 && raw == nullptr) {
        return set_err(err, "null GGUF bool array payload for key: " + key);
    }
    out.clear();
    out.reserve(n);
    const auto * p = static_cast<const int8_t *>(raw);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(p[i] != 0);
    }
    found = true;
    return true;
}

enum class LocalActKind {
    SILU = 0,
    GELU_TANH = 1,
    GELU_ERF  = 2,
};

bool parse_activation(const std::string & name, LocalActKind & out) {
    if (name == "silu" || name == "swish") {
        out = LocalActKind::SILU;
        return true;
    }
    if (name == "gelu_new" || name == "gelu_pytorch_tanh" || name == "gelu_tanh" || name == "gelu") {
        out = LocalActKind::GELU_TANH;
        return true;
    }
    if (name == "gelu_erf" || name == "gelu_exact") {
        out = LocalActKind::GELU_ERF;
        return true;
    }
    return false;
}

ggml_tensor * apply_activation(ggml_context * ctx, ggml_tensor * x, LocalActKind act) {
    switch (act) {
        case LocalActKind::SILU:
            return ggml_silu(ctx, x);
        case LocalActKind::GELU_TANH:
            return ggml_gelu(ctx, x);
        case LocalActKind::GELU_ERF:
            return ggml_gelu_erf(ctx, x);
    }
    return ggml_silu(ctx, x);
}

bool validate_tensor_1d(const ggml_tensor * t, int64_t ne0, const std::string & name, std::string * err) {
    if (t == nullptr) {
        return set_err(err, "missing required 1D tensor: " + name);
    }
    if (ggml_n_dims(t) != 1 || t->ne[0] != ne0 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) {
        return set_err(err, "unexpected 1D tensor shape for " + name);
    }
    if (t->type != GGML_TYPE_F32) {
        return set_err(err, "expected F32 1D tensor for " + name);
    }
    return true;
}

bool is_supported_weight_dtype(ggml_type type) {
    if (type == GGML_TYPE_F32) {
        return true;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    return traits != nullptr && traits->to_float != nullptr;
}

bool validate_tensor_2d(const ggml_tensor * t, int64_t ne0, int64_t ne1, const std::string & name, std::string * err) {
    if (t == nullptr) {
        return set_err(err, "missing required 2D tensor: " + name);
    }
    if (ggml_n_dims(t) > 2 || t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1) {
        return set_err(err, "unexpected 2D tensor shape for " + name);
    }
    if (!is_supported_weight_dtype(t->type)) {
        return set_err(err, "unsupported tensor dtype for " + name);
    }
    return true;
}

bool check_tensor_file_bounds(const gguf_context * ctx,
                              int64_t              tensor_idx,
                              uint64_t             file_size,
                              size_t               nbytes,
                              uint64_t &           out_abs_offset,
                              std::string *        err) {
    const uint64_t data_off = static_cast<uint64_t>(gguf_get_data_offset(ctx));
    const uint64_t rel_off  = static_cast<uint64_t>(gguf_get_tensor_offset(ctx, tensor_idx));
    uint64_t       abs_off  = 0;
    uint64_t       end_off  = 0;
    if (!checked_add_u64(data_off, rel_off, abs_off) ||
        !checked_add_u64(abs_off, static_cast<uint64_t>(nbytes), end_off) ||
        end_off > file_size) {
        return set_err(err, "tensor payload exceeds GGUF file size");
    }
    out_abs_offset = abs_off;
    return true;
}

bool stream_tensor_to_backend(std::FILE *           fp,
                              const gguf_context *  ctx,
                              const std::string &   name,
                              ggml_tensor *         dst,
                              uint64_t              file_size,
                              std::vector<uint8_t> & io_buf,
                              std::string *         err) {
    const int64_t tid = gguf_find_tensor(ctx, name.c_str());
    if (tid < 0) {
        return set_err(err, "tensor missing from GGUF directory: " + name);
    }
    const size_t total_bytes = ggml_nbytes(dst);
    uint64_t     abs_offset  = 0;
    if (!check_tensor_file_bounds(ctx, tid, file_size, total_bytes, abs_offset, err)) {
        return set_err(err, "tensor out of file bounds: " + name);
    }
    if (!file_seek_u64(fp, abs_offset)) {
        return set_err(err, "failed to seek to tensor: " + name);
    }

    const size_t elem_size = (dst->type == GGML_TYPE_F32) ? 4u : ((dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) ? 2u : 1u);
    const size_t max_chunk = (kFileReadChunkBytes / elem_size) * elem_size;
    if (io_buf.size() < max_chunk) {
        io_buf.resize(max_chunk);
    }

    size_t done = 0;
    while (done < total_bytes) {
        const size_t chunk = std::min(max_chunk, total_bytes - done);
        if (std::fread(io_buf.data(), 1, chunk, fp) != chunk) {
            return set_err(err, "truncated GGUF read while loading tensor: " + name);
        }
        if (!chunk_floats_finite(dst->type, io_buf.data(), chunk)) {
            return set_err(err, "non-finite (NaN/Inf) weight value detected in tensor: " + name);
        }
        ggml_backend_tensor_set(dst, io_buf.data(), done, chunk);
        done += chunk;
    }
    return true;
}

struct LayerWeights {
    ggml_tensor * attn_norm_w   = nullptr;
    ggml_tensor * attn_norm_b   = nullptr;
    ggml_tensor * attn_qkv_w    = nullptr;
    ggml_tensor * attn_qkv_b    = nullptr;
    ggml_tensor * attn_output_w = nullptr;
    ggml_tensor * attn_output_b = nullptr;
    ggml_tensor * ffn_norm_w    = nullptr;
    ggml_tensor * ffn_norm_b    = nullptr;
    ggml_tensor * ffn_up_w      = nullptr;
    ggml_tensor * ffn_up_b      = nullptr;
    ggml_tensor * ffn_down_w    = nullptr;
    ggml_tensor * ffn_down_b    = nullptr;
};

struct PendingTensor {
    std::string   name;
    ggml_tensor * dst = nullptr;
};

} // namespace

struct MossLocalDepth::Impl {
    MossLocalDepthConfig cfg;
    LocalActKind         act_kind         = LocalActKind::SILU;
    bool                 loaded           = false;
    bool                 load_heads       = true;
    int                  n_threads        = 4;
    ggml_type            kv_type          = GGML_TYPE_F16;
    bool                 use_sched        = false;
    size_t               sched_graph_size = 4096;

    UniqueBackend    owned_cpu_backend;
    ggml_backend_t   primary_backend = nullptr;
    UniqueGallocr    galloc;
    UniqueSched      sched;

    UniqueGgmlCtx    weight_ctx;
    UniqueBackendBuf weight_buf;

    UniqueGgmlCtx    kv_ctx;
    UniqueBackendBuf kv_buf;

    std::vector<LayerWeights> layers;
    ggml_tensor *             output_norm_w        = nullptr;
    ggml_tensor *             output_norm_b        = nullptr;
    ggml_tensor *             position_embd_w      = nullptr;
    ggml_tensor *             local_text_lm_head_w = nullptr;
    ggml_tensor *             local_text_lm_head_b = nullptr;
    std::vector<ggml_tensor *> audio_embd_w;
    std::vector<ggml_tensor *> audio_head_w;

    std::vector<ggml_tensor *> k_cache;
    std::vector<ggml_tensor *> v_cache;
    int64_t                    kv_len      = 0;
    bool                       kv_poisoned = false;

    void clear() {
        loaded               = false;
        kv_len               = 0;
        kv_poisoned          = false;
        layers.clear();
        audio_embd_w.clear();
        audio_head_w.clear();
        k_cache.clear();
        v_cache.clear();
        output_norm_w        = nullptr;
        output_norm_b        = nullptr;
        position_embd_w      = nullptr;
        local_text_lm_head_w = nullptr;
        local_text_lm_head_b = nullptr;
        sched.reset();
        galloc.reset();
        kv_buf.reset();
        kv_ctx.reset();
        weight_buf.reset();
        weight_ctx.reset();
        primary_backend = nullptr;
        owned_cpu_backend.reset();
        cfg = {};
    }

    void reset_kv() {
        kv_len      = 0;
        kv_poisoned = false;
        if (kv_buf != nullptr) {
            ggml_backend_buffer_clear(kv_buf.get(), 0);
        }
    }

    bool parse_config(const gguf_context * ctx_gguf, const MossLocalDepthParams & params, std::string * err) {
        const std::string meta_prefix =
            params.meta_prefix_override.empty() ? std::string("moss_tts.local.") : params.meta_prefix_override;
        const std::string tensor_prefix =
            params.tensor_prefix_override.empty() ? std::string("moss_tts.local.") : params.tensor_prefix_override;

        cfg               = {};
        cfg.tensor_prefix = tensor_prefix;
        load_heads        = params.load_heads_and_audio_embd;

        if (!read_kv_u32(ctx_gguf, "moss_tts.schema_version", cfg.schema_version, err)) {
            return false;
        }
        if (cfg.schema_version != kExpectedSchemaVersion) {
            return set_err(err, "unsupported moss_tts.schema_version: " + std::to_string(cfg.schema_version));
        }

        if (!read_kv_str(ctx_gguf, "moss_tts.architecture", cfg.architecture, err) ||
            !read_kv_str(ctx_gguf, "moss_tts.variant", cfg.variant, err)) {
            return false;
        }
        if (cfg.architecture != "moss_tts_local" && cfg.architecture != "moss_tts_nano") {
            return set_err(err, "unsupported moss_tts.architecture: " + cfg.architecture);
        }

        if (!read_kv_str_opt(ctx_gguf, meta_prefix + "backbone_type", "gpt2", cfg.backbone_type, err)) {
            return false;
        }
        if (cfg.backbone_type != "gpt2") {
            return set_err(err, "unsupported local backbone_type: " + cfg.backbone_type);
        }

        if (!read_kv_u32(ctx_gguf, meta_prefix + "block_count", cfg.block_count, err) ||
            !read_kv_u32(ctx_gguf, meta_prefix + "embedding_length", cfg.embedding_length, err) ||
            !read_kv_u32(ctx_gguf, meta_prefix + "feed_forward_length", cfg.feed_forward_length, err) ||
            !read_kv_u32(ctx_gguf, meta_prefix + "head_count", cfg.head_count, err) ||
            !read_kv_u32(ctx_gguf, meta_prefix + "head_dim", cfg.head_dim, err)) {
            return false;
        }

        uint32_t max_seq = 0;
        if (!read_kv_u32_opt(ctx_gguf, meta_prefix + "max_seq_len", 0, max_seq, err)) {
            return false;
        }
        if (max_seq == 0) {
            if (!read_kv_u32_opt(ctx_gguf, meta_prefix + "context_length", 0, max_seq, err)) {
                return false;
            }
        }
        cfg.max_seq_len = max_seq;

        if (!read_kv_str_opt(ctx_gguf, meta_prefix + "norm_type", "layer_norm", cfg.norm_type, err) ||
            !read_kv_f32_opt(ctx_gguf, meta_prefix + "norm_eps", 1e-6f, cfg.norm_eps, err) ||
            !read_kv_str_opt(ctx_gguf, meta_prefix + "rope_type", "normal", cfg.rope_type, err) ||
            !read_kv_f32_opt(ctx_gguf, meta_prefix + "rope_freq_base", 1000000.0f, cfg.rope_freq_base, err) ||
            !read_kv_str_opt(ctx_gguf, meta_prefix + "activation", "silu", cfg.activation, err)) {
            return false;
        }

        if (cfg.block_count == 0 || cfg.block_count > kMaxLocalLayers) {
            return set_err(err, "invalid local block_count: " + std::to_string(cfg.block_count));
        }
        if (cfg.embedding_length == 0 || cfg.embedding_length > kMaxEmbeddingLength) {
            return set_err(err, "invalid local embedding_length");
        }
        if (cfg.feed_forward_length == 0 || cfg.feed_forward_length > kMaxFeedForwardLength) {
            return set_err(err, "invalid local feed_forward_length");
        }
        if (cfg.head_count == 0 || cfg.head_dim == 0 ||
            static_cast<uint64_t>(cfg.head_count) * static_cast<uint64_t>(cfg.head_dim) !=
                static_cast<uint64_t>(cfg.embedding_length)) {
            return set_err(err, "local head_count * head_dim does not equal embedding_length");
        }
        if (cfg.norm_type != "layer_norm") {
            return set_err(err, "unsupported local norm_type: " + cfg.norm_type);
        }
        if (!std::isfinite(cfg.norm_eps) || cfg.norm_eps <= 0.0f) {
            return set_err(err, "invalid local norm_eps");
        }
        if (cfg.rope_type != "normal" && cfg.rope_type != "none") {
            return set_err(err, "unsupported local rope_type: " + cfg.rope_type);
        }
        if (cfg.rope_type == "normal") {
            if ((cfg.head_dim % 2u) != 0u) {
                return set_err(err, "RoPE local head_dim must be even");
            }
            if (!std::isfinite(cfg.rope_freq_base) || cfg.rope_freq_base <= 0.0f) {
                return set_err(err, "invalid local rope_freq_base");
            }
        }
        if (!parse_activation(cfg.activation, act_kind)) {
            return set_err(err, "unsupported local activation: " + cfg.activation);
        }

        if (!read_kv_u32_opt(ctx_gguf, "moss_tts.sampling_rate", 48000u, cfg.sampling_rate, err) ||
            !read_kv_f32_opt(ctx_gguf, "moss_tts.frame_rate_hz", 12.5f, cfg.frame_rate_hz, err)) {
            return false;
        }
        if (cfg.sampling_rate == 0 || !std::isfinite(cfg.frame_rate_hz) || cfg.frame_rate_hz <= 0.0f) {
            return set_err(err, "invalid sampling_rate or frame_rate_hz");
        }

        if (!read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.pad_token_id", 151643, cfg.pad_token_id, err) ||
            !read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.im_start_token_id", 151644, cfg.im_start_token_id, err) ||
            !read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.im_end_token_id", 151645, cfg.im_end_token_id, err) ||
            !read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.audio_start_token_id", 151669, cfg.audio_start_token_id, err) ||
            !read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.audio_end_token_id", 151670, cfg.audio_end_token_id, err) ||
            !read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.audio_user_slot_token_id", 151654, cfg.audio_user_slot_token_id, err) ||
            !read_kv_i32_opt(ctx_gguf, "moss_tts.special_tokens.audio_assistant_slot_token_id", 151656, cfg.audio_assistant_slot_token_id, err)) {
            return false;
        }

        if (!read_kv_bool_opt(ctx_gguf, "moss_tts.quant_guard.local_kv_must_be_f16",
                              (cfg.head_dim % kHtpQuantAlign) != 0u, cfg.local_kv_must_be_f16, err)) {
            return false;
        }

        // Strict KV dtype enforcement: Q8_0 / Q4_0 / any quantized KV is strictly forbidden
        // (D=80 fails 32-element HTP quantization alignment). Only F16 (default) and F32 are valid.
        if (params.kv_type != GGML_TYPE_F16 && params.kv_type != GGML_TYPE_F32) {
            return set_err(err, "invalid Local Depth KV type: only GGML_TYPE_F16 (default) or GGML_TYPE_F32 is permitted; quantized KV (Q8_0/Q4_0) is strictly forbidden");
        }
        kv_type = params.kv_type;

        if (load_heads) {
            if (!read_kv_u32(ctx_gguf, "moss_tts.rvq.num_codebooks", cfg.n_vq, err) ||
                !read_kv_u32(ctx_gguf, "moss_tts.rvq.audio_vocab_size", cfg.audio_vocab_size, err) ||
                !read_kv_u32(ctx_gguf, "moss_tts.rvq.audio_pad_token_id", cfg.audio_pad_token_id, err)) {
                return false;
            }
            if (cfg.n_vq == 0 || cfg.n_vq > kMaxCodebooks) {
                return set_err(err, "invalid moss_tts.rvq.num_codebooks");
            }
            if (cfg.audio_vocab_size == 0 || cfg.audio_vocab_size > kMaxCodebookSize) {
                return set_err(err, "invalid moss_tts.rvq.audio_vocab_size");
            }

            bool has_cb_sizes = false;
            if (!read_kv_u32_array_opt(ctx_gguf, "moss_tts.rvq.codebook_sizes", cfg.audio_codebook_sizes, has_cb_sizes, err)) {
                return false;
            }
            if (!has_cb_sizes) {
                cfg.audio_codebook_sizes.assign(cfg.n_vq, cfg.audio_vocab_size);
            } else if (cfg.audio_codebook_sizes.size() != cfg.n_vq) {
                return set_err(err, "moss_tts.rvq.codebook_sizes length mismatch with num_codebooks");
            }
            for (uint32_t sz : cfg.audio_codebook_sizes) {
                if (sz == 0 || sz > kMaxCodebookSize) {
                    return set_err(err, "invalid codebook size in moss_tts.rvq.codebook_sizes");
                }
            }

            if (cfg.max_seq_len == 0) {
                cfg.max_seq_len = cfg.n_vq + 1u;
            }
            if (cfg.max_seq_len < cfg.n_vq + 1u || cfg.max_seq_len > kMaxSeqLen) {
                return set_err(err, "invalid local max_seq_len (must be >= n_vq + 1)");
            }

            if (!read_kv_str(ctx_gguf, "moss_tts.local_text_head.mode", cfg.local_text_head_mode, err)) {
                return false;
            }
            if (cfg.local_text_head_mode != "binary" && cfg.local_text_head_mode != "full_vocab") {
                return set_err(err, "unsupported moss_tts.local_text_head.mode: " + cfg.local_text_head_mode);
            }

            bool has_cands = false;
            if (!read_kv_u32_array_opt(ctx_gguf, "moss_tts.local_text_head.candidate_token_ids",
                                       cfg.local_text_candidate_ids, has_cands, err)) {
                return false;
            }
            if (!has_cands) {
                cfg.local_text_candidate_ids = {
                    static_cast<uint32_t>(cfg.audio_assistant_slot_token_id),
                    static_cast<uint32_t>(cfg.audio_end_token_id),
                };
            } else if (cfg.local_text_candidate_ids.size() != 2u) {
                return set_err(err, "moss_tts.local_text_head.candidate_token_ids must have exactly 2 entries");
            }

            if (!read_kv_bool_opt(ctx_gguf, "moss_tts.local_text_head.present",
                                  cfg.local_text_head_mode == "binary", cfg.local_text_head_present, err) ||
                !read_kv_bool_opt(ctx_gguf, "moss_tts.local_text_head.independent",
                                  true, cfg.local_text_head_independent, err)) {
                return false;
            }

            bool has_tied = false;
            if (!read_kv_bool_array_opt(ctx_gguf, "moss_tts.tied.audio_lm_heads", cfg.tied_audio_lm_heads, has_tied, err)) {
                return false;
            }
            if (!has_tied) {
                cfg.tied_audio_lm_heads.assign(cfg.n_vq, true);
            } else if (cfg.tied_audio_lm_heads.size() != cfg.n_vq) {
                return set_err(err, "moss_tts.tied.audio_lm_heads length mismatch with num_codebooks");
            }
        } else {
            if (cfg.max_seq_len == 0 || cfg.max_seq_len > kMaxSeqLen) {
                return set_err(err, "invalid max_seq_len for standalone GPT-2 stack");
            }
        }

        return true;
    }

    bool load_from_file(const std::string & gguf_path, const MossLocalDepthParams & params, std::string * err) {
        if (gguf_path.empty()) {
            return set_err(err, "empty GGUF path");
        }
        n_threads = std::max(1, params.n_threads);

        UniqueFile fp(std::fopen(gguf_path.c_str(), "rb"));
        if (!fp) {
            return set_err(err, "failed to open GGUF file: " + gguf_path);
        }
        uint64_t file_size = 0;
        if (!file_size_u64(fp.get(), file_size) || file_size == 0) {
            return set_err(err, "failed to determine GGUF file size: " + gguf_path);
        }

        ggml_context *   meta_raw = nullptr;
        gguf_init_params gparams{};
        gparams.no_alloc = true;
        gparams.ctx      = &meta_raw;

        UniqueGguf    ctx_gguf(gguf_init_from_file(gguf_path.c_str(), gparams));
        UniqueGgmlCtx meta_ctx(meta_raw);
        if (!ctx_gguf || !meta_ctx) {
            return set_err(err, "failed to parse GGUF file: " + gguf_path);
        }

        if (!parse_config(ctx_gguf.get(), params, err)) {
            return false;
        }

        // Set up compute backends.
        owned_cpu_backend.reset(ggml_backend_cpu_init());
        if (!owned_cpu_backend) {
            return set_err(err, "ggml_backend_cpu_init failed");
        }
        ggml_backend_cpu_set_n_threads(owned_cpu_backend.get(), n_threads);

        if (params.backend != nullptr) {
            primary_backend = params.backend;
            use_sched       = !ggml_backend_is_cpu(params.backend);
        } else {
            primary_backend = owned_cpu_backend.get();
            use_sched       = false;
        }

        // Count tensors we will duplicate into weight_ctx.
        size_t n_weight_tensors = static_cast<size_t>(cfg.block_count) * 12u + 3u;
        if (load_heads) {
            n_weight_tensors += static_cast<size_t>(cfg.n_vq) * 2u + 2u;
        }

        ggml_init_params wparams{};
        wparams.mem_size   = ggml_tensor_overhead() * (n_weight_tensors + 16u);
        wparams.mem_buffer = nullptr;
        wparams.no_alloc   = true;
        weight_ctx.reset(ggml_init(wparams));
        if (!weight_ctx) {
            return set_err(err, "ggml_init failed for Local Depth weights");
        }

        std::vector<PendingTensor> pending;
        pending.reserve(n_weight_tensors);

        auto req_tensor = [&](const std::string & name, ggml_tensor *& out_t) -> bool {
            ggml_tensor * src = ggml_get_tensor(meta_ctx.get(), name.c_str());
            if (src == nullptr) {
                return set_err(err, "missing required tensor: " + name);
            }
            out_t = ggml_dup_tensor(weight_ctx.get(), src);
            ggml_set_name(out_t, name.c_str());
            pending.push_back({name, out_t});
            return true;
        };

        auto opt_tensor = [&](const std::string & name, ggml_tensor *& out_t) {
            ggml_tensor * src = ggml_get_tensor(meta_ctx.get(), name.c_str());
            if (src == nullptr) {
                out_t = nullptr;
                return;
            }
            out_t = ggml_dup_tensor(weight_ctx.get(), src);
            ggml_set_name(out_t, name.c_str());
            pending.push_back({name, out_t});
        };

        const int64_t d     = static_cast<int64_t>(cfg.embedding_length);
        const int64_t n_ff  = static_cast<int64_t>(cfg.feed_forward_length);
        const int64_t d3    = 3 * d;
        const std::string & pfx = cfg.tensor_prefix;

        layers.resize(cfg.block_count);
        for (uint32_t i = 0; i < cfg.block_count; ++i) {
            auto &            lw   = layers[i];
            const std::string bpfx = pfx + "blk." + std::to_string(i) + ".";

            if (!req_tensor(bpfx + "attn_norm.weight", lw.attn_norm_w) ||
                !validate_tensor_1d(lw.attn_norm_w, d, bpfx + "attn_norm.weight", err)) {
                return false;
            }
            opt_tensor(bpfx + "attn_norm.bias", lw.attn_norm_b);
            if (lw.attn_norm_b != nullptr && !validate_tensor_1d(lw.attn_norm_b, d, bpfx + "attn_norm.bias", err)) {
                return false;
            }

            if (!req_tensor(bpfx + "attn_qkv.weight", lw.attn_qkv_w) ||
                !validate_tensor_2d(lw.attn_qkv_w, d, d3, bpfx + "attn_qkv.weight", err)) {
                return false;
            }
            opt_tensor(bpfx + "attn_qkv.bias", lw.attn_qkv_b);
            if (lw.attn_qkv_b != nullptr && !validate_tensor_1d(lw.attn_qkv_b, d3, bpfx + "attn_qkv.bias", err)) {
                return false;
            }

            if (!req_tensor(bpfx + "attn_output.weight", lw.attn_output_w) ||
                !validate_tensor_2d(lw.attn_output_w, d, d, bpfx + "attn_output.weight", err)) {
                return false;
            }
            opt_tensor(bpfx + "attn_output.bias", lw.attn_output_b);
            if (lw.attn_output_b != nullptr && !validate_tensor_1d(lw.attn_output_b, d, bpfx + "attn_output.bias", err)) {
                return false;
            }

            if (!req_tensor(bpfx + "ffn_norm.weight", lw.ffn_norm_w) ||
                !validate_tensor_1d(lw.ffn_norm_w, d, bpfx + "ffn_norm.weight", err)) {
                return false;
            }
            opt_tensor(bpfx + "ffn_norm.bias", lw.ffn_norm_b);
            if (lw.ffn_norm_b != nullptr && !validate_tensor_1d(lw.ffn_norm_b, d, bpfx + "ffn_norm.bias", err)) {
                return false;
            }

            if (!req_tensor(bpfx + "ffn_up.weight", lw.ffn_up_w) ||
                !validate_tensor_2d(lw.ffn_up_w, d, n_ff, bpfx + "ffn_up.weight", err)) {
                return false;
            }
            opt_tensor(bpfx + "ffn_up.bias", lw.ffn_up_b);
            if (lw.ffn_up_b != nullptr && !validate_tensor_1d(lw.ffn_up_b, n_ff, bpfx + "ffn_up.bias", err)) {
                return false;
            }

            if (!req_tensor(bpfx + "ffn_down.weight", lw.ffn_down_w) ||
                !validate_tensor_2d(lw.ffn_down_w, n_ff, d, bpfx + "ffn_down.weight", err)) {
                return false;
            }
            opt_tensor(bpfx + "ffn_down.bias", lw.ffn_down_b);
            if (lw.ffn_down_b != nullptr && !validate_tensor_1d(lw.ffn_down_b, d, bpfx + "ffn_down.bias", err)) {
                return false;
            }
        }

        if (!req_tensor(pfx + "output_norm.weight", output_norm_w) ||
            !validate_tensor_1d(output_norm_w, d, pfx + "output_norm.weight", err)) {
            return false;
        }
        opt_tensor(pfx + "output_norm.bias", output_norm_b);
        if (output_norm_b != nullptr && !validate_tensor_1d(output_norm_b, d, pfx + "output_norm.bias", err)) {
            return false;
        }

        if (cfg.rope_type == "none") {
            if (!req_tensor(pfx + "position_embd.weight", position_embd_w)) {
                return false;
            }
            if (ggml_n_dims(position_embd_w) > 2 || position_embd_w->ne[0] != d ||
                position_embd_w->ne[1] < static_cast<int64_t>(cfg.max_seq_len) ||
                position_embd_w->ne[2] != 1 || position_embd_w->ne[3] != 1) {
                return set_err(err, "unexpected shape for " + pfx + "position_embd.weight");
            }
            if (!is_supported_weight_dtype(position_embd_w->type)) {
                return set_err(err, "unsupported tensor dtype for " + pfx + "position_embd.weight");
            }
        }

        if (load_heads) {
            if (cfg.local_text_head_mode == "binary") {
                if (!req_tensor("moss_tts.local_text_lm_head.weight", local_text_lm_head_w) ||
                    !validate_tensor_2d(local_text_lm_head_w, d, 2, "moss_tts.local_text_lm_head.weight", err)) {
                    return false;
                }
                opt_tensor("moss_tts.local_text_lm_head.bias", local_text_lm_head_b);
                if (local_text_lm_head_b != nullptr &&
                    !validate_tensor_1d(local_text_lm_head_b, 2, "moss_tts.local_text_lm_head.bias", err)) {
                    return false;
                }
            }

            audio_embd_w.resize(cfg.n_vq, nullptr);
            audio_head_w.resize(cfg.n_vq, nullptr);
            for (uint32_t k = 0; k < cfg.n_vq; ++k) {
                const int64_t     cb_sz     = static_cast<int64_t>(cfg.audio_codebook_sizes[k]);
                const std::string embd_name = "moss_tts.audio_embd." + std::to_string(k) + ".weight";
                if (!req_tensor(embd_name, audio_embd_w[k]) ||
                    !validate_tensor_2d(audio_embd_w[k], d, cb_sz, embd_name, err)) {
                    return false;
                }

                const std::string head_name = "moss_tts.audio_lm_head." + std::to_string(k) + ".weight";
                ggml_tensor *     untied    = nullptr;
                opt_tensor(head_name, untied);
                if (untied != nullptr) {
                    if (!validate_tensor_2d(untied, d, cb_sz, head_name, err)) {
                        return false;
                    }
                    audio_head_w[k] = untied;
                } else {
                    if (!cfg.tied_audio_lm_heads[k]) {
                        return set_err(err, "missing untied audio head tensor: " + head_name);
                    }
                    // Tied weight: share audio_embd[k] directly for GET_ROWS and MUL_MAT.
                    audio_head_w[k] = audio_embd_w[k];
                }
            }
        }

        weight_buf.reset(ggml_backend_alloc_ctx_tensors(weight_ctx.get(), primary_backend));
        if (!weight_buf) {
            return set_err(err, "failed to allocate backend buffer for Local Depth weights");
        }

        std::vector<uint8_t> io_buf;
        for (const auto & item : pending) {
            if (!stream_tensor_to_backend(fp.get(), ctx_gguf.get(), item.name, item.dst, file_size, io_buf, err)) {
                return false;
            }
        }

        // Allocate static KV cache (F16 by default) across all N layers: [head_dim, max_seq_len, head_count].
        ggml_init_params kvp{};
        kvp.mem_size   = ggml_tensor_overhead() * (static_cast<size_t>(cfg.block_count) * 2u + 8u);
        kvp.mem_buffer = nullptr;
        kvp.no_alloc   = true;
        kv_ctx.reset(ggml_init(kvp));
        if (!kv_ctx) {
            return set_err(err, "ggml_init failed for Local Depth KV cache");
        }

        k_cache.resize(cfg.block_count, nullptr);
        v_cache.resize(cfg.block_count, nullptr);
        for (uint32_t i = 0; i < cfg.block_count; ++i) {
            k_cache[i] = ggml_new_tensor_3d(kv_ctx.get(), kv_type, cfg.head_dim, cfg.max_seq_len, cfg.head_count);
            v_cache[i] = ggml_new_tensor_3d(kv_ctx.get(), kv_type, cfg.head_dim, cfg.max_seq_len, cfg.head_count);
            ggml_format_name(k_cache[i], "moss_local.k_cache.%u", i);
            ggml_format_name(v_cache[i], "moss_local.v_cache.%u", i);
        }

        kv_buf.reset(ggml_backend_alloc_ctx_tensors(kv_ctx.get(), primary_backend));
        if (!kv_buf) {
            return set_err(err, "failed to allocate backend buffer for Local Depth KV cache");
        }
        reset_kv();

        if (use_sched) {
            ggml_backend_t backends[2] = {primary_backend, owned_cpu_backend.get()};
            const size_t   needed      = std::max<size_t>(2048u, static_cast<size_t>(cfg.block_count) * 96u + 256u);
            sched_graph_size           = needed;
            sched.reset(ggml_backend_sched_new(backends, nullptr, 2, sched_graph_size, false, true));
            if (!sched) {
                return set_err(err, "ggml_backend_sched_new failed");
            }
        } else {
            galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(primary_backend)));
            if (!galloc) {
                return set_err(err, "ggml_gallocr_new failed");
            }
        }

        loaded = true;
        return true;
    }

    bool lookup_audio_embedding(uint32_t channel, int32_t code, std::vector<float> & out_embd, std::string * err) const {
        if (!loaded || !load_heads) {
            return set_err(err, "MossLocalDepth audio embeddings are not loaded");
        }
        if (channel >= cfg.n_vq) {
            return set_err(err, "audio embedding channel out of range");
        }
        const uint32_t cb_sz = cfg.audio_codebook_sizes[channel];
        if (code < 0 || static_cast<uint32_t>(code) >= cb_sz) {
            return set_err(err, "audio code out of range for channel " + std::to_string(channel));
        }
        const ggml_tensor * t = audio_embd_w[channel];
        if (t == nullptr) {
            return set_err(err, "null audio embedding tensor");
        }

        const size_t d         = static_cast<size_t>(cfg.embedding_length);
        const size_t row_bytes = ggml_row_size(t->type, static_cast<int64_t>(d));
        size_t       offset    = 0;
        if (!checked_mul_size(static_cast<size_t>(code), row_bytes, offset)) {
            return set_err(err, "audio embedding byte offset overflow");
        }

        out_embd.resize(d);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, out_embd.data(), offset, row_bytes);
        } else {
            const ggml_type_traits * traits = ggml_get_type_traits(t->type);
            if (traits == nullptr || traits->to_float == nullptr) {
                return set_err(err, "unsupported audio embedding dequantization type");
            }
            std::vector<uint8_t> raw_row(row_bytes);
            ggml_backend_tensor_get(t, raw_row.data(), offset, row_bytes);
            traits->to_float(raw_row.data(), out_embd.data(), static_cast<int64_t>(d));
        }

        if (!all_finite_f32(out_embd.data(), out_embd.size())) {
            return set_err(err, "non-finite audio embedding row detected");
        }
        return true;
    }

    // Core graph executor for N-layer RoPE-GPT2 plus optional GET_ROWS input and optional head projections.
    struct GraphRunSpec {
        // Input mode A: external F32 embeddings [n_tokens, d_model]
        const float * ext_embd = nullptr;
        int64_t       n_tokens = 1;

        // Input mode B: single audio embedding lookup via GET_ROWS on audio_embd[get_rows_channel]
        bool     use_get_rows     = false;
        uint32_t get_rows_channel = 0;
        int32_t  get_rows_code    = 0;

        bool use_kv = true;

        // Optional output projections from final LayerNorm hidden state (for n_tokens == 1)
        bool     compute_text_head  = false;
        bool     compute_audio_head = false;
        uint32_t audio_head_channel = 0;
        bool     read_hidden        = false;
    };

    bool run_graph(const GraphRunSpec & spec,
                   std::vector<float> * out_hidden,
                   std::vector<float> * out_text_logits,
                   std::vector<float> * out_audio_logits,
                   std::string *        err) {
        if (!loaded) {
            return set_err(err, "MossLocalDepth is not loaded");
        }
        if (spec.n_tokens <= 0) {
            return set_err(err, "n_tokens must be positive");
        }
        if (spec.use_kv) {
            if (kv_poisoned) {
                return set_err(err, "Local Depth KV state is poisoned after an earlier failure; call reset_kv()");
            }
            if (kv_len < 0 || kv_len > static_cast<int64_t>(cfg.max_seq_len) ||
                spec.n_tokens > static_cast<int64_t>(cfg.max_seq_len) - kv_len) {
                return set_err(err, "Local Depth KV cache capacity exceeded");
            }
        } else if (spec.n_tokens > static_cast<int64_t>(cfg.max_seq_len)) {
            return set_err(err, "sequence length exceeds Local Depth max_seq_len");
        }

        const int64_t d          = static_cast<int64_t>(cfg.embedding_length);
        const int64_t n_heads    = static_cast<int64_t>(cfg.head_count);
        const int64_t head_dim   = static_cast<int64_t>(cfg.head_dim);
        const int64_t n_tokens   = spec.n_tokens;
        const int64_t past_len   = spec.use_kv ? kv_len : 0;
        const int64_t n_kv       = past_len + n_tokens;
        const float   attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        if (!spec.use_get_rows) {
            if (spec.ext_embd == nullptr) {
                return set_err(err, "null embedding input pointer");
            }
            size_t total_in = 0;
            if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(d), total_in)) {
                return set_err(err, "input embedding size overflow");
            }
            if (!all_finite_f32(spec.ext_embd, total_in)) {
                return set_err(err, "non-finite (NaN/Inf) value in Local Depth input embeddings");
            }
        }

        const size_t max_nodes = std::max<size_t>(1024u, static_cast<size_t>(cfg.block_count) * 64u + 128u);
        const size_t meta_size =
            ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);

        ggml_init_params gparams{};
        gparams.mem_size   = meta_size;
        gparams.mem_buffer = nullptr;
        gparams.no_alloc   = true;
        UniqueGgmlCtx gctx(ggml_init(gparams));
        if (!gctx) {
            return set_err(err, "ggml_init failed for Local Depth graph");
        }
        ggml_context * ctx = gctx.get();
        ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor * inp_embd = nullptr;
        ggml_tensor * inp_code = nullptr;
        ggml_tensor * cur      = nullptr;

        if (spec.use_get_rows) {
            inp_code = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_name(inp_code, "moss_local.code_idx");
            ggml_set_input(inp_code);
            cur = ggml_get_rows(ctx, audio_embd_w[spec.get_rows_channel], inp_code);
        } else {
            inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_tokens);
            ggml_set_name(inp_embd, "moss_local.inp");
            ggml_set_input(inp_embd);
            cur = inp_embd;
        }

        ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(positions, "moss_local.positions");
        ggml_set_input(positions);

        if (cfg.rope_type == "none" && position_embd_w != nullptr) {
            ggml_tensor * pos_emb = ggml_get_rows(ctx, position_embd_w, positions);
            cur                   = ggml_add(ctx, cur, pos_emb);
        }

        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tokens, 1, 1);
        ggml_set_name(mask, "moss_local.mask");
        ggml_set_input(mask);

        const size_t head_bytes = static_cast<size_t>(head_dim) * sizeof(float);
        const size_t dim_bytes  = static_cast<size_t>(d) * sizeof(float);

        for (uint32_t l = 0; l < cfg.block_count; ++l) {
            const auto & lw = layers[l];

            // 1. Pre-attention LayerNorm
            ggml_tensor * h = ggml_norm(ctx, cur, cfg.norm_eps);
            h               = ggml_mul(ctx, h, lw.attn_norm_w);
            if (lw.attn_norm_b != nullptr) {
                h = ggml_add(ctx, h, lw.attn_norm_b);
            }

            // 2. QKV projection (no ggml_cast on weights)
            ggml_tensor * qkv = ggml_mul_mat(ctx, lw.attn_qkv_w, h);
            if (lw.attn_qkv_b != nullptr) {
                qkv = ggml_add(ctx, qkv, lw.attn_qkv_b);
            }

            ggml_tensor * q = ggml_cont(
                ctx, ggml_view_3d(ctx, qkv, head_dim, n_heads, n_tokens, head_bytes, qkv->nb[1], 0));
            ggml_tensor * k = ggml_cont(
                ctx, ggml_view_3d(ctx, qkv, head_dim, n_heads, n_tokens, head_bytes, qkv->nb[1], dim_bytes));
            ggml_tensor * v = ggml_cont(
                ctx, ggml_view_3d(ctx, qkv, head_dim, n_heads, n_tokens, head_bytes, qkv->nb[1], 2u * dim_bytes));

            // 3. RoPE NORMAL (interleaved pairs, matching MossTTSNanoGPT2RotaryEmbedding)
            if (cfg.rope_type == "normal") {
                q = ggml_rope_ext(ctx, q, positions, nullptr, static_cast<int>(head_dim), GGML_ROPE_TYPE_NORMAL, 0,
                                  cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, positions, nullptr, static_cast<int>(head_dim), GGML_ROPE_TYPE_NORMAL, 0,
                                  cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            }

            // Permute to [head_dim, T, n_heads]
            ggml_tensor * q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * k_perm = ggml_permute(ctx, k, 0, 2, 1, 3);
            ggml_tensor * v_perm = ggml_permute(ctx, v, 0, 2, 1, 3);

            // Convert K/V activations to static KV dtype (F16 default; F32 optional)
            ggml_tensor * k_cur = (kv_type == GGML_TYPE_F32) ? ggml_cont(ctx, k_perm) : ggml_cast(ctx, k_perm, kv_type);
            ggml_tensor * v_cur = (kv_type == GGML_TYPE_F32) ? ggml_cont(ctx, v_perm) : ggml_cast(ctx, v_perm, kv_type);

            ggml_tensor * k_all = k_cur;
            ggml_tensor * v_all = v_cur;
            if (spec.use_kv && past_len > 0) {
                ggml_tensor * kc     = k_cache[l];
                ggml_tensor * vc     = v_cache[l];
                ggml_tensor * k_hist = ggml_view_3d(ctx, kc, head_dim, past_len, n_heads, kc->nb[1], kc->nb[2], 0);
                ggml_tensor * v_hist = ggml_view_3d(ctx, vc, head_dim, past_len, n_heads, vc->nb[1], vc->nb[2], 0);
                k_all                = ggml_concat(ctx, k_hist, k_cur, 1);
                v_all                = ggml_concat(ctx, v_hist, v_cur, 1);
            }

            // 4. Causal Flash Attention (F16 mask, F32 accumulation precision)
            ggml_tensor * attn = ggml_flash_attn_ext(ctx, q_perm, k_all, v_all, mask, attn_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
            attn = ggml_reshape_2d(ctx, attn, d, n_tokens);

            ggml_tensor * attn_out = ggml_mul_mat(ctx, lw.attn_output_w, attn);
            if (lw.attn_output_b != nullptr) {
                attn_out = ggml_add(ctx, attn_out, lw.attn_output_b);
            }
            cur = ggml_add(ctx, cur, attn_out);

            // Expand attention output before KV writebacks so historical slices are always consumed first.
            ggml_build_forward_expand(gf, cur);

            if (spec.use_kv) {
                ggml_tensor * kc    = k_cache[l];
                ggml_tensor * vc    = v_cache[l];
                ggml_tensor * k_dst = ggml_view_3d(ctx, kc, head_dim, n_tokens, n_heads, kc->nb[1], kc->nb[2],
                                                   static_cast<size_t>(past_len) * kc->nb[1]);
                ggml_tensor * v_dst = ggml_view_3d(ctx, vc, head_dim, n_tokens, n_heads, vc->nb[1], vc->nb[2],
                                                   static_cast<size_t>(past_len) * vc->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, k_cur, k_dst));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, v_cur, v_dst));
            }

            // 5. Pre-FFN LayerNorm + Non-gated MLP (fc_in -> act -> fc_out)
            ggml_tensor * h2 = ggml_norm(ctx, cur, cfg.norm_eps);
            h2               = ggml_mul(ctx, h2, lw.ffn_norm_w);
            if (lw.ffn_norm_b != nullptr) {
                h2 = ggml_add(ctx, h2, lw.ffn_norm_b);
            }

            ggml_tensor * ffn = ggml_mul_mat(ctx, lw.ffn_up_w, h2);
            if (lw.ffn_up_b != nullptr) {
                ffn = ggml_add(ctx, ffn, lw.ffn_up_b);
            }
            ffn = apply_activation(ctx, ffn, act_kind);
            ffn = ggml_mul_mat(ctx, lw.ffn_down_w, ffn);
            if (lw.ffn_down_b != nullptr) {
                ffn = ggml_add(ctx, ffn, lw.ffn_down_b);
            }

            cur = ggml_add(ctx, cur, ffn);
            ggml_build_forward_expand(gf, cur);
        }

        // Final LayerNorm
        ggml_tensor * hidden_out = ggml_norm(ctx, cur, cfg.norm_eps);
        hidden_out               = ggml_mul(ctx, hidden_out, output_norm_w);
        if (output_norm_b != nullptr) {
            hidden_out = ggml_add(ctx, hidden_out, output_norm_b);
        }
        ggml_set_name(hidden_out, "moss_local.hidden");
        if (spec.read_hidden) {
            ggml_set_output(hidden_out);
        }
        ggml_build_forward_expand(gf, hidden_out);

        ggml_tensor * text_logits_t = nullptr;
        if (spec.compute_text_head) {
            if (local_text_lm_head_w == nullptr) {
                return set_err(err, "binary local_text_lm_head.weight is not loaded");
            }
            text_logits_t = ggml_mul_mat(ctx, local_text_lm_head_w, hidden_out);
            if (local_text_lm_head_b != nullptr) {
                text_logits_t = ggml_add(ctx, text_logits_t, local_text_lm_head_b);
            }
            ggml_set_name(text_logits_t, "moss_local.text_logits");
            ggml_set_output(text_logits_t);
            ggml_build_forward_expand(gf, text_logits_t);
        }

        ggml_tensor * audio_logits_t = nullptr;
        if (spec.compute_audio_head) {
            if (spec.audio_head_channel >= audio_head_w.size() || audio_head_w[spec.audio_head_channel] == nullptr) {
                return set_err(err, "audio head channel is not loaded");
            }
            audio_logits_t = ggml_mul_mat(ctx, audio_head_w[spec.audio_head_channel], hidden_out);
            ggml_set_name(audio_logits_t, "moss_local.audio_logits");
            ggml_set_output(audio_logits_t);
            ggml_build_forward_expand(gf, audio_logits_t);
        }

        if (use_sched) {
            const size_t n_nodes   = static_cast<size_t>(ggml_graph_n_nodes(gf));
            const size_t est_leafs = static_cast<size_t>(cfg.block_count) * 18u + 32u;
            if (n_nodes + est_leafs >= sched_graph_size) {
                return set_err(err, "Local Depth compute graph exceeds scheduler capacity");
            }
            ggml_backend_sched_reset(sched.get());
            if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                return set_err(err, "ggml_backend_sched_alloc_graph failed in Local Depth");
            }
        } else {
            if (!ggml_gallocr_reserve(galloc.get(), gf) || !ggml_gallocr_alloc_graph(galloc.get(), gf)) {
                return set_err(err, "ggml_gallocr_alloc_graph failed in Local Depth");
            }
        }

        // Populate inputs
        if (spec.use_get_rows) {
            const int32_t code = spec.get_rows_code;
            ggml_backend_tensor_set(inp_code, &code, 0, sizeof(int32_t));
        } else {
            size_t inp_elems = 0;
            size_t inp_bytes = 0;
            if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(d), inp_elems) ||
                !checked_mul_size(inp_elems, sizeof(float), inp_bytes)) {
                return set_err(err, "Local Depth input byte size overflow");
            }
            ggml_backend_tensor_set(inp_embd, spec.ext_embd, 0, inp_bytes);
        }

        std::vector<int32_t> pos_buf(static_cast<size_t>(n_tokens));
        for (int64_t i = 0; i < n_tokens; ++i) {
            pos_buf[static_cast<size_t>(i)] = static_cast<int32_t>(past_len + i);
        }
        ggml_backend_tensor_set(positions, pos_buf.data(), 0, pos_buf.size() * sizeof(int32_t));

        size_t mask_elems = 0;
        if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(n_kv), mask_elems)) {
            return set_err(err, "Local Depth attention mask size overflow");
        }
        const ggml_fp16_t        zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t        ninf_f16 = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        std::vector<ggml_fp16_t> mask_buf(mask_elems, ninf_f16);
        for (int64_t iq = 0; iq < n_tokens; ++iq) {
            const int64_t pq  = past_len + iq;
            ggml_fp16_t * row = mask_buf.data() + static_cast<size_t>(iq) * static_cast<size_t>(n_kv);
            for (int64_t ik = 0; ik < n_kv; ++ik) {
                if (ik <= pq) {
                    row[static_cast<size_t>(ik)] = zero_f16;
                }
            }
        }
        ggml_backend_tensor_set(mask, mask_buf.data(), 0, mask_buf.size() * sizeof(ggml_fp16_t));

        const ggml_status st = use_sched ? ggml_backend_sched_graph_compute(sched.get(), gf)
                                         : ggml_backend_graph_compute(primary_backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            if (spec.use_kv) {
                kv_poisoned = true;
            }
            return set_err(err, "Local Depth ggml graph compute failed");
        }

        // Read back outputs into temporaries and verify finiteness before committing to caller buffers / kv_len.
        std::vector<float> tmp_hidden;
        if (spec.read_hidden && out_hidden != nullptr) {
            size_t elems = 0;
            size_t bytes = 0;
            if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(d), elems) ||
                !checked_mul_size(elems, sizeof(float), bytes)) {
                if (spec.use_kv) {
                    kv_poisoned = true;
                }
                return set_err(err, "Local Depth hidden output size overflow");
            }
            tmp_hidden.resize(elems);
            ggml_backend_tensor_get(hidden_out, tmp_hidden.data(), 0, bytes);
            if (!all_finite_f32(tmp_hidden.data(), tmp_hidden.size())) {
                if (spec.use_kv) {
                    kv_poisoned = true;
                }
                return set_err(err, "non-finite (NaN/Inf) Local Depth hidden output");
            }
        }

        std::vector<float> tmp_text;
        if (spec.compute_text_head && out_text_logits != nullptr) {
            tmp_text.resize(2u);
            ggml_backend_tensor_get(text_logits_t, tmp_text.data(), 0, 2u * sizeof(float));
            if (!all_finite_f32(tmp_text.data(), tmp_text.size())) {
                if (spec.use_kv) {
                    kv_poisoned = true;
                }
                return set_err(err, "non-finite (NaN/Inf) Local Depth binary text logits");
            }
        }

        std::vector<float> tmp_audio;
        if (spec.compute_audio_head && out_audio_logits != nullptr) {
            const size_t cb_sz = static_cast<size_t>(cfg.audio_codebook_sizes[spec.audio_head_channel]);
            tmp_audio.resize(cb_sz);
            ggml_backend_tensor_get(audio_logits_t, tmp_audio.data(), 0, cb_sz * sizeof(float));
            if (!all_finite_f32(tmp_audio.data(), tmp_audio.size())) {
                if (spec.use_kv) {
                    kv_poisoned = true;
                }
                return set_err(err, "non-finite (NaN/Inf) Local Depth audio logits");
            }
        }

        if (spec.use_kv) {
            kv_len += n_tokens;
        }
        if (spec.read_hidden && out_hidden != nullptr) {
            *out_hidden = std::move(tmp_hidden);
        }
        if (spec.compute_text_head && out_text_logits != nullptr) {
            *out_text_logits = std::move(tmp_text);
        }
        if (spec.compute_audio_head && out_audio_logits != nullptr) {
            *out_audio_logits = std::move(tmp_audio);
        }
        return true;
    }
};

namespace {

const MossLocalDepthConfig & empty_local_depth_config() {
    static const MossLocalDepthConfig kEmpty{};
    return kEmpty;
}

} // namespace

MossLocalDepth::MossLocalDepth() : impl_(std::make_unique<Impl>()) {}
MossLocalDepth::~MossLocalDepth()                                     = default;
MossLocalDepth::MossLocalDepth(MossLocalDepth &&) noexcept            = default;
MossLocalDepth & MossLocalDepth::operator=(MossLocalDepth &&) noexcept = default;

bool MossLocalDepth::load(const std::string & gguf_path, const MossLocalDepthParams & params, std::string * err) {
    auto fresh = std::make_unique<Impl>();
    if (!fresh->load_from_file(gguf_path, params, err)) {
        return false;
    }
    impl_ = std::move(fresh);
    return true;
}

void MossLocalDepth::unload() {
    if (impl_ != nullptr) {
        impl_->clear();
    }
}

bool MossLocalDepth::is_loaded() const {
    return impl_ != nullptr && impl_->loaded;
}

const MossLocalDepthConfig & MossLocalDepth::config() const {
    return (impl_ != nullptr && impl_->loaded) ? impl_->cfg : empty_local_depth_config();
}

ggml_type MossLocalDepth::active_kv_type() const {
    return (impl_ != nullptr && impl_->loaded) ? impl_->kv_type : GGML_TYPE_COUNT;
}

bool MossLocalDepth::is_kv_poisoned() const {
    return impl_ != nullptr && impl_->kv_poisoned;
}

int64_t MossLocalDepth::kv_length() const {
    return (impl_ != nullptr && impl_->loaded) ? impl_->kv_len : 0;
}

void MossLocalDepth::reset_kv() {
    if (impl_ != nullptr && impl_->loaded) {
        impl_->reset_kv();
    }
}

bool MossLocalDepth::lookup_audio_embedding(uint32_t             channel,
                                            int32_t              code,
                                            std::vector<float> & out_embd,
                                            std::string *        err) const {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossLocalDepth is not loaded");
    }
    return impl_->lookup_audio_embedding(channel, code, out_embd, err);
}

bool MossLocalDepth::add_audio_embeddings_to_row(const int32_t * codes_row,
                                                 size_t          n_codes,
                                                 float *         dst_embd,
                                                 std::string *   err) const {
    if (impl_ == nullptr || !impl_->loaded || !impl_->load_heads) {
        return set_err(err, "MossLocalDepth audio embeddings are not loaded");
    }
    if (codes_row == nullptr || dst_embd == nullptr) {
        return set_err(err, "null pointer passed to add_audio_embeddings_to_row");
    }
    if (n_codes != static_cast<size_t>(impl_->cfg.n_vq)) {
        return set_err(err, "audio code channel count mismatch with n_vq");
    }
    const size_t d = static_cast<size_t>(impl_->cfg.embedding_length);
    if (!all_finite_f32(dst_embd, d)) {
        return set_err(err, "non-finite base embedding passed to add_audio_embeddings_to_row");
    }

    std::vector<float> acc(dst_embd, dst_embd + d);
    std::vector<float> tmp;
    const int32_t      pad_code = static_cast<int32_t>(impl_->cfg.audio_pad_token_id);

    for (uint32_t k = 0; k < impl_->cfg.n_vq; ++k) {
        const int32_t code = codes_row[k];
        if (code == pad_code) {
            continue;
        }
        if (!impl_->lookup_audio_embedding(k, code, tmp, err)) {
            return false;
        }
        for (size_t j = 0; j < d; ++j) {
            acc[j] += tmp[j];
        }
    }
    if (!all_finite_f32(acc.data(), d)) {
        return set_err(err, "non-finite fused embedding after audio embedding sum");
    }
    std::memcpy(dst_embd, acc.data(), d * sizeof(float));
    return true;
}

bool MossLocalDepth::step_initial(const float *        h_g,
                                  std::vector<float> & out_text_logits,
                                  std::vector<float> & out_audio0_logits,
                                  std::vector<float> * out_h_l0,
                                  std::string *        err) {
    if (impl_ == nullptr || !impl_->loaded || !impl_->load_heads) {
        return set_err(err, "MossLocalDepth is not loaded with RVQ/text heads");
    }
    if (h_g == nullptr) {
        return set_err(err, "null h_g passed to step_initial");
    }
    if (impl_->cfg.local_text_head_mode != "binary") {
        return set_err(err, "step_initial requires local_text_head_mode='binary'");
    }
    if (!all_finite_f32(h_g, static_cast<size_t>(impl_->cfg.embedding_length))) {
        return set_err(err, "non-finite (NaN/Inf) h_g passed to step_initial");
    }

    // Fresh frame starts at pos=0 with clean KV cache.
    impl_->reset_kv();

    Impl::GraphRunSpec spec{};
    spec.ext_embd           = h_g;
    spec.n_tokens           = 1;
    spec.use_get_rows       = false;
    spec.use_kv             = true;
    spec.compute_text_head  = true;
    spec.compute_audio_head = true;
    spec.audio_head_channel = 0;
    spec.read_hidden        = (out_h_l0 != nullptr);

    return impl_->run_graph(spec, out_h_l0, &out_text_logits, &out_audio0_logits, err);
}

bool MossLocalDepth::step_channel(uint32_t             channel,
                                  int32_t              prev_audio_code,
                                  std::vector<float> & out_audio_logits,
                                  std::vector<float> * out_h_lk,
                                  std::string *        err) {
    if (impl_ == nullptr || !impl_->loaded || !impl_->load_heads) {
        return set_err(err, "MossLocalDepth is not loaded with RVQ heads");
    }
    if (impl_->kv_poisoned) {
        return set_err(err, "Local Depth KV state is poisoned; call reset_kv() or step_initial()");
    }
    if (channel == 0 || channel >= impl_->cfg.n_vq) {
        return set_err(err, "step_channel requires 1 <= channel < n_vq");
    }
    if (impl_->kv_len != static_cast<int64_t>(channel)) {
        return set_err(err, "step_channel sequence mismatch: kv_len=" + std::to_string(impl_->kv_len) +
                                ", expected channel=" + std::to_string(channel));
    }
    const uint32_t prev_cb_sz = impl_->cfg.audio_codebook_sizes[channel - 1u];
    if (prev_audio_code < 0 || static_cast<uint32_t>(prev_audio_code) >= prev_cb_sz) {
        return set_err(err, "prev_audio_code out of range for channel " + std::to_string(channel - 1u));
    }

    Impl::GraphRunSpec spec{};
    spec.n_tokens           = 1;
    spec.use_get_rows       = true;
    spec.get_rows_channel   = channel - 1u;
    spec.get_rows_code      = prev_audio_code;
    spec.use_kv             = true;
    spec.compute_text_head  = false;
    spec.compute_audio_head = true;
    spec.audio_head_channel = channel;
    spec.read_hidden        = (out_h_lk != nullptr);

    return impl_->run_graph(spec, out_h_lk, nullptr, &out_audio_logits, err);
}

bool MossLocalDepth::forward_hidden(const float *        embd_seq,
                                    int64_t              n_tokens,
                                    bool                 use_kv,
                                    std::vector<float> & out_hidden,
                                    std::string *        err) {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "MossLocalDepth is not loaded");
    }
    Impl::GraphRunSpec spec{};
    spec.ext_embd           = embd_seq;
    spec.n_tokens           = n_tokens;
    spec.use_get_rows       = false;
    spec.use_kv             = use_kv;
    spec.compute_text_head  = false;
    spec.compute_audio_head = false;
    spec.read_hidden        = true;

    return impl_->run_graph(spec, &out_hidden, nullptr, nullptr, err);
}

} // namespace moss_tts
