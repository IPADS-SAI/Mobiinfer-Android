#include "moss_audio_codec.h"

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
constexpr uint32_t kMaxStages             = 128;
constexpr uint32_t kMaxLayersPerBlock     = 256;
constexpr uint32_t kMaxQuantizers         = 128;
constexpr uint32_t kMaxCodebookSize       = 1u << 20;
constexpr uint32_t kMaxContextTokens      = 1u << 20;
constexpr uint32_t kMaxChannels           = 8;
constexpr size_t   kFileReadChunkBytes    = 4u * 1024u * 1024u;

size_t compute_block_graph_capacity(uint32_t num_layers) {
    return std::max<size_t>(4096u, static_cast<size_t>(num_layers) * 96u + 256u);
}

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

bool checked_mul_i64(int64_t a, int64_t b, int64_t & out) {
    if (a < 0 || b < 0) {
        return false;
    }
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
        return false;
    }
    out = a * b;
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

// Type-checked GGUF KV readers: never call gguf_get_val_* without checking gguf_type first.
bool read_kv_u32(const gguf_context * ctx, const char * key, uint32_t & out, std::string * err) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return set_err(err, std::string("missing required GGUF key: ") + key);
    }
    const gguf_type t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_UINT32) {
        out = gguf_get_val_u32(ctx, id);
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(ctx, id);
        if (v < 0) {
            return set_err(err, std::string("negative value for GGUF key: ") + key);
        }
        out = static_cast<uint32_t>(v);
        return true;
    }
    return set_err(err, std::string("unexpected GGUF type for key: ") + key);
}

bool read_kv_f32_opt(const gguf_context * ctx, const char * key, float default_val, float & out, std::string * err) {
    const int64_t id = gguf_find_key(ctx, key);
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
    return set_err(err, std::string("unexpected GGUF float type for key: ") + key);
}

bool read_kv_bool(const gguf_context * ctx, const char * key, bool & out, std::string * err) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return set_err(err, std::string("missing required GGUF key: ") + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_BOOL) {
        return set_err(err, std::string("unexpected GGUF bool type for key: ") + key);
    }
    out = gguf_get_val_bool(ctx, id);
    return true;
}

bool read_kv_str(const gguf_context * ctx, const char * key, std::string & out, std::string * err) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return set_err(err, std::string("missing required GGUF key: ") + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return set_err(err, std::string("unexpected GGUF string type for key: ") + key);
    }
    const char * s = gguf_get_val_str(ctx, id);
    out = s != nullptr ? std::string(s) : std::string();
    return true;
}

bool read_kv_str_opt(const gguf_context * ctx,
                     const char *         key,
                     const char *         default_val,
                     std::string &        out,
                     std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        out = default_val;
        return true;
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return set_err(err, std::string("unexpected GGUF string type for key: ") + key);
    }
    const char * s = gguf_get_val_str(ctx, id);
    out = s != nullptr ? std::string(s) : std::string();
    return true;
}

bool read_kv_u32_array(const gguf_context *    ctx,
                       const std::string &     key,
                       std::vector<uint32_t> & out,
                       std::string *           err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return set_err(err, "missing required GGUF array key: " + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return set_err(err, "expected GGUF array for key: " + key);
    }
    const gguf_type elem_type = gguf_get_arr_type(ctx, id);
    const size_t    n         = gguf_get_arr_n(ctx, id);
    if (n > kMaxStages) {
        return set_err(err, "GGUF array exceeds maximum stage bound for key: " + key);
    }
    out.resize(n);
    if (n == 0) {
        return true;
    }
    const void * data = gguf_get_arr_data(ctx, id);
    if (data == nullptr) {
        return set_err(err, "null GGUF array data for key: " + key);
    }
    if (elem_type == GGUF_TYPE_UINT32) {
        std::memcpy(out.data(), data, n * sizeof(uint32_t));
        return true;
    }
    if (elem_type == GGUF_TYPE_INT32) {
        const auto * src = static_cast<const int32_t *>(data);
        for (size_t i = 0; i < n; ++i) {
            if (src[i] < 0) {
                return set_err(err, "negative element in GGUF uint32 array key: " + key);
            }
            out[i] = static_cast<uint32_t>(src[i]);
        }
        return true;
    }
    return set_err(err, "unexpected GGUF array element type for key: " + key);
}

bool read_kv_f32_array(const gguf_context * ctx,
                       const std::string &  key,
                       std::vector<float> & out,
                       std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return set_err(err, "missing required GGUF array key: " + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return set_err(err, "expected GGUF array for key: " + key);
    }
    const gguf_type elem_type = gguf_get_arr_type(ctx, id);
    const size_t    n         = gguf_get_arr_n(ctx, id);
    if (n > kMaxStages) {
        return set_err(err, "GGUF array exceeds maximum stage bound for key: " + key);
    }
    out.resize(n);
    if (n == 0) {
        return true;
    }
    const void * data = gguf_get_arr_data(ctx, id);
    if (data == nullptr) {
        return set_err(err, "null GGUF array data for key: " + key);
    }
    if (elem_type == GGUF_TYPE_FLOAT32) {
        std::memcpy(out.data(), data, n * sizeof(float));
        return true;
    }
    if (elem_type == GGUF_TYPE_FLOAT64) {
        const auto * src = static_cast<const double *>(data);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<float>(src[i]);
        }
        return true;
    }
    return set_err(err, "unexpected GGUF float array element type for key: " + key);
}

bool read_kv_bool_array(const gguf_context * ctx,
                        const std::string &  key,
                        std::vector<bool> &  out,
                        std::string *        err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return set_err(err, "missing required GGUF array key: " + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, id) != GGUF_TYPE_BOOL) {
        return set_err(err, "expected GGUF bool array for key: " + key);
    }
    const size_t n = gguf_get_arr_n(ctx, id);
    if (n > kMaxStages) {
        return set_err(err, "GGUF bool array exceeds maximum stage bound for key: " + key);
    }
    out.resize(n);
    if (n == 0) {
        return true;
    }
    const auto * data = static_cast<const int8_t *>(gguf_get_arr_data(ctx, id));
    if (data == nullptr) {
        return set_err(err, "null GGUF bool array data for key: " + key);
    }
    for (size_t i = 0; i < n; ++i) {
        out[i] = data[i] != 0;
    }
    return true;
}

bool read_kv_str_array(const gguf_context *       ctx,
                       const std::string &        key,
                       std::vector<std::string> & out,
                       std::string *              err) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return set_err(err, "missing required GGUF array key: " + key);
    }
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, id) != GGUF_TYPE_STRING) {
        return set_err(err, "expected GGUF string array for key: " + key);
    }
    const size_t n = gguf_get_arr_n(ctx, id);
    if (n > kMaxStages) {
        return set_err(err, "GGUF string array exceeds maximum stage bound for key: " + key);
    }
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const char * s = gguf_get_arr_str(ctx, id, i);
        out[i]         = s != nullptr ? std::string(s) : std::string();
    }
    return true;
}

bool parse_side_stages(const gguf_context *                ctx,
                       const std::string &                 prefix,
                       std::vector<MossAudioStageConfig> & out_stages,
                       std::string *                       err) {
    uint32_t                 stage_count = 0;
    std::vector<std::string> module_types;
    std::vector<uint32_t>    patch_sizes;
    std::vector<uint32_t>    patch_mod_indices;
    std::vector<uint32_t>    blk_mod_indices;
    std::vector<uint32_t>    blk_in_dims;
    std::vector<uint32_t>    blk_out_dims;
    std::vector<uint32_t>    blk_d_models;
    std::vector<uint32_t>    blk_num_heads;
    std::vector<uint32_t>    blk_num_layers;
    std::vector<uint32_t>    blk_ffn_dims;
    std::vector<uint32_t>    blk_contexts;
    std::vector<float>       blk_layer_scales;
    std::vector<float>       blk_max_periods;
    std::vector<bool>        blk_causal;
    std::vector<std::string> blk_norms;
    std::vector<std::string> blk_gating;

    if (!read_kv_u32(ctx, (prefix + ".stage_count").c_str(), stage_count, err) ||
        !read_kv_str_array(ctx, prefix + ".module_types", module_types, err) ||
        !read_kv_u32_array(ctx, prefix + ".patch_sizes", patch_sizes, err) ||
        !read_kv_u32_array(ctx, prefix + ".patch_module_indices", patch_mod_indices, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_module_indices", blk_mod_indices, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_input_dims", blk_in_dims, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_output_dims", blk_out_dims, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_d_models", blk_d_models, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_num_heads", blk_num_heads, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_num_layers", blk_num_layers, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_ffn_dims", blk_ffn_dims, err) ||
        !read_kv_u32_array(ctx, prefix + ".block_contexts", blk_contexts, err) ||
        !read_kv_f32_array(ctx, prefix + ".block_layer_scales", blk_layer_scales, err) ||
        !read_kv_f32_array(ctx, prefix + ".block_max_periods", blk_max_periods, err) ||
        !read_kv_bool_array(ctx, prefix + ".block_causal", blk_causal, err) ||
        !read_kv_str_array(ctx, prefix + ".block_norms", blk_norms, err) ||
        !read_kv_str_array(ctx, prefix + ".block_gating", blk_gating, err)) {
        return false;
    }

    if (stage_count == 0 || stage_count > kMaxStages || module_types.size() != stage_count) {
        return set_err(err, prefix + ".stage_count does not match module_types length");
    }
    if (patch_sizes.size() != patch_mod_indices.size()) {
        return set_err(err, prefix + ".patch_sizes length mismatch");
    }
    const size_t n_tf = blk_mod_indices.size();
    if (blk_in_dims.size() != n_tf || blk_out_dims.size() != n_tf || blk_d_models.size() != n_tf ||
        blk_num_heads.size() != n_tf || blk_num_layers.size() != n_tf || blk_ffn_dims.size() != n_tf ||
        blk_contexts.size() != n_tf || blk_layer_scales.size() != n_tf || blk_max_periods.size() != n_tf ||
        blk_causal.size() != n_tf || blk_norms.size() != n_tf || blk_gating.size() != n_tf) {
        return set_err(err, prefix + " block metadata array length mismatch");
    }

    out_stages.clear();
    out_stages.reserve(stage_count);

    size_t patch_i = 0;
    size_t tf_i    = 0;
    for (uint32_t s = 0; s < stage_count; ++s) {
        const std::string & mtype = module_types[s];
        MossAudioStageConfig st;
        if (mtype == "PatchedPretransform") {
            if (patch_i >= patch_sizes.size()) {
                return set_err(err, prefix + " has more PatchedPretransform stages than patch_sizes");
            }
            if (patch_sizes[patch_i] == 0) {
                return set_err(err, prefix + " has zero patch_size");
            }
            st.is_patch     = true;
            st.module_index = patch_mod_indices[patch_i];
            st.patch_size   = patch_sizes[patch_i];
            ++patch_i;
        } else if (mtype == "Transformer") {
            if (tf_i >= n_tf) {
                return set_err(err, prefix + " has more Transformer stages than block metadata");
            }
            st.is_patch        = false;
            st.module_index    = blk_mod_indices[tf_i];
            st.input_dim       = blk_in_dims[tf_i];
            st.output_dim      = blk_out_dims[tf_i];
            st.d_model         = blk_d_models[tf_i];
            st.num_heads       = blk_num_heads[tf_i];
            st.num_layers      = blk_num_layers[tf_i];
            st.dim_feedforward = blk_ffn_dims[tf_i];
            st.context_tokens  = blk_contexts[tf_i];
            st.layer_scale     = blk_layer_scales[tf_i];
            st.max_period      = blk_max_periods[tf_i];
            st.causal          = blk_causal[tf_i];
            st.norm            = blk_norms[tf_i];
            st.gating          = blk_gating[tf_i];

            if (st.input_dim == 0 || st.output_dim == 0 || st.d_model == 0 || st.num_heads == 0 ||
                st.num_layers == 0 || st.num_layers > kMaxLayersPerBlock || st.dim_feedforward == 0) {
                return set_err(err, prefix + " has invalid Transformer stage dimensions");
            }
            if (st.d_model % st.num_heads != 0) {
                return set_err(err, prefix + " d_model is not divisible by num_heads");
            }
            const uint32_t head_dim = st.d_model / st.num_heads;
            if (head_dim == 0 || (head_dim % 2) != 0) {
                return set_err(err, prefix + " head_dim must be a positive even integer");
            }
            if (!st.causal) {
                return set_err(err, prefix + " non-causal Transformer stages (block_causal=false) are not supported");
            }
            if (st.context_tokens == 0 || st.context_tokens > kMaxContextTokens) {
                return set_err(err, prefix + " has out-of-range block_contexts");
            }
            if (!(st.max_period > 0.0f) || !std::isfinite(st.max_period)) {
                return set_err(err, prefix + " has invalid max_period");
            }
            if (st.norm != "layer_norm" && st.norm != "rms_norm" && st.norm != "rms_norm_f32") {
                return set_err(err, prefix + " unsupported norm type: " + st.norm);
            }
            if (st.gating != "none" && st.gating != "silu" && st.gating != "gelu" &&
                st.gating != "relu" && st.gating != "sigmoid" && st.gating != "tanh") {
                return set_err(err, prefix + " unsupported gating type: " + st.gating);
            }
            ++tf_i;
        } else {
            return set_err(err, prefix + " unsupported module_type: " + mtype);
        }
        out_stages.push_back(std::move(st));
    }

    if (patch_i != patch_sizes.size() || tf_i != n_tf) {
        return set_err(err, prefix + " stage counts do not match module_types entries");
    }
    return true;
}

bool validate_stage_chain(const std::vector<MossAudioStageConfig> & stages,
                          bool                                      is_encoder,
                          uint32_t                                  expected_total_patch,
                          uint32_t                                  latent_dim,
                          std::string *                             err) {
    uint64_t cur_dim   = is_encoder ? 1u : static_cast<uint64_t>(latent_dim);
    uint64_t total_fac = 1u;

    for (size_t i = 0; i < stages.size(); ++i) {
        const auto & st = stages[i];
        if (st.is_patch) {
            if (st.patch_size == 0) {
                return set_err(err, "stage has zero patch_size");
            }
            if (is_encoder) {
                if (cur_dim > (1ull << 30) / st.patch_size) {
                    return set_err(err, "encoder patch dimension overflow");
                }
                cur_dim *= st.patch_size;
            } else {
                if (cur_dim % st.patch_size != 0) {
                    return set_err(err, "decoder dimension is not divisible by patch_size");
                }
                cur_dim /= st.patch_size;
            }
            if (total_fac > (1ull << 30) / st.patch_size) {
                return set_err(err, "stage patch product overflow");
            }
            total_fac *= st.patch_size;
        } else {
            if (cur_dim != st.input_dim) {
                return set_err(err, "stage input_dim mismatch with preceding stage output_dim");
            }
            cur_dim = st.output_dim;
        }
    }

    if (total_fac != expected_total_patch) {
        return set_err(err, "stage patch product does not equal downsample_rate * channel_interleave_factor");
    }
    if (is_encoder && cur_dim != latent_dim) {
        return set_err(err, "encoder final output_dim does not match quantizer.input_dim");
    }
    if (!is_encoder && cur_dim != 1u) {
        return set_err(err, "decoder final output_dim must equal 1 interleaved/mono sample stream");
    }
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

bool apply_patch_encode(const std::vector<float> & in,
                        uint32_t                   in_dim,
                        int64_t                    in_len,
                        uint32_t                   patch_size,
                        std::vector<float> &       out,
                        std::string *              err) {
    if (in_len < 0 || patch_size == 0 || (in_len % static_cast<int64_t>(patch_size)) != 0) {
        return set_err(err, "invalid encoder patch geometry");
    }
    size_t out_dim_sz = 0;
    if (!checked_mul_size(static_cast<size_t>(in_dim), static_cast<size_t>(patch_size), out_dim_sz) ||
        out_dim_sz > std::numeric_limits<uint32_t>::max()) {
        return set_err(err, "encoder patch output_dim overflow");
    }
    const int64_t  out_len = in_len / static_cast<int64_t>(patch_size);
    const uint32_t out_dim = static_cast<uint32_t>(out_dim_sz);
    size_t         total   = 0;
    if (!checked_mul_size(static_cast<size_t>(out_len), static_cast<size_t>(out_dim), total) ||
        total != in.size()) {
        return set_err(err, "encoder patch buffer size mismatch or overflow");
    }
    out.resize(total);
    if (in_dim == 1) {
        std::memcpy(out.data(), in.data(), out.size() * sizeof(float));
        return true;
    }
    for (int64_t t_out = 0; t_out < out_len; ++t_out) {
        float * dst_row = out.data() + static_cast<size_t>(t_out) * out_dim;
        for (uint32_t p = 0; p < patch_size; ++p) {
            const float * src_row = in.data() + static_cast<size_t>(t_out * patch_size + p) * in_dim;
            for (uint32_t c = 0; c < in_dim; ++c) {
                dst_row[static_cast<size_t>(c) * patch_size + p] = src_row[c];
            }
        }
    }
    return true;
}

bool apply_patch_decode(const std::vector<float> & in,
                        uint32_t                   in_dim,
                        int64_t                    in_len,
                        uint32_t                   patch_size,
                        std::vector<float> &       out,
                        std::string *              err) {
    if (in_len < 0 || patch_size == 0 || (in_dim % patch_size) != 0) {
        return set_err(err, "invalid decoder patch geometry");
    }
    int64_t out_len = 0;
    if (!checked_mul_i64(in_len, static_cast<int64_t>(patch_size), out_len)) {
        return set_err(err, "decoder patch output length overflow");
    }
    const uint32_t out_dim = in_dim / patch_size;
    size_t         total   = 0;
    if (!checked_mul_size(static_cast<size_t>(out_len), static_cast<size_t>(out_dim), total) ||
        total != in.size()) {
        return set_err(err, "decoder patch buffer size mismatch or overflow");
    }
    out.resize(total);
    if (out_dim == 1) {
        std::memcpy(out.data(), in.data(), out.size() * sizeof(float));
        return true;
    }
    for (int64_t t_in = 0; t_in < in_len; ++t_in) {
        const float * src_row = in.data() + static_cast<size_t>(t_in) * in_dim;
        for (uint32_t p = 0; p < patch_size; ++p) {
            float * dst_row = out.data() + static_cast<size_t>(t_in * patch_size + p) * out_dim;
            for (uint32_t c = 0; c < out_dim; ++c) {
                dst_row[c] = src_row[static_cast<size_t>(c) * patch_size + p];
            }
        }
    }
    return true;
}

// CPU F32 linear projection y = x @ W^T + b (W has row-major shape [out_dim, in_dim]).
void linear_f32_cpu(const float * in,
                    size_t        n_frames,
                    uint32_t      in_dim,
                    const float * weight,
                    const float * bias,
                    uint32_t      out_dim,
                    float *       out,
                    bool          accumulate) {
    for (size_t t = 0; t < n_frames; ++t) {
        const float * x = in + t * in_dim;
        float *       y = out + t * out_dim;
        for (uint32_t o = 0; o < out_dim; ++o) {
            const float * w   = weight + static_cast<size_t>(o) * in_dim;
            float         acc = bias != nullptr ? bias[o] : 0.0f;
            for (uint32_t i = 0; i < in_dim; ++i) {
                acc += w[i] * x[i];
            }
            if (accumulate) {
                y[o] += acc;
            } else {
                y[o] = acc;
            }
        }
    }
}

bool l2_normalize_f32(const float * src, float * dst, uint32_t dim, float eps, float & out_norm_sq) {
    double sum_sq = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        const double v = static_cast<double>(src[d]);
        if (!std::isfinite(v)) {
            return false;
        }
        sum_sq += v * v;
    }
    if (!std::isfinite(sum_sq)) {
        return false;
    }
    const float norm  = static_cast<float>(std::sqrt(sum_sq));
    const float denom = std::max(norm, eps);
    if (!std::isfinite(denom) || denom <= 0.0f) {
        return false;
    }
    const float inv = 1.0f / denom;
    float       n2  = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
        const float v = src[d] * inv;
        if (!std::isfinite(v)) {
            return false;
        }
        dst[d] = v;
        n2 += v * v;
    }
    if (!std::isfinite(n2)) {
        return false;
    }
    out_norm_sq = n2;
    return true;
}

bool read_exact_bytes(std::FILE * fp, uint64_t offset, void * dst, size_t nbytes, std::string * err) {
    if (nbytes == 0) {
        return true;
    }
    if (!file_seek_u64(fp, offset)) {
        return set_err(err, "failed to seek inside GGUF file");
    }
    const size_t got = std::fread(dst, 1, nbytes, fp);
    if (got != nbytes) {
        return set_err(err, "truncated GGUF file while reading tensor data");
    }
    return true;
}

bool stream_tensor_to_backend(std::FILE *            fp,
                              uint64_t               file_offset,
                              ggml_tensor *          dst,
                              std::vector<uint8_t> & scratch,
                              std::string *          err) {
    const size_t total = ggml_nbytes(dst);
    if (total == 0) {
        return true;
    }
    if (!file_seek_u64(fp, file_offset)) {
        return set_err(err, std::string("failed to seek for tensor: ") + dst->name);
    }
    if (scratch.size() < std::min(total, kFileReadChunkBytes)) {
        scratch.resize(std::min(total, kFileReadChunkBytes));
    }
    size_t done = 0;
    while (done < total) {
        const size_t chunk = std::min(total - done, scratch.size());
        const size_t got   = std::fread(scratch.data(), 1, chunk, fp);
        if (got != chunk) {
            return set_err(err, std::string("short read while loading tensor: ") + dst->name);
        }
        if (!chunk_floats_finite(dst->type, scratch.data(), chunk)) {
            return set_err(err, std::string("non-finite value in GGUF tensor: ") + dst->name);
        }
        ggml_backend_tensor_set(dst, scratch.data(), done, chunk);
        done += chunk;
    }
    return true;
}

struct TensorPlanItem {
    std::string    name;
    uint64_t       file_offset = 0;
    ggml_type      type        = GGML_TYPE_F32;
    int            n_dims      = 0;
    int64_t        ne[4]       = { 1, 1, 1, 1 };
    ggml_tensor ** dst_slot    = nullptr;
};

struct LayerWeights {
    ggml_tensor * attn_norm_w   = nullptr;
    ggml_tensor * attn_norm_b   = nullptr;
    ggml_tensor * attn_qkv_w    = nullptr;
    ggml_tensor * attn_qkv_b    = nullptr;
    ggml_tensor * attn_output_w = nullptr;
    ggml_tensor * attn_output_b = nullptr;
    ggml_tensor * attn_scale    = nullptr;

    ggml_tensor * ffn_norm_w    = nullptr;
    ggml_tensor * ffn_norm_b    = nullptr;
    ggml_tensor * ffn_up_w      = nullptr;
    ggml_tensor * ffn_up_b      = nullptr;
    ggml_tensor * ffn_gate_up_w = nullptr;
    ggml_tensor * ffn_down_w    = nullptr;
    ggml_tensor * ffn_down_b    = nullptr;
    ggml_tensor * ffn_scale     = nullptr;
};

struct BlockWeights {
    MossAudioStageConfig      cfg;
    ggml_tensor *             in_proj_w  = nullptr;
    ggml_tensor *             in_proj_b  = nullptr;
    ggml_tensor *             out_proj_w = nullptr;
    ggml_tensor *             out_proj_b = nullptr;
    std::vector<LayerWeights> layers;
};

struct StageKvRing {
    std::vector<ggml_tensor *> k_ring; // [head_dim, context_tokens, num_heads, 1]
    std::vector<ggml_tensor *> v_ring; // [head_dim, context_tokens, num_heads, 1]
    int64_t                    offset = 0;
};

struct QuantizerCodebookHost {
    std::vector<float> codebook;      // [codebook_size, codebook_dim] raw F32
    std::vector<float> codebook_norm; // [codebook_size, codebook_dim] L2-normalized F32 (RLFQ) or raw copy (RVQ)
    std::vector<float> codebook_sq;   // [codebook_size] squared norm of codebook_norm rows

    std::vector<float> in_proj_w; // [codebook_dim, rvq_dim] (encoder)
    std::vector<float> in_proj_b; // [codebook_dim]
    std::vector<float> out_proj_w; // [rvq_dim, codebook_dim] (shared)
    std::vector<float> out_proj_b; // [rvq_dim]
};

struct QuantizerHost {
    MossAudioQuantizerConfig           cfg;
    bool                               is_rlfq = true;
    std::vector<float>                 in_proj_w;  // [rvq_dim, input_dim] (optional)
    std::vector<float>                 in_proj_b;  // [rvq_dim]
    std::vector<float>                 out_proj_w; // [output_dim, rvq_dim] (optional)
    std::vector<float>                 out_proj_b; // [output_dim]
    std::vector<QuantizerCodebookHost> vqs;
};

struct SideRuntime {
    std::vector<MossAudioStageConfig> stages;
    std::vector<BlockWeights>         blocks; // One entry per Transformer stage in `stages`.
    std::vector<int>                  stage_to_block;

    UniqueGgmlCtx            kv_ctx;
    UniqueBackendBuf         kv_buf;
    std::vector<StageKvRing> kv_rings; // Indexed by block index.
    int64_t                  stream_frames   = 0;
    bool                     stream_poisoned = false;
};

bool is_valid_weight_matrix_type(ggml_type t) {
    if (t < 0 || t >= GGML_TYPE_COUNT) {
        return false;
    }
    if (t == GGML_TYPE_I8 || t == GGML_TYPE_I16 || t == GGML_TYPE_I32 || t == GGML_TYPE_I64 || t == GGML_TYPE_F64) {
        return false;
    }
    return ggml_type_size(t) > 0 && ggml_blck_size(t) > 0;
}

bool validate_meta_tensor(const gguf_context * ctx,
                          ggml_context *       meta_ctx,
                          uint64_t             data_offset,
                          uint64_t             file_size,
                          const std::string &  name,
                          int                  expected_dims,
                          int64_t              ne0,
                          int64_t              ne1,
                          bool                 require_f32,
                          bool                 required,
                          TensorPlanItem *     out_item,
                          bool *               out_found,
                          std::string *        err) {
    if (out_found != nullptr) {
        *out_found = false;
    }
    const int64_t tid = gguf_find_tensor(ctx, name.c_str());
    if (tid < 0) {
        if (required) {
            return set_err(err, "missing required GGUF tensor: " + name);
        }
        return true;
    }

    ggml_tensor * t = ggml_get_tensor(meta_ctx, name.c_str());
    if (t == nullptr) {
        return set_err(err, "GGUF tensor descriptor missing in meta context: " + name);
    }

    if (require_f32) {
        if (t->type != GGML_TYPE_F32) {
            return set_err(err, "GGUF tensor must be F32: " + name);
        }
    } else {
        if (!is_valid_weight_matrix_type(t->type)) {
            return set_err(err, "GGUF tensor has unsupported weight type: " + name);
        }
    }

    if (expected_dims == 1) {
        if (t->ne[0] != ne0 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) {
            return set_err(err, "GGUF 1D tensor shape mismatch for: " + name);
        }
    } else if (expected_dims == 2) {
        if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1) {
            return set_err(err, "GGUF 2D tensor shape mismatch for: " + name);
        }
    } else {
        return set_err(err, "internal error: unexpected tensor rank check");
    }

    const uint64_t rel_off = static_cast<uint64_t>(gguf_get_tensor_offset(ctx, tid));
    const uint64_t nbytes  = static_cast<uint64_t>(ggml_nbytes(t));
    uint64_t       abs_off = 0;
    uint64_t       end_off = 0;
    if (!checked_add_u64(data_offset, rel_off, abs_off) || !checked_add_u64(abs_off, nbytes, end_off) ||
        end_off > file_size) {
        return set_err(err, "GGUF tensor data extends past end of file: " + name);
    }

    if (out_item != nullptr) {
        out_item->name        = name;
        out_item->file_offset = abs_off;
        out_item->type        = t->type;
        out_item->n_dims      = expected_dims;
        out_item->ne[0]       = t->ne[0];
        out_item->ne[1]       = t->ne[1];
        out_item->ne[2]       = 1;
        out_item->ne[3]       = 1;
    }
    if (out_found != nullptr) {
        *out_found = true;
    }
    return true;
}

bool read_host_f32_tensor(const gguf_context * ctx,
                          ggml_context *       meta_ctx,
                          std::FILE *          fp,
                          uint64_t             data_offset,
                          uint64_t             file_size,
                          const std::string &  name,
                          int                  expected_dims,
                          int64_t              ne0,
                          int64_t              ne1,
                          bool                 required,
                          std::vector<float> & out,
                          std::string *        err) {
    TensorPlanItem item;
    bool           found = false;
    if (!validate_meta_tensor(ctx, meta_ctx, data_offset, file_size, name, expected_dims, ne0, ne1,
                              /*require_f32=*/true, required, &item, &found, err)) {
        return false;
    }
    if (!found) {
        out.clear();
        return true;
    }
    size_t nelem = 0;
    if (!checked_mul_size(static_cast<size_t>(item.ne[0]), static_cast<size_t>(item.ne[1]), nelem)) {
        return set_err(err, "tensor element count overflow: " + name);
    }
    out.resize(nelem);
    size_t nbytes = 0;
    if (!checked_mul_size(nelem, sizeof(float), nbytes)) {
        return set_err(err, "tensor byte count overflow: " + name);
    }
    if (!read_exact_bytes(fp, item.file_offset, out.data(), nbytes, err)) {
        out.clear();
        return false;
    }
    if (!all_finite_f32(out.data(), out.size())) {
        out.clear();
        return set_err(err, "non-finite value in GGUF tensor: " + name);
    }
    return true;
}

ggml_tensor * apply_gated_activation(ggml_context * ctx, ggml_tensor * x, const std::string & gating) {
    if (gating == "silu") {
        return ggml_silu(ctx, x);
    }
    if (gating == "gelu") {
        return ggml_gelu_erf(ctx, x);
    }
    if (gating == "relu") {
        return ggml_relu(ctx, x);
    }
    if (gating == "sigmoid") {
        return ggml_sigmoid(ctx, x);
    }
    if (gating == "tanh") {
        return ggml_tanh(ctx, x);
    }
    return ggml_silu(ctx, x);
}

} // namespace

std::vector<uint32_t> MossAudioCodecConfig::encoder_block_contexts() const {
    std::vector<uint32_t> out;
    for (const auto & st : encoder_stages) {
        if (!st.is_patch) {
            out.push_back(st.context_tokens);
        }
    }
    return out;
}

std::vector<uint32_t> MossAudioCodecConfig::decoder_block_contexts() const {
    std::vector<uint32_t> out;
    for (const auto & st : decoder_stages) {
        if (!st.is_patch) {
            out.push_back(st.context_tokens);
        }
    }
    return out;
}

bool interleave_pcm_and_pad(const float *        pcm_planar,
                            size_t               n_channels,
                            size_t               n_samples,
                            size_t               downsample_rate,
                            bool                 enable_interleave,
                            std::vector<float> & out_interleaved,
                            size_t *             out_padded_samples,
                            std::string *        err) {
    if (n_channels == 0 || n_channels > kMaxChannels) {
        return set_err(err, "invalid n_channels for PCM interleaving");
    }
    if (downsample_rate == 0) {
        return set_err(err, "downsample_rate must be > 0");
    }
    if (n_samples > 0 && pcm_planar == nullptr) {
        return set_err(err, "null pcm_planar pointer");
    }
    if (n_channels > 1 && !enable_interleave) {
        return set_err(err, "multi-channel non-interleaved layout is not supported");
    }

    size_t padded = n_samples;
    if (n_samples == 0) {
        padded = 0;
    } else if (n_samples % downsample_rate != 0) {
        const size_t rem = downsample_rate - (n_samples % downsample_rate);
        if (n_samples > std::numeric_limits<size_t>::max() - rem) {
            return set_err(err, "padded sample count overflow");
        }
        padded = n_samples + rem;
    }

    size_t total = 0;
    if (!checked_mul_size(padded, n_channels, total)) {
        return set_err(err, "interleaved PCM buffer size overflow");
    }

    out_interleaved.assign(total, 0.0f);
    if (n_channels == 1) {
        if (n_samples > 0) {
            std::memcpy(out_interleaved.data(), pcm_planar, n_samples * sizeof(float));
        }
    } else {
        for (size_t c = 0; c < n_channels; ++c) {
            const float * ch = pcm_planar + c * n_samples;
            for (size_t t = 0; t < n_samples; ++t) {
                out_interleaved[t * n_channels + c] = ch[t];
            }
        }
    }
    if (out_padded_samples != nullptr) {
        *out_padded_samples = padded;
    }
    return true;
}

bool deinterleave_pcm(const float *        pcm_interleaved,
                      size_t               n_interleaved_samples,
                      size_t               n_channels,
                      bool                 enable_interleave,
                      std::vector<float> & out_planar,
                      std::string *        err) {
    if (n_channels == 0 || n_channels > kMaxChannels) {
        return set_err(err, "invalid n_channels for PCM deinterleaving");
    }
    if (n_interleaved_samples > 0 && pcm_interleaved == nullptr) {
        return set_err(err, "null pcm_interleaved pointer");
    }
    if (n_channels > 1 && !enable_interleave) {
        return set_err(err, "multi-channel non-interleaved layout is not supported");
    }
    if (n_interleaved_samples % n_channels != 0) {
        return set_err(err, "interleaved sample count is not divisible by n_channels");
    }

    const size_t n_samples = n_interleaved_samples / n_channels;
    out_planar.resize(n_interleaved_samples);
    if (n_channels == 1) {
        if (n_interleaved_samples > 0) {
            std::memcpy(out_planar.data(), pcm_interleaved, n_interleaved_samples * sizeof(float));
        }
        return true;
    }
    for (size_t t = 0; t < n_samples; ++t) {
        for (size_t c = 0; c < n_channels; ++c) {
            out_planar[c * n_samples + t] = pcm_interleaved[t * n_channels + c];
        }
    }
    return true;
}

void codes_quantizer_major_to_frame_major(const int32_t *        src_qm,
                                          size_t                 n_quantizers,
                                          size_t                 n_frames,
                                          std::vector<int32_t> & dst_fm) {
    dst_fm.resize(n_quantizers * n_frames);
    for (size_t q = 0; q < n_quantizers; ++q) {
        for (size_t t = 0; t < n_frames; ++t) {
            dst_fm[t * n_quantizers + q] = src_qm[q * n_frames + t];
        }
    }
}

void codes_frame_major_to_quantizer_major(const int32_t *        src_fm,
                                          size_t                 n_frames,
                                          size_t                 n_quantizers,
                                          std::vector<int32_t> & dst_qm) {
    dst_qm.resize(n_quantizers * n_frames);
    for (size_t t = 0; t < n_frames; ++t) {
        for (size_t q = 0; q < n_quantizers; ++q) {
            dst_qm[q * n_frames + t] = src_fm[t * n_quantizers + q];
        }
    }
}

struct MossAudioCodec::Impl {
    bool                 loaded = false;
    MossAudioCodecConfig cfg;
    MossAudioCodecParams params;
    ggml_type            kv_type = GGML_TYPE_F32;

    UniqueBackend    owned_cpu_backend;
    ggml_backend_t   primary_backend  = nullptr;
    ggml_backend_t   cpu_backend      = nullptr;
    bool             use_sched        = false;
    size_t           sched_graph_size = 0;
    UniqueGallocr    galloc;
    UniqueSched      sched;

    UniqueGgmlCtx    weights_ctx;
    UniqueBackendBuf weights_buf;

    SideRuntime                    encoder;
    SideRuntime                    decoder;
    QuantizerHost                  quantizer;
    std::vector<std::vector<float>> encode_staged_planar;

    void clear() {
        loaded = false;
        cfg    = {};
        encode_staged_planar.clear();
        encoder = {};
        decoder = {};
        quantizer = {};
        weights_buf.reset();
        weights_ctx.reset();
        sched.reset();
        galloc.reset();
        primary_backend  = nullptr;
        cpu_backend      = nullptr;
        owned_cpu_backend.reset();
        use_sched        = false;
        sched_graph_size = 0;
    }

    bool init_side_kv(SideRuntime & side, std::string * err) {
        side.kv_rings.clear();
        side.kv_buf.reset();
        side.kv_ctx.reset();
        side.stream_frames   = 0;
        side.stream_poisoned = false;

        if (side.blocks.empty()) {
            return true;
        }

        size_t total_kv_tensors = 0;
        for (const auto & blk : side.blocks) {
            total_kv_tensors += static_cast<size_t>(blk.cfg.num_layers) * 2u;
        }

        const size_t ctx_bytes = ggml_tensor_overhead() * (total_kv_tensors + 8u);
        ggml_init_params init_p{ ctx_bytes, nullptr, true };
        side.kv_ctx.reset(ggml_init(init_p));
        if (!side.kv_ctx) {
            return set_err(err, "failed to allocate ggml_context for ring KV cache");
        }

        side.kv_rings.resize(side.blocks.size());
        for (size_t bi = 0; bi < side.blocks.size(); ++bi) {
            const auto & blk      = side.blocks[bi].cfg;
            const int64_t head_dim = static_cast<int64_t>(blk.d_model / blk.num_heads);
            const int64_t ctx_len  = static_cast<int64_t>(blk.context_tokens);
            const int64_t n_heads  = static_cast<int64_t>(blk.num_heads);

            auto & ring = side.kv_rings[bi];
            ring.offset = 0;
            ring.k_ring.resize(blk.num_layers, nullptr);
            ring.v_ring.resize(blk.num_layers, nullptr);
            for (uint32_t l = 0; l < blk.num_layers; ++l) {
                ring.k_ring[l] = ggml_new_tensor_4d(side.kv_ctx.get(), kv_type, head_dim, ctx_len, n_heads, 1);
                ring.v_ring[l] = ggml_new_tensor_4d(side.kv_ctx.get(), kv_type, head_dim, ctx_len, n_heads, 1);
                if (ring.k_ring[l] == nullptr || ring.v_ring[l] == nullptr) {
                    return set_err(err, "failed to create ring KV cache tensors");
                }
            }
        }

        side.kv_buf.reset(ggml_backend_alloc_ctx_tensors(side.kv_ctx.get(), primary_backend));
        if (!side.kv_buf) {
            return set_err(err, "failed to allocate backend buffer for ring KV cache");
        }
        ggml_backend_buffer_clear(side.kv_buf.get(), 0);
        return true;
    }

    void reset_side(SideRuntime & side) {
        if (side.kv_buf) {
            ggml_backend_buffer_clear(side.kv_buf.get(), 0);
        }
        for (auto & ring : side.kv_rings) {
            ring.offset = 0;
        }
        side.stream_frames   = 0;
        side.stream_poisoned = false;
    }

    // Run a single Transformer block step [in_dim, T] -> [out_dim, T].
    // When ring != nullptr, reads past context from ring and writes updated keys/values back to ring
    // (advancing ring->offset by T on success). When ring == nullptr, runs a single full-sequence pass.
    bool run_block_step(const BlockWeights & blk,
                        const float *        in_data,
                        int64_t              n_tokens,
                        StageKvRing *        ring,
                        float *              out_data,
                        std::string *        err) {
        if (n_tokens <= 0) {
            return true;
        }
        if (ring != nullptr &&
            (ring->offset < 0 || n_tokens > std::numeric_limits<int32_t>::max() - ring->offset)) {
            return set_err(err, "streaming token position exceeds int32 range");
        }
        if (ring == nullptr && n_tokens > std::numeric_limits<int32_t>::max()) {
            return set_err(err, "token count exceeds int32 range");
        }

        const auto &  sc        = blk.cfg;
        const int64_t head_dim  = static_cast<int64_t>(sc.d_model / sc.num_heads);
        const int64_t n_heads   = static_cast<int64_t>(sc.num_heads);
        const int64_t ctx_cap   = static_cast<int64_t>(sc.context_tokens);
        const int64_t offset    = ring != nullptr ? ring->offset : 0;
        const int64_t n_hist    = ring != nullptr ? std::min<int64_t>(offset, ctx_cap) : 0;
        const int64_t n_kv      = n_hist + n_tokens;
        const bool    use_gelu_tanh = (cfg.activation == "gelu" || cfg.activation == "gelu_tanh");
        const float   attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        // Build per-stage ggml graph (bounded nodes: ~64 per layer).
        const size_t max_nodes = compute_block_graph_capacity(sc.num_layers);
        const size_t ctx_mem =
            ggml_tensor_overhead() * (max_nodes * 2u) + ggml_graph_overhead_custom(max_nodes, false);

        ggml_init_params gparams{ ctx_mem, nullptr, true };
        UniqueGgmlCtx    gctx(ggml_init(gparams));
        if (!gctx) {
            return set_err(err, "failed to create ggml graph context");
        }
        ggml_context * ctx = gctx.get();
        ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, max_nodes, false);
        if (gf == nullptr) {
            return set_err(err, "failed to create ggml compute graph");
        }

        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sc.input_dim, n_tokens);
        ggml_set_name(inp, "moss_audio.inp");
        ggml_set_input(inp);

        ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(positions, "moss_audio.positions");
        ggml_set_input(positions);

        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tokens, 1, 1);
        ggml_set_name(mask, "moss_audio.mask");
        ggml_set_input(mask);

        // Input projection: [input_dim, T] -> [d_model, T]
        ggml_tensor * cur = ggml_mul_mat(ctx, blk.in_proj_w, inp);
        if (blk.in_proj_b != nullptr) {
            cur = ggml_add(ctx, cur, blk.in_proj_b);
        }

        // Precompute ring writeback geometry when stateful streaming is active.
        int64_t n_write   = 0;
        int64_t src_start = 0;
        int64_t dst_start = 0;
        int64_t n_part1   = 0;
        int64_t n_part2   = 0;
        if (ring != nullptr) {
            n_write          = std::min<int64_t>(n_tokens, ctx_cap);
            src_start        = n_tokens - n_write;
            const int64_t fp = offset + src_start;
            dst_start        = fp % ctx_cap;
            n_part1          = std::min<int64_t>(n_write, ctx_cap - dst_start);
            n_part2          = n_write - n_part1;
        }

        const bool is_rms_f32 = (sc.norm == "rms_norm_f32");
        const bool is_rms     = (sc.norm == "rms_norm" || is_rms_f32);
        const float norm_eps  = is_rms_f32 ? 1e-8f : cfg.norm_eps;

        for (uint32_t l = 0; l < sc.num_layers; ++l) {
            const auto & lw = blk.layers[l];

            // 1. Pre-attention normalization
            ggml_tensor * h = is_rms ? ggml_rms_norm(ctx, cur, norm_eps) : ggml_norm(ctx, cur, norm_eps);
            h               = ggml_mul(ctx, h, lw.attn_norm_w);
            if (lw.attn_norm_b != nullptr) {
                h = ggml_add(ctx, h, lw.attn_norm_b);
            }

            // 2. QKV projection (weight passed directly to ggml_mul_mat without cast)
            ggml_tensor * qkv = ggml_mul_mat(ctx, lw.attn_qkv_w, h);
            if (lw.attn_qkv_b != nullptr) {
                qkv = ggml_add(ctx, qkv, lw.attn_qkv_b);
            }

            const size_t head_bytes = static_cast<size_t>(head_dim) * sizeof(float);
            const size_t dim_bytes  = static_cast<size_t>(sc.d_model) * sizeof(float);

            ggml_tensor * q = ggml_cont(
                ctx, ggml_view_3d(ctx, qkv, head_dim, n_heads, n_tokens, head_bytes, qkv->nb[1], 0));
            ggml_tensor * k = ggml_cont(
                ctx, ggml_view_3d(ctx, qkv, head_dim, n_heads, n_tokens, head_bytes, qkv->nb[1], dim_bytes));
            ggml_tensor * v = ggml_cont(
                ctx, ggml_view_3d(ctx, qkv, head_dim, n_heads, n_tokens, head_bytes, qkv->nb[1], 2u * dim_bytes));

            // 3. RoPE (GGML_ROPE_TYPE_NORMAL, max_period=10000)
            q = ggml_rope_ext(ctx, q, positions, nullptr, static_cast<int>(head_dim), GGML_ROPE_TYPE_NORMAL, 0,
                              sc.max_period, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, positions, nullptr, static_cast<int>(head_dim), GGML_ROPE_TYPE_NORMAL, 0,
                              sc.max_period, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // Permute to [head_dim, T, n_heads]
            ggml_tensor * q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * k_perm = ggml_permute(ctx, k, 0, 2, 1, 3);
            ggml_tensor * v_perm = ggml_permute(ctx, v, 0, 2, 1, 3);

            // Materialize contiguous [head_dim, T, n_heads] in active KV dtype (F32 or F16)
            ggml_tensor * k_cur = (kv_type == GGML_TYPE_F32) ? ggml_cont(ctx, k_perm) : ggml_cast(ctx, k_perm, kv_type);
            ggml_tensor * v_cur = (kv_type == GGML_TYPE_F32) ? ggml_cont(ctx, v_perm) : ggml_cast(ctx, v_perm, kv_type);

            ggml_tensor * k_all = k_cur;
            ggml_tensor * v_all = v_cur;
            if (n_hist > 0) {
                ggml_tensor * kr     = ring->k_ring[l];
                ggml_tensor * vr     = ring->v_ring[l];
                ggml_tensor * k_hist = ggml_view_3d(ctx, kr, head_dim, n_hist, n_heads, kr->nb[1], kr->nb[2], 0);
                ggml_tensor * v_hist = ggml_view_3d(ctx, vr, head_dim, n_hist, n_heads, vr->nb[1], vr->nb[2], 0);
                k_all                = ggml_concat(ctx, k_hist, k_cur, 1);
                v_all                = ggml_concat(ctx, v_hist, v_cur, 1);
            }

            // 4. Causal sliding-window Flash Attention (F16 mask)
            ggml_tensor * attn = ggml_flash_attn_ext(ctx, q_perm, k_all, v_all, mask, attn_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
            attn = ggml_reshape_2d(ctx, attn, sc.d_model, n_tokens);

            // Output projection + optional LayerScale + residual
            ggml_tensor * attn_out = ggml_mul_mat(ctx, lw.attn_output_w, attn);
            if (lw.attn_output_b != nullptr) {
                attn_out = ggml_add(ctx, attn_out, lw.attn_output_b);
            }
            if (lw.attn_scale != nullptr) {
                attn_out = ggml_mul(ctx, attn_out, lw.attn_scale);
            }
            cur = ggml_add(ctx, cur, attn_out);

            // Expand layer attention path BEFORE scheduling in-place KV ring writebacks so
            // k_hist / v_hist are always consumed before k_ring / v_ring are overwritten.
            ggml_build_forward_expand(gf, cur);

            if (ring != nullptr && n_write > 0) {
                ggml_tensor * kr = ring->k_ring[l];
                ggml_tensor * vr = ring->v_ring[l];

                ggml_tensor * k_src1 = ggml_view_3d(ctx, k_cur, head_dim, n_part1, n_heads, k_cur->nb[1], k_cur->nb[2],
                                                    static_cast<size_t>(src_start) * k_cur->nb[1]);
                ggml_tensor * k_dst1 = ggml_view_3d(ctx, kr, head_dim, n_part1, n_heads, kr->nb[1], kr->nb[2],
                                                    static_cast<size_t>(dst_start) * kr->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, k_src1, k_dst1));

                ggml_tensor * v_src1 = ggml_view_3d(ctx, v_cur, head_dim, n_part1, n_heads, v_cur->nb[1], v_cur->nb[2],
                                                    static_cast<size_t>(src_start) * v_cur->nb[1]);
                ggml_tensor * v_dst1 = ggml_view_3d(ctx, vr, head_dim, n_part1, n_heads, vr->nb[1], vr->nb[2],
                                                    static_cast<size_t>(dst_start) * vr->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, v_src1, v_dst1));

                if (n_part2 > 0) {
                    ggml_tensor * k_src2 =
                        ggml_view_3d(ctx, k_cur, head_dim, n_part2, n_heads, k_cur->nb[1], k_cur->nb[2],
                                     static_cast<size_t>(src_start + n_part1) * k_cur->nb[1]);
                    ggml_tensor * k_dst2 = ggml_view_3d(ctx, kr, head_dim, n_part2, n_heads, kr->nb[1], kr->nb[2], 0);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, k_src2, k_dst2));

                    ggml_tensor * v_src2 =
                        ggml_view_3d(ctx, v_cur, head_dim, n_part2, n_heads, v_cur->nb[1], v_cur->nb[2],
                                     static_cast<size_t>(src_start + n_part1) * v_cur->nb[1]);
                    ggml_tensor * v_dst2 = ggml_view_3d(ctx, vr, head_dim, n_part2, n_heads, vr->nb[1], vr->nb[2], 0);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, v_src2, v_dst2));
                }
            }

            // 5. Pre-FFN normalization + FFN + optional LayerScale + residual
            ggml_tensor * h2 = is_rms ? ggml_rms_norm(ctx, cur, norm_eps) : ggml_norm(ctx, cur, norm_eps);
            h2               = ggml_mul(ctx, h2, lw.ffn_norm_w);
            if (lw.ffn_norm_b != nullptr) {
                h2 = ggml_add(ctx, h2, lw.ffn_norm_b);
            }

            ggml_tensor * ffn = nullptr;
            if (sc.gating == "none") {
                ffn = ggml_mul_mat(ctx, lw.ffn_up_w, h2);
                if (lw.ffn_up_b != nullptr) {
                    ffn = ggml_add(ctx, ffn, lw.ffn_up_b);
                }
                ffn = use_gelu_tanh ? ggml_gelu(ctx, ffn) : ggml_gelu_erf(ctx, ffn);
                ffn = ggml_mul_mat(ctx, lw.ffn_down_w, ffn);
                if (lw.ffn_down_b != nullptr) {
                    ffn = ggml_add(ctx, ffn, lw.ffn_down_b);
                }
            } else {
                ggml_tensor * gu     = ggml_mul_mat(ctx, lw.ffn_gate_up_w, h2);
                const int64_t hidden = gu->ne[0] / 2;
                ggml_tensor * gate   = ggml_cont(ctx, ggml_view_2d(ctx, gu, hidden, n_tokens, gu->nb[1], 0));
                ggml_tensor * up     = ggml_cont(ctx, ggml_view_2d(ctx, gu, hidden, n_tokens, gu->nb[1],
                                                                   static_cast<size_t>(hidden) * sizeof(float)));
                gate                 = apply_gated_activation(ctx, gate, sc.gating);
                ffn                  = ggml_mul_mat(ctx, lw.ffn_down_w, ggml_mul(ctx, gate, up));
            }

            if (lw.ffn_scale != nullptr) {
                ffn = ggml_mul(ctx, ffn, lw.ffn_scale);
            }
            cur = ggml_add(ctx, cur, ffn);
            ggml_build_forward_expand(gf, cur);
        }

        // Output projection: [d_model, T] -> [output_dim, T]
        ggml_tensor * out = ggml_mul_mat(ctx, blk.out_proj_w, cur);
        if (blk.out_proj_b != nullptr) {
            out = ggml_add(ctx, out, blk.out_proj_b);
        }
        ggml_set_name(out, "moss_audio.out");
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        // Allocate compute graph
        if (use_sched) {
            const size_t n_nodes   = static_cast<size_t>(ggml_graph_n_nodes(gf));
            const size_t est_leafs = static_cast<size_t>(sc.num_layers) * 20u + 32u;
            if (n_nodes + est_leafs >= sched_graph_size) {
                return set_err(err, "compute graph exceeds scheduler hash capacity");
            }
            ggml_backend_sched_reset(sched.get());
            if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                return set_err(err, "ggml_backend_sched_alloc_graph failed");
            }
        } else {
            if (!ggml_gallocr_reserve(galloc.get(), gf) || !ggml_gallocr_alloc_graph(galloc.get(), gf)) {
                return set_err(err, "ggml_gallocr_alloc_graph failed");
            }
        }

        // Populate inputs: inp, positions, and F16 causal sliding-window mask
        size_t inp_elems = 0;
        size_t inp_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(sc.input_dim), inp_elems) ||
            !checked_mul_size(inp_elems, sizeof(float), inp_bytes)) {
            return set_err(err, "stage input byte size overflow");
        }
        ggml_backend_tensor_set(inp, in_data, 0, inp_bytes);

        std::vector<int32_t> pos_buf(static_cast<size_t>(n_tokens));
        for (int64_t i = 0; i < n_tokens; ++i) {
            pos_buf[static_cast<size_t>(i)] = static_cast<int32_t>(offset + i);
        }
        ggml_backend_tensor_set(positions, pos_buf.data(), 0, pos_buf.size() * sizeof(int32_t));

        std::vector<int64_t> key_pos(static_cast<size_t>(n_kv), -1);
        if (n_hist > 0) {
            if (offset <= ctx_cap) {
                for (int64_t j = 0; j < n_hist; ++j) {
                    key_pos[static_cast<size_t>(j)] = j;
                }
            } else {
                const int64_t last    = offset - 1;
                const int64_t end_idx = last % ctx_cap;
                for (int64_t j = 0; j < ctx_cap; ++j) {
                    const int64_t delta = j - end_idx;
                    key_pos[static_cast<size_t>(j)] = delta <= 0 ? (last + delta) : (last + delta - ctx_cap);
                }
            }
        }
        for (int64_t i = 0; i < n_tokens; ++i) {
            key_pos[static_cast<size_t>(n_hist + i)] = offset + i;
        }

        size_t mask_elems = 0;
        if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(n_kv), mask_elems)) {
            return set_err(err, "attention mask size overflow");
        }
        const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        std::vector<ggml_fp16_t> mask_buf(mask_elems, ninf_f16);
        for (int64_t iq = 0; iq < n_tokens; ++iq) {
            const int64_t pq  = offset + iq;
            ggml_fp16_t * row = mask_buf.data() + static_cast<size_t>(iq) * static_cast<size_t>(n_kv);
            for (int64_t ik = 0; ik < n_kv; ++ik) {
                const int64_t pk = key_pos[static_cast<size_t>(ik)];
                if (pk < 0) {
                    continue;
                }
                const int64_t delta = pq - pk;
                const bool    ok    = (!sc.causal || delta >= 0) && (delta < ctx_cap);
                if (ok) {
                    row[static_cast<size_t>(ik)] = zero_f16;
                }
            }
        }
        ggml_backend_tensor_set(mask, mask_buf.data(), 0, mask_buf.size() * sizeof(ggml_fp16_t));

        const ggml_status st = use_sched ? ggml_backend_sched_graph_compute(sched.get(), gf)
                                         : ggml_backend_graph_compute(primary_backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            return set_err(err, "ggml graph execution failed");
        }

        size_t out_elems = 0;
        size_t out_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(sc.output_dim), out_elems) ||
            !checked_mul_size(out_elems, sizeof(float), out_bytes)) {
            return set_err(err, "stage output byte size overflow");
        }
        ggml_backend_tensor_get(out, out_data, 0, out_bytes);

        if (ring != nullptr) {
            ring->offset += n_tokens;
        }
        return true;
    }

    // Run a Transformer block, automatically sub-chunking if n_tokens exceeds the non-streaming
    // stage token budget (using a temporary scratch KV ring when stateless).
    bool run_block(const BlockWeights &       blk,
                   const std::vector<float> & in,
                   int64_t                    n_tokens,
                   StageKvRing *              persistent_ring,
                   std::vector<float> &       out,
                   std::string *              err) {
        size_t out_elems = 0;
        if (!checked_mul_size(static_cast<size_t>(n_tokens), static_cast<size_t>(blk.cfg.output_dim), out_elems)) {
            return set_err(err, "stage output size overflow");
        }
        out.resize(out_elems);

        const int64_t max_step =
            std::max<int64_t>(256, params.max_non_streaming_stage_tokens > 0 ? params.max_non_streaming_stage_tokens
                                                                             : 1024);

        if (persistent_ring != nullptr) {
            if (!blk.cfg.causal) {
                return set_err(err, "non-causal Transformer block cannot run in streaming mode");
            }
            int64_t done = 0;
            while (done < n_tokens) {
                const int64_t step = std::min<int64_t>(n_tokens - done, max_step);
                const float * src  = in.data() + static_cast<size_t>(done) * blk.cfg.input_dim;
                float *       dst  = out.data() + static_cast<size_t>(done) * blk.cfg.output_dim;
                if (!run_block_step(blk, src, step, persistent_ring, dst, err)) {
                    return false;
                }
                done += step;
            }
            return true;
        }

        // Stateless full-sequence execution: single pass when within budget, or temporary ring
        // sub-chunking for very long sequences so peak mask memory stays bounded.
        if (n_tokens <= max_step) {
            return run_block_step(blk, in.data(), n_tokens, nullptr, out.data(), err);
        }

        if (!blk.cfg.causal) {
            return set_err(err, "non-causal Transformer block cannot sub-chunk beyond max_non_streaming_stage_tokens");
        }

        const auto &  sc       = blk.cfg;
        const int64_t head_dim = static_cast<int64_t>(sc.d_model / sc.num_heads);
        const int64_t ctx_len  = static_cast<int64_t>(sc.context_tokens);
        const int64_t n_heads  = static_cast<int64_t>(sc.num_heads);

        const size_t  ctx_bytes = ggml_tensor_overhead() * (static_cast<size_t>(sc.num_layers) * 2u + 8u);
        UniqueGgmlCtx tmp_ctx(ggml_init(ggml_init_params{ ctx_bytes, nullptr, true }));
        if (!tmp_ctx) {
            return set_err(err, "failed to create temporary ring KV context");
        }

        StageKvRing tmp_ring;
        tmp_ring.k_ring.resize(sc.num_layers, nullptr);
        tmp_ring.v_ring.resize(sc.num_layers, nullptr);
        for (uint32_t l = 0; l < sc.num_layers; ++l) {
            tmp_ring.k_ring[l] = ggml_new_tensor_4d(tmp_ctx.get(), kv_type, head_dim, ctx_len, n_heads, 1);
            tmp_ring.v_ring[l] = ggml_new_tensor_4d(tmp_ctx.get(), kv_type, head_dim, ctx_len, n_heads, 1);
            if (tmp_ring.k_ring[l] == nullptr || tmp_ring.v_ring[l] == nullptr) {
                return set_err(err, "failed to create temporary ring KV tensors");
            }
        }
        UniqueBackendBuf tmp_buf(ggml_backend_alloc_ctx_tensors(tmp_ctx.get(), primary_backend));
        if (!tmp_buf) {
            return set_err(err, "failed to allocate temporary ring KV buffer");
        }
        ggml_backend_buffer_clear(tmp_buf.get(), 0);

        int64_t done = 0;
        while (done < n_tokens) {
            const int64_t step = std::min<int64_t>(n_tokens - done, max_step);
            const float * src  = in.data() + static_cast<size_t>(done) * sc.input_dim;
            float *       dst  = out.data() + static_cast<size_t>(done) * sc.output_dim;
            if (!run_block_step(blk, src, step, &tmp_ring, dst, err)) {
                return false;
            }
            done += step;
        }
        return true;
    }

    bool run_side_pipeline(SideRuntime &              side,
                           bool                       is_encoder,
                           const std::vector<float> & input,
                           int64_t                    in_len,
                           uint32_t                   in_dim,
                           bool                       streaming,
                           std::vector<float> &       output,
                           std::string *              err) {
        std::vector<float> cur = input;
        std::vector<float> next;
        int64_t            cur_len      = in_len;
        uint32_t           cur_dim      = in_dim;
        bool               touched_ring = false;

        for (size_t s = 0; s < side.stages.size(); ++s) {
            const auto & st = side.stages[s];
            if (st.is_patch) {
                if (is_encoder) {
                    if (!apply_patch_encode(cur, cur_dim, cur_len, st.patch_size, next, err)) {
                        if (streaming && touched_ring) {
                            side.stream_poisoned = true;
                        }
                        output.clear();
                        return false;
                    }
                    cur_len /= static_cast<int64_t>(st.patch_size);
                    cur_dim *= st.patch_size;
                } else {
                    if (!apply_patch_decode(cur, cur_dim, cur_len, st.patch_size, next, err)) {
                        if (streaming && touched_ring) {
                            side.stream_poisoned = true;
                        }
                        output.clear();
                        return false;
                    }
                    cur_dim /= st.patch_size;
                    cur_len *= static_cast<int64_t>(st.patch_size);
                }
                cur.swap(next);
            } else {
                const int bidx = side.stage_to_block[s];
                if (bidx < 0 || static_cast<size_t>(bidx) >= side.blocks.size()) {
                    if (streaming && touched_ring) {
                        side.stream_poisoned = true;
                    }
                    output.clear();
                    return set_err(err, "internal error: invalid stage_to_block mapping");
                }
                StageKvRing * ring = streaming ? &side.kv_rings[static_cast<size_t>(bidx)] : nullptr;
                if (streaming) {
                    touched_ring = true;
                }
                if (!run_block(side.blocks[static_cast<size_t>(bidx)], cur, cur_len, ring, next, err)) {
                    if (streaming && touched_ring) {
                        side.stream_poisoned = true;
                    }
                    output.clear();
                    return false;
                }
                cur_dim = side.blocks[static_cast<size_t>(bidx)].cfg.output_dim;
                cur.swap(next);
            }
        }

        if (!all_finite_f32(cur.data(), cur.size())) {
            if (streaming && touched_ring) {
                side.stream_poisoned = true;
            }
            output.clear();
            return set_err(err, "non-finite values produced by codec pipeline");
        }

        output.swap(cur);
        return true;
    }

    bool resolve_n_quantizers(size_t requested, size_t & out_nq, std::string * err) const {
        if (cfg.quantizer.num_quantizers == 0) {
            return set_err(err, "quantizer is not initialized");
        }
        if (requested == 0) {
            out_nq = cfg.quantizer.num_quantizers;
            return true;
        }
        if (requested > cfg.quantizer.num_quantizers) {
            return set_err(err, "requested n_quantizers exceeds GGUF quantizer.num_quantizers");
        }
        out_nq = requested;
        return true;
    }

    bool decode_codes_to_latents(const int32_t *      codes_fm,
                                 size_t               n_frames,
                                 size_t               n_quantizers,
                                 std::vector<float> & out_latents,
                                 std::string *        err) const {
        if (!loaded) {
            return set_err(err, "codec is not loaded");
        }
        if (cfg.role != MossAudioCodecRole::DECODER && cfg.role != MossAudioCodecRole::UNIFIED) {
            return set_err(err, "loaded GGUF does not contain decoder quantizer projections");
        }
        size_t nq = 0;
        if (!resolve_n_quantizers(n_quantizers, nq, err)) {
            return false;
        }
        const auto & qcfg = quantizer.cfg;
        if (quantizer.out_proj_w.empty() && qcfg.rvq_dim != qcfg.output_dim) {
            return set_err(err, "missing quantizer.out_proj.weight for rvq_dim != output_dim");
        }
        if (n_frames == 0) {
            out_latents.clear();
            return true;
        }
        if (codes_fm == nullptr) {
            return set_err(err, "null codes_fm pointer");
        }
        for (size_t t = 0; t < n_frames; ++t) {
            for (size_t q = 0; q < nq; ++q) {
                const int32_t code = codes_fm[t * nq + q];
                if (code < 0 || static_cast<uint32_t>(code) >= qcfg.codebook_size) {
                    return set_err(err, "audio code index out of codebook bounds");
                }
            }
        }

        size_t emb_elems = 0;
        size_t gath_elems = 0;
        if (!checked_mul_size(n_frames, qcfg.rvq_dim, emb_elems) ||
            !checked_mul_size(n_frames, qcfg.codebook_dim, gath_elems)) {
            return set_err(err, "quantizer embedding buffer overflow");
        }
        std::vector<float> emb(emb_elems, 0.0f);
        std::vector<float> gathered(gath_elems);

        for (size_t q = 0; q < nq; ++q) {
            const auto & vq = quantizer.vqs[q];
            for (size_t t = 0; t < n_frames; ++t) {
                const uint32_t code = static_cast<uint32_t>(codes_fm[t * nq + q]);
                const float *  src  = vq.codebook.data() + static_cast<size_t>(code) * qcfg.codebook_dim;
                std::memcpy(gathered.data() + t * qcfg.codebook_dim, src, qcfg.codebook_dim * sizeof(float));
            }
            if (!vq.out_proj_w.empty()) {
                const float * bias = vq.out_proj_b.empty() ? nullptr : vq.out_proj_b.data();
                linear_f32_cpu(gathered.data(), n_frames, qcfg.codebook_dim, vq.out_proj_w.data(), bias, qcfg.rvq_dim,
                               emb.data(), /*accumulate=*/true);
            } else {
                for (size_t i = 0; i < emb.size(); ++i) {
                    emb[i] += gathered[i];
                }
            }
        }

        if (!quantizer.out_proj_w.empty()) {
            size_t out_elems = 0;
            if (!checked_mul_size(n_frames, qcfg.output_dim, out_elems)) {
                return set_err(err, "quantizer output latent buffer overflow");
            }
            out_latents.resize(out_elems);
            const float * bias = quantizer.out_proj_b.empty() ? nullptr : quantizer.out_proj_b.data();
            linear_f32_cpu(emb.data(), n_frames, qcfg.rvq_dim, quantizer.out_proj_w.data(), bias, qcfg.output_dim,
                           out_latents.data(), /*accumulate=*/false);
        } else {
            if (qcfg.rvq_dim != qcfg.output_dim) {
                return set_err(err, "missing quantizer.out_proj.weight for rvq_dim != output_dim");
            }
            out_latents.swap(emb);
        }
        if (!all_finite_f32(out_latents.data(), out_latents.size())) {
            out_latents.clear();
            return set_err(err, "non-finite latents produced by quantizer decode");
        }
        return true;
    }

    bool encode_latents_to_codes(const float *          latents,
                                 size_t                 n_frames,
                                 size_t                 n_quantizers,
                                 std::vector<int32_t> & out_codes_fm,
                                 std::string *          err) const {
        if (!loaded) {
            return set_err(err, "codec is not loaded");
        }
        if (cfg.role != MossAudioCodecRole::ENCODER && cfg.role != MossAudioCodecRole::UNIFIED) {
            return set_err(err, "loaded GGUF does not contain encoder quantizer projections");
        }
        size_t nq = 0;
        if (!resolve_n_quantizers(n_quantizers, nq, err)) {
            return false;
        }
        const auto & qcfg = quantizer.cfg;
        if (quantizer.in_proj_w.empty() && qcfg.input_dim != qcfg.rvq_dim) {
            return set_err(err, "missing quantizer.in_proj.weight for input_dim != rvq_dim");
        }
        if (qcfg.rvq_dim != qcfg.codebook_dim && quantizer.vqs[0].in_proj_w.empty()) {
            return set_err(err, "encoder quantizer projections are not present in this GGUF");
        }
        if (n_frames == 0) {
            out_codes_fm.clear();
            return true;
        }
        if (latents == nullptr) {
            return set_err(err, "null latents pointer");
        }

        size_t in_elems   = 0;
        size_t res_elems  = 0;
        size_t code_elems = 0;
        size_t cb_elems   = 0;
        if (!checked_mul_size(n_frames, qcfg.input_dim, in_elems) ||
            !checked_mul_size(n_frames, qcfg.rvq_dim, res_elems) ||
            !checked_mul_size(n_frames, nq, code_elems) ||
            !checked_mul_size(n_frames, qcfg.codebook_dim, cb_elems)) {
            return set_err(err, "quantizer buffer size overflow");
        }
        if (!all_finite_f32(latents, in_elems)) {
            return set_err(err, "non-finite value in quantizer input latents");
        }

        std::vector<float> residual(res_elems);
        if (!quantizer.in_proj_w.empty()) {
            const float * bias = quantizer.in_proj_b.empty() ? nullptr : quantizer.in_proj_b.data();
            linear_f32_cpu(latents, n_frames, qcfg.input_dim, quantizer.in_proj_w.data(), bias, qcfg.rvq_dim,
                           residual.data(), /*accumulate=*/false);
        } else {
            if (qcfg.input_dim != qcfg.rvq_dim) {
                return set_err(err, "missing quantizer.in_proj.weight for input_dim != rvq_dim");
            }
            std::memcpy(residual.data(), latents, res_elems * sizeof(float));
        }

        std::vector<int32_t> codes_tmp(code_elems, 0);
        std::vector<float>   z_e(cb_elems);
        std::vector<float>   e_norm(qcfg.codebook_dim);
        std::vector<float>   z_q_raw(cb_elems);
        std::vector<float>   z_q_proj(res_elems);

        for (size_t q = 0; q < nq; ++q) {
            const auto & vq = quantizer.vqs[q];
            if (!vq.in_proj_w.empty()) {
                const float * bias = vq.in_proj_b.empty() ? nullptr : vq.in_proj_b.data();
                linear_f32_cpu(residual.data(), n_frames, qcfg.rvq_dim, vq.in_proj_w.data(), bias, qcfg.codebook_dim,
                               z_e.data(), /*accumulate=*/false);
            } else {
                std::memcpy(z_e.data(), residual.data(), z_e.size() * sizeof(float));
            }
            if (!all_finite_f32(z_e.data(), z_e.size())) {
                return set_err(err, "non-finite value produced during quantizer projection");
            }

            for (size_t t = 0; t < n_frames; ++t) {
                const float * enc_vec = z_e.data() + t * qcfg.codebook_dim;
                float         enc_sq  = 0.0f;
                const float * query   = enc_vec;
                if (quantizer.is_rlfq) {
                    if (!l2_normalize_f32(enc_vec, e_norm.data(), qcfg.codebook_dim, qcfg.l2_norm_eps, enc_sq)) {
                        return set_err(err, "non-finite value during RLFQ L2 normalization");
                    }
                    query = e_norm.data();
                } else {
                    for (uint32_t d = 0; d < qcfg.codebook_dim; ++d) {
                        enc_sq += enc_vec[d] * enc_vec[d];
                    }
                    if (!std::isfinite(enc_sq)) {
                        return set_err(err, "non-finite norm during RVQ distance computation");
                    }
                }

                // Match PyTorch: dist = ||e||^2 - 2 e.c + ||c||^2; indices = (-dist).max(1)[1].
                uint32_t best_k     = 0;
                float    best_negd  = -std::numeric_limits<float>::infinity();
                bool     found_best = false;
                for (uint32_t k = 0; k < qcfg.codebook_size; ++k) {
                    const float * cb_row = vq.codebook_norm.data() + static_cast<size_t>(k) * qcfg.codebook_dim;
                    float         dot    = 0.0f;
                    for (uint32_t d = 0; d < qcfg.codebook_dim; ++d) {
                        dot += query[d] * cb_row[d];
                    }
                    const float neg_dist = -(enc_sq - 2.0f * dot + vq.codebook_sq[k]);
                    if (!std::isfinite(neg_dist)) {
                        return set_err(err, "non-finite distance during quantizer codebook search");
                    }
                    if (!found_best || neg_dist > best_negd) {
                        best_negd  = neg_dist;
                        best_k     = k;
                        found_best = true;
                    }
                }
                if (!found_best) {
                    return set_err(err, "failed to select valid codebook entry");
                }

                codes_tmp[t * nq + q] = static_cast<int32_t>(best_k);
                const float * raw_cb_row = vq.codebook.data() + static_cast<size_t>(best_k) * qcfg.codebook_dim;
                std::memcpy(z_q_raw.data() + t * qcfg.codebook_dim, raw_cb_row, qcfg.codebook_dim * sizeof(float));
            }

            if (q + 1 < nq) {
                if (!vq.out_proj_w.empty()) {
                    const float * bias = vq.out_proj_b.empty() ? nullptr : vq.out_proj_b.data();
                    linear_f32_cpu(z_q_raw.data(), n_frames, qcfg.codebook_dim, vq.out_proj_w.data(), bias,
                                   qcfg.rvq_dim, z_q_proj.data(), /*accumulate=*/false);
                    for (size_t i = 0; i < res_elems; ++i) {
                        residual[i] -= z_q_proj[i];
                    }
                } else {
                    for (size_t i = 0; i < res_elems; ++i) {
                        residual[i] -= z_q_raw[i];
                    }
                }
            }
        }
        out_codes_fm.swap(codes_tmp);
        return true;
    }

    bool plan_side_tensors(const gguf_context *          gctx,
                           ggml_context *                meta_ctx,
                           uint64_t                      data_offset,
                           uint64_t                      file_size,
                           const char *                  short_side,
                           SideRuntime &                 side,
                           std::vector<TensorPlanItem> & plan,
                           std::string *                 err) {
        side.blocks.clear();
        side.stage_to_block.assign(side.stages.size(), -1);
        for (size_t s = 0; s < side.stages.size(); ++s) {
            if (!side.stages[s].is_patch) {
                side.stage_to_block[s] = static_cast<int>(side.blocks.size());
                BlockWeights bw;
                bw.cfg = side.stages[s];
                bw.layers.resize(bw.cfg.num_layers);
                side.blocks.push_back(std::move(bw));
            }
        }

        auto add_tensor = [&](const std::string & name, int dims, int64_t ne0, int64_t ne1, bool require_f32,
                              bool required, ggml_tensor ** dst_slot) -> bool {
            TensorPlanItem item;
            bool           found = false;
            if (!validate_meta_tensor(gctx, meta_ctx, data_offset, file_size, name, dims, ne0, ne1, require_f32,
                                      required, &item, &found, err)) {
                return false;
            }
            if (found) {
                item.dst_slot = dst_slot;
                plan.push_back(std::move(item));
            }
            return true;
        };

        for (auto & bw : side.blocks) {
            const auto &        sc  = bw.cfg;
            const std::string   pfx = std::string(short_side) + "." + std::to_string(sc.module_index);
            const bool          is_rms = (sc.norm == "rms_norm" || sc.norm == "rms_norm_f32");

            if (!add_tensor(pfx + ".in_proj.weight", 2, sc.input_dim, sc.d_model, false, true, &bw.in_proj_w) ||
                !add_tensor(pfx + ".in_proj.bias", 1, sc.d_model, 1, true, false, &bw.in_proj_b) ||
                !add_tensor(pfx + ".out_proj.weight", 2, sc.d_model, sc.output_dim, false, true, &bw.out_proj_w) ||
                !add_tensor(pfx + ".out_proj.bias", 1, sc.output_dim, 1, true, false, &bw.out_proj_b)) {
                return false;
            }

            for (uint32_t l = 0; l < sc.num_layers; ++l) {
                auto &            lw   = bw.layers[l];
                const std::string lpfx = pfx + ".blk." + std::to_string(l);

                if (!add_tensor(lpfx + ".attn_norm.weight", 1, sc.d_model, 1, true, true, &lw.attn_norm_w) ||
                    !add_tensor(lpfx + ".attn_norm.bias", 1, sc.d_model, 1, true, !is_rms, &lw.attn_norm_b) ||
                    !add_tensor(lpfx + ".attn_qkv.weight", 2, sc.d_model, static_cast<int64_t>(sc.d_model) * 3, false,
                                true, &lw.attn_qkv_w) ||
                    !add_tensor(lpfx + ".attn_qkv.bias", 1, static_cast<int64_t>(sc.d_model) * 3, 1, true, false,
                                &lw.attn_qkv_b) ||
                    !add_tensor(lpfx + ".attn_output.weight", 2, sc.d_model, sc.d_model, false, true,
                                &lw.attn_output_w) ||
                    !add_tensor(lpfx + ".attn_output.bias", 1, sc.d_model, 1, true, false, &lw.attn_output_b) ||
                    !add_tensor(lpfx + ".attn_scale", 1, sc.d_model, 1, true, false, &lw.attn_scale) ||
                    !add_tensor(lpfx + ".ffn_norm.weight", 1, sc.d_model, 1, true, true, &lw.ffn_norm_w) ||
                    !add_tensor(lpfx + ".ffn_norm.bias", 1, sc.d_model, 1, true, !is_rms, &lw.ffn_norm_b) ||
                    !add_tensor(lpfx + ".ffn_scale", 1, sc.d_model, 1, true, false, &lw.ffn_scale)) {
                    return false;
                }

                if (sc.gating == "none") {
                    if (!add_tensor(lpfx + ".ffn_up.weight", 2, sc.d_model, sc.dim_feedforward, false, true,
                                    &lw.ffn_up_w) ||
                        !add_tensor(lpfx + ".ffn_up.bias", 1, sc.dim_feedforward, 1, true, false, &lw.ffn_up_b) ||
                        !add_tensor(lpfx + ".ffn_down.weight", 2, sc.dim_feedforward, sc.d_model, false, true,
                                    &lw.ffn_down_w) ||
                        !add_tensor(lpfx + ".ffn_down.bias", 1, sc.d_model, 1, true, false, &lw.ffn_down_b)) {
                        return false;
                    }
                } else {
                    const uint64_t hidden_u64 =
                        (static_cast<uint64_t>(sc.dim_feedforward) == 4ull * static_cast<uint64_t>(sc.d_model))
                            ? ((21ull * static_cast<uint64_t>(sc.d_model)) / 8ull)
                            : ((2ull * static_cast<uint64_t>(sc.dim_feedforward)) / 3ull);
                    if (hidden_u64 == 0 ||
                        hidden_u64 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / 2ull) {
                        return set_err(err, "computed invalid hidden dimension for gated FFN");
                    }
                    const int64_t hidden = static_cast<int64_t>(hidden_u64);
                    if (!add_tensor(lpfx + ".ffn_gate_up.weight", 2, sc.d_model, hidden * 2,
                                    false, true, &lw.ffn_gate_up_w) ||
                        !add_tensor(lpfx + ".ffn_down.weight", 2, hidden, sc.d_model, false, true, &lw.ffn_down_w)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool load(const std::string & gguf_path, const MossAudioCodecParams & in_params, std::string * err) {
        clear();
        params = in_params;

        if (gguf_path.empty()) {
            return set_err(err, "empty GGUF path");
        }

        UniqueFile fp(std::fopen(gguf_path.c_str(), "rb"));
        if (!fp) {
            return set_err(err, "failed to open GGUF file: " + gguf_path);
        }

        uint64_t file_size = 0;
        if (!file_size_u64(fp.get(), file_size) || file_size < 16) {
            return set_err(err, "GGUF file is empty or unreadable");
        }

        ggml_context *   raw_meta = nullptr;
        gguf_init_params gup{ /*no_alloc=*/true, &raw_meta };
        UniqueGguf       gctx(gguf_init_from_file(gguf_path.c_str(), gup));
        UniqueGgmlCtx    meta_ctx(raw_meta);
        if (!gctx || !meta_ctx) {
            return set_err(err, "failed to parse GGUF header/metadata");
        }

        const uint64_t data_offset = static_cast<uint64_t>(gguf_get_data_offset(gctx.get()));
        if (data_offset > file_size) {
            return set_err(err, "GGUF data offset exceeds file size");
        }

        // 1. Parse and validate core metadata
        MossAudioCodecConfig parsed;
        if (!read_kv_str(gctx.get(), "general.architecture", parsed.architecture, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.schema_version", parsed.schema_version, err) ||
            !read_kv_str(gctx.get(), "moss_audio.variant", parsed.variant, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.sample_rate", parsed.sample_rate, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.downsample_rate", parsed.downsample_rate, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.num_channels", parsed.num_channels, err) ||
            !read_kv_bool(gctx.get(), "moss_audio.enable_channel_interleave", parsed.enable_channel_interleave, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.code_dim", parsed.code_dim, err) ||
            !read_kv_str_opt(gctx.get(), "moss_audio.channel_layout", "interleaved_stereo", parsed.channel_layout,
                             err) ||
            !read_kv_str_opt(gctx.get(), "moss_audio.activation", "gelu_erf", parsed.activation, err) ||
            !read_kv_f32_opt(gctx.get(), "moss_audio.norm_eps", 1e-5f, parsed.norm_eps, err) ||
            !read_kv_str_opt(gctx.get(), "moss_audio.rope_type", "normal", parsed.rope_type, err)) {
            return false;
        }

        std::string split_role_str;
        if (!read_kv_str(gctx.get(), "moss_audio.split_role", split_role_str, err)) {
            return false;
        }
        if (split_role_str == "encoder") {
            parsed.role = MossAudioCodecRole::ENCODER;
        } else if (split_role_str == "decoder") {
            parsed.role = MossAudioCodecRole::DECODER;
        } else if (split_role_str == "unified") {
            parsed.role = MossAudioCodecRole::UNIFIED;
        } else {
            return set_err(err, "unsupported moss_audio.split_role: " + split_role_str);
        }

        const char * expected_arch =
            (parsed.role == MossAudioCodecRole::ENCODER) ? "moss_audio_encoder"
            : (parsed.role == MossAudioCodecRole::DECODER) ? "moss_audio_decoder"
                                                           : "moss_audio_codec";
        if (parsed.architecture != expected_arch) {
            return set_err(err, "general.architecture (" + parsed.architecture +
                                    ") does not match moss_audio.split_role (" + split_role_str + ")");
        }
        if (parsed.schema_version != kExpectedSchemaVersion) {
            return set_err(err, "unsupported moss_audio.schema_version");
        }
        if (parsed.sample_rate == 0 || parsed.downsample_rate == 0 || parsed.num_channels == 0 ||
            parsed.num_channels > kMaxChannels || parsed.code_dim == 0) {
            return set_err(err, "invalid audio sample_rate / downsample_rate / num_channels / code_dim");
        }
        if (parsed.num_channels > 1 && !parsed.enable_channel_interleave) {
            return set_err(err, "multi-channel audio requires enable_channel_interleave=true");
        }
        if (!(parsed.norm_eps > 0.0f) || !std::isfinite(parsed.norm_eps)) {
            return set_err(err, "invalid moss_audio.norm_eps");
        }
        if (parsed.rope_type != "normal") {
            return set_err(err, "unsupported moss_audio.rope_type: " + parsed.rope_type);
        }
        if (parsed.activation != "gelu_erf" && parsed.activation != "gelu" && parsed.activation != "gelu_tanh") {
            return set_err(err, "unsupported moss_audio.activation: " + parsed.activation);
        }

        parsed.channel_interleave_factor =
            (parsed.enable_channel_interleave && parsed.num_channels > 1) ? parsed.num_channels : 1u;
        parsed.internal_sample_rate = parsed.sample_rate * parsed.channel_interleave_factor;
        parsed.frame_rate_hz =
            static_cast<float>(parsed.sample_rate) / static_cast<float>(parsed.downsample_rate);

        // 2. Parse quantizer metadata
        auto & qcfg = parsed.quantizer;
        if (!read_kv_str(gctx.get(), "moss_audio.quantizer.type", qcfg.type, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.quantizer.input_dim", qcfg.input_dim, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.quantizer.rvq_dim", qcfg.rvq_dim, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.quantizer.output_dim", qcfg.output_dim, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.quantizer.num_quantizers", qcfg.num_quantizers, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.quantizer.codebook_size", qcfg.codebook_size, err) ||
            !read_kv_u32(gctx.get(), "moss_audio.quantizer.codebook_dim", qcfg.codebook_dim, err) ||
            !read_kv_f32_opt(gctx.get(), "moss_audio.quantizer.l2_norm_eps", 1e-12f, qcfg.l2_norm_eps, err)) {
            return false;
        }
        if (qcfg.type != "rlfq" && qcfg.type != "random_prefix_rlfq" && qcfg.type != "rvq" && qcfg.type != "spec_rvq") {
            return set_err(err, "unsupported quantizer type: " + qcfg.type);
        }
        if (qcfg.input_dim == 0 || qcfg.rvq_dim == 0 || qcfg.output_dim == 0 || qcfg.num_quantizers == 0 ||
            qcfg.num_quantizers > kMaxQuantizers || qcfg.codebook_size == 0 || qcfg.codebook_size > kMaxCodebookSize ||
            qcfg.codebook_dim == 0) {
            return set_err(err, "out-of-range quantizer metadata dimensions");
        }
        if (!(qcfg.l2_norm_eps > 0.0f) || !std::isfinite(qcfg.l2_norm_eps)) {
            return set_err(err, "invalid moss_audio.quantizer.l2_norm_eps");
        }

        // 3. Parse encoder / decoder stage specs
        const bool need_enc = (parsed.role == MossAudioCodecRole::ENCODER || parsed.role == MossAudioCodecRole::UNIFIED);
        const bool need_dec = (parsed.role == MossAudioCodecRole::DECODER || parsed.role == MossAudioCodecRole::UNIFIED);

        if (gguf_find_key(gctx.get(), "moss_audio.encoder.stage_count") >= 0) {
            if (!parse_side_stages(gctx.get(), "moss_audio.encoder", parsed.encoder_stages, err)) {
                return false;
            }
        } else if (need_enc) {
            return set_err(err, "missing moss_audio.encoder stage metadata");
        }

        if (gguf_find_key(gctx.get(), "moss_audio.decoder.stage_count") >= 0) {
            if (!parse_side_stages(gctx.get(), "moss_audio.decoder", parsed.decoder_stages, err)) {
                return false;
            }
        } else if (need_dec) {
            return set_err(err, "missing moss_audio.decoder stage metadata");
        }

        int64_t expected_patch_i64 = 0;
        if (!checked_mul_i64(static_cast<int64_t>(parsed.downsample_rate),
                             static_cast<int64_t>(parsed.channel_interleave_factor), expected_patch_i64) ||
            expected_patch_i64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            return set_err(err, "downsample_rate * channel_interleave_factor overflow");
        }
        const uint32_t expected_patch = static_cast<uint32_t>(expected_patch_i64);

        if (need_enc && !validate_stage_chain(parsed.encoder_stages, true, expected_patch, qcfg.input_dim, err)) {
            return false;
        }
        if (need_dec && !validate_stage_chain(parsed.decoder_stages, false, expected_patch, qcfg.output_dim, err)) {
            return false;
        }

        // 4. Plan and validate all Transformer tensors before allocating memory
        cfg = std::move(parsed);
        std::vector<TensorPlanItem> plan;
        if (need_enc) {
            encoder.stages = cfg.encoder_stages;
            if (!plan_side_tensors(gctx.get(), meta_ctx.get(), data_offset, file_size, "enc", encoder, plan, err)) {
                clear();
                return false;
            }
        }
        if (need_dec) {
            decoder.stages = cfg.decoder_stages;
            if (!plan_side_tensors(gctx.get(), meta_ctx.get(), data_offset, file_size, "dec", decoder, plan, err)) {
                clear();
                return false;
            }
        }

        // 5. Load Quantizer directly into CPU F32 host vectors (strictly CPU F32 path).
        // Always attempt optional projection reads even when dimensions match so
        // checkpoints with learned square projections are loaded rather than skipped;
        // mismatched dimensions remain strictly required.
        quantizer         = {};
        quantizer.cfg     = cfg.quantizer;
        quantizer.is_rlfq = (cfg.quantizer.type == "rlfq" || cfg.quantizer.type == "random_prefix_rlfq");
        quantizer.vqs.resize(cfg.quantizer.num_quantizers);

        if (need_enc) {
            const bool req_in = (cfg.quantizer.input_dim != cfg.quantizer.rvq_dim);
            if (!read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      "quantizer.in_proj.weight", 2, cfg.quantizer.input_dim, cfg.quantizer.rvq_dim,
                                      req_in, quantizer.in_proj_w, err)) {
                clear();
                return false;
            }
            if (!quantizer.in_proj_w.empty() &&
                !read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      "quantizer.in_proj.bias", 1, cfg.quantizer.rvq_dim, 1, false,
                                      quantizer.in_proj_b, err)) {
                clear();
                return false;
            }
        }
        if (need_dec) {
            const bool req_out = (cfg.quantizer.rvq_dim != cfg.quantizer.output_dim);
            if (!read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      "quantizer.out_proj.weight", 2, cfg.quantizer.rvq_dim, cfg.quantizer.output_dim,
                                      req_out, quantizer.out_proj_w, err)) {
                clear();
                return false;
            }
            if (!quantizer.out_proj_w.empty() &&
                !read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      "quantizer.out_proj.bias", 1, cfg.quantizer.output_dim, 1, false,
                                      quantizer.out_proj_b, err)) {
                clear();
                return false;
            }
        }

        const bool req_vq_proj = (cfg.quantizer.rvq_dim != cfg.quantizer.codebook_dim);
        for (uint32_t q = 0; q < cfg.quantizer.num_quantizers; ++q) {
            auto &            vq  = quantizer.vqs[q];
            const std::string qpx = "quantizer.vq." + std::to_string(q);

            if (!read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      qpx + ".codebook.weight", 2, cfg.quantizer.codebook_dim,
                                      cfg.quantizer.codebook_size, true, vq.codebook, err)) {
                clear();
                return false;
            }
            if (need_enc) {
                if (!read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                          qpx + ".in_proj.weight", 2, cfg.quantizer.rvq_dim, cfg.quantizer.codebook_dim,
                                          req_vq_proj, vq.in_proj_w, err)) {
                    clear();
                    return false;
                }
                if (!vq.in_proj_w.empty() &&
                    !read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                          qpx + ".in_proj.bias", 1, cfg.quantizer.codebook_dim, 1, false, vq.in_proj_b,
                                          err)) {
                    clear();
                    return false;
                }
            }
            if (!read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      qpx + ".out_proj.weight", 2, cfg.quantizer.codebook_dim,
                                      cfg.quantizer.rvq_dim, req_vq_proj, vq.out_proj_w, err)) {
                clear();
                return false;
            }
            if (!vq.out_proj_w.empty() &&
                !read_host_f32_tensor(gctx.get(), meta_ctx.get(), fp.get(), data_offset, file_size,
                                      qpx + ".out_proj.bias", 1, cfg.quantizer.rvq_dim, 1, false, vq.out_proj_b,
                                      err)) {
                clear();
                return false;
            }

            // Precompute normalized codebook rows and squared norms once at load time.
            vq.codebook_norm.resize(vq.codebook.size());
            vq.codebook_sq.resize(cfg.quantizer.codebook_size);
            for (uint32_t k = 0; k < cfg.quantizer.codebook_size; ++k) {
                const float * src = vq.codebook.data() + static_cast<size_t>(k) * cfg.quantizer.codebook_dim;
                float *       dst = vq.codebook_norm.data() + static_cast<size_t>(k) * cfg.quantizer.codebook_dim;
                if (quantizer.is_rlfq) {
                    if (!l2_normalize_f32(src, dst, cfg.quantizer.codebook_dim, cfg.quantizer.l2_norm_eps,
                                          vq.codebook_sq[k])) {
                        clear();
                        return set_err(err, "non-finite value while normalizing codebook: " + qpx);
                    }
                } else {
                    float sq = 0.0f;
                    for (uint32_t d = 0; d < cfg.quantizer.codebook_dim; ++d) {
                        dst[d] = src[d];
                        sq += src[d] * src[d];
                    }
                    if (!std::isfinite(sq)) {
                        clear();
                        return set_err(err, "non-finite squared norm in codebook: " + qpx);
                    }
                    vq.codebook_sq[k] = sq;
                }
            }
        }

        // 6. Initialize backend(s) and allocator
        owned_cpu_backend.reset(ggml_backend_cpu_init());
        if (!owned_cpu_backend) {
            clear();
            return set_err(err, "failed to initialize ggml CPU backend");
        }
        const int n_threads = params.n_threads > 0 ? params.n_threads : 1;
        ggml_backend_cpu_set_n_threads(owned_cpu_backend.get(), n_threads);
        cpu_backend = owned_cpu_backend.get();

        uint32_t max_block_layers = 0;
        for (const auto & bw : encoder.blocks) {
            max_block_layers = std::max(max_block_layers, bw.cfg.num_layers);
        }
        for (const auto & bw : decoder.blocks) {
            max_block_layers = std::max(max_block_layers, bw.cfg.num_layers);
        }

        if (params.backend != nullptr && !ggml_backend_is_cpu(params.backend)) {
            primary_backend  = params.backend;
            use_sched        = true;
            sched_graph_size = compute_block_graph_capacity(max_block_layers);
            ggml_backend_t             backends[2] = { primary_backend, cpu_backend };
            ggml_backend_buffer_type_t bufts[2]    = { ggml_backend_get_default_buffer_type(primary_backend),
                                                       ggml_backend_get_default_buffer_type(cpu_backend) };
            sched.reset(ggml_backend_sched_new(backends, bufts, 2, sched_graph_size, false, true));
            if (!sched) {
                clear();
                return set_err(err, "failed to create ggml_backend_sched");
            }
        } else {
            primary_backend  = (params.backend != nullptr) ? params.backend : cpu_backend;
            use_sched        = false;
            sched_graph_size = 0;
            galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(primary_backend)));
            if (!galloc) {
                clear();
                return set_err(err, "failed to create ggml_gallocr");
            }
        }

        if (params.kv_type == MossAudioKvType::F16) {
            kv_type = GGML_TYPE_F16;
        } else if (params.kv_type == MossAudioKvType::F32) {
            kv_type = GGML_TYPE_F32;
        } else {
            kv_type = ggml_backend_is_cpu(primary_backend) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        }

        // 7. Create Transformer weight tensors and stream from file into backend buffer
        const size_t wctx_bytes = ggml_tensor_overhead() * (plan.size() + 8u);
        weights_ctx.reset(ggml_init(ggml_init_params{ wctx_bytes, nullptr, true }));
        if (!weights_ctx) {
            clear();
            return set_err(err, "failed to allocate ggml_context for Transformer weights");
        }

        std::vector<std::pair<uint64_t, ggml_tensor *>> load_list;
        load_list.reserve(plan.size());
        for (const auto & item : plan) {
            ggml_tensor * t = ggml_new_tensor(weights_ctx.get(), item.type, item.n_dims, item.ne);
            if (t == nullptr) {
                clear();
                return set_err(err, "failed to allocate ggml_tensor descriptor: " + item.name);
            }
            ggml_set_name(t, item.name.c_str());
            *item.dst_slot = t;
            load_list.emplace_back(item.file_offset, t);
        }

        if (!plan.empty()) {
            weights_buf.reset(ggml_backend_alloc_ctx_tensors(weights_ctx.get(), primary_backend));
            if (!weights_buf) {
                clear();
                return set_err(err, "failed to allocate backend buffer for Transformer weights");
            }
            std::vector<uint8_t> read_scratch;
            for (const auto & kv : load_list) {
                if (!stream_tensor_to_backend(fp.get(), kv.first, kv.second, read_scratch, err)) {
                    clear();
                    return false;
                }
            }
        }

        // 8. Allocate persistent streaming Ring KV caches
        if (need_enc && !init_side_kv(encoder, err)) {
            clear();
            return false;
        }
        if (need_dec && !init_side_kv(decoder, err)) {
            clear();
            return false;
        }
        encode_staged_planar.assign(cfg.num_channels, {});

        loaded = true;
        return true;
    }

    bool decode_impl(const int32_t *      codes_fm,
                     size_t               n_frames,
                     size_t               n_quantizers,
                     bool                 streaming,
                     std::vector<float> & out_pcm_planar,
                     std::string *        err) {
        if (!loaded) {
            return set_err(err, "codec is not loaded");
        }
        if (cfg.role != MossAudioCodecRole::DECODER && cfg.role != MossAudioCodecRole::UNIFIED) {
            return set_err(err, "loaded GGUF does not contain a decoder");
        }
        if (streaming && decoder.stream_poisoned) {
            return set_err(err, "decoder streaming state was poisoned by a prior error; call reset_decoder() or reset()");
        }
        size_t resolved_nq = 0;
        if (!resolve_n_quantizers(n_quantizers, resolved_nq, err)) {
            return false;
        }
        if (n_frames == 0) {
            out_pcm_planar.clear();
            return true;
        }

        std::vector<float> latents;
        if (!decode_codes_to_latents(codes_fm, n_frames, n_quantizers, latents, err)) {
            return false;
        }

        std::vector<float> interleaved;
        if (!run_side_pipeline(decoder, /*is_encoder=*/false, latents, static_cast<int64_t>(n_frames),
                               cfg.quantizer.output_dim, streaming, interleaved, err)) {
            return false;
        }

        std::vector<float> planar_tmp;
        if (!deinterleave_pcm(interleaved.data(), interleaved.size(), cfg.num_channels, cfg.enable_channel_interleave,
                              planar_tmp, err)) {
            if (streaming) {
                decoder.stream_poisoned = true;
            }
            return false;
        }
        if (!all_finite_f32(planar_tmp.data(), planar_tmp.size())) {
            if (streaming) {
                decoder.stream_poisoned = true;
            }
            return set_err(err, "non-finite waveform produced by decoder");
        }

        out_pcm_planar.swap(planar_tmp);
        if (streaming) {
            decoder.stream_frames += static_cast<int64_t>(n_frames);
        }
        return true;
    }

    bool encode_aligned_impl(const float *          pcm_planar,
                             size_t                 n_samples,
                             size_t                 n_quantizers,
                             bool                   streaming,
                             std::vector<int32_t> & out_codes_fm,
                             std::vector<float> *   out_latents,
                             std::string *          err) {
        if (!loaded) {
            return set_err(err, "codec is not loaded");
        }
        if (cfg.role != MossAudioCodecRole::ENCODER && cfg.role != MossAudioCodecRole::UNIFIED) {
            return set_err(err, "loaded GGUF does not contain an encoder");
        }
        if (streaming && encoder.stream_poisoned) {
            return set_err(err, "encoder streaming state was poisoned by a prior error; call reset_encoder() or reset()");
        }
        size_t resolved_nq = 0;
        if (!resolve_n_quantizers(n_quantizers, resolved_nq, err)) {
            return false;
        }
        if (n_samples == 0) {
            out_codes_fm.clear();
            if (out_latents != nullptr) {
                out_latents->clear();
            }
            return true;
        }
        if (pcm_planar == nullptr) {
            return set_err(err, "null pcm_planar pointer");
        }
        size_t total_in = 0;
        if (!checked_mul_size(static_cast<size_t>(cfg.num_channels), n_samples, total_in)) {
            return set_err(err, "encoder input PCM size overflow");
        }
        if (!all_finite_f32(pcm_planar, total_in)) {
            return set_err(err, "non-finite value in encoder input PCM");
        }

        std::vector<float> interleaved;
        size_t             padded_samples = 0;
        if (!interleave_pcm_and_pad(pcm_planar, cfg.num_channels, n_samples, cfg.downsample_rate,
                                    cfg.enable_channel_interleave, interleaved, &padded_samples, err)) {
            return false;
        }

        std::vector<float> latents;
        if (!run_side_pipeline(encoder, /*is_encoder=*/true, interleaved, static_cast<int64_t>(interleaved.size()),
                               /*in_dim=*/1u, streaming, latents, err)) {
            return false;
        }

        const size_t n_frames = padded_samples / cfg.downsample_rate;
        if (!encode_latents_to_codes(latents.data(), n_frames, n_quantizers, out_codes_fm, err)) {
            if (streaming) {
                encoder.stream_poisoned = true;
            }
            return false;
        }
        if (out_latents != nullptr) {
            *out_latents = std::move(latents);
        }
        if (streaming) {
            encoder.stream_frames += static_cast<int64_t>(n_frames);
        }
        return true;
    }
};

MossAudioCodec::MossAudioCodec() : impl_(std::make_unique<Impl>()) {}
MossAudioCodec::~MossAudioCodec() = default;
MossAudioCodec::MossAudioCodec(MossAudioCodec &&) noexcept = default;
MossAudioCodec & MossAudioCodec::operator=(MossAudioCodec &&) noexcept = default;

bool MossAudioCodec::load(const std::string & gguf_path, const MossAudioCodecParams & params, std::string * err) {
    auto next = std::make_unique<Impl>();
    if (!next->load(gguf_path, params, err)) {
        return false;
    }
    impl_ = std::move(next);
    return true;
}

void MossAudioCodec::unload() {
    if (impl_ != nullptr) {
        impl_->clear();
    }
}

bool MossAudioCodec::is_loaded() const {
    return impl_ != nullptr && impl_->loaded;
}

bool MossAudioCodec::has_encoder() const {
    return impl_ != nullptr && impl_->loaded &&
           (impl_->cfg.role == MossAudioCodecRole::ENCODER || impl_->cfg.role == MossAudioCodecRole::UNIFIED);
}

bool MossAudioCodec::has_decoder() const {
    return impl_ != nullptr && impl_->loaded &&
           (impl_->cfg.role == MossAudioCodecRole::DECODER || impl_->cfg.role == MossAudioCodecRole::UNIFIED);
}

const MossAudioCodecConfig & MossAudioCodec::config() const {
    static const MossAudioCodecConfig kEmptyConfig{};
    return impl_ != nullptr ? impl_->cfg : kEmptyConfig;
}

ggml_type MossAudioCodec::active_kv_type() const {
    return impl_ != nullptr ? impl_->kv_type : GGML_TYPE_F32;
}

void MossAudioCodec::reset() {
    reset_encoder();
    reset_decoder();
}

void MossAudioCodec::reset_encoder() {
    if (impl_ == nullptr) {
        return;
    }
    impl_->reset_side(impl_->encoder);
    for (auto & ch : impl_->encode_staged_planar) {
        ch.clear();
    }
}

void MossAudioCodec::reset_decoder() {
    if (impl_ == nullptr) {
        return;
    }
    impl_->reset_side(impl_->decoder);
}

int64_t MossAudioCodec::encoder_stream_frames() const {
    return impl_ != nullptr ? impl_->encoder.stream_frames : 0;
}

int64_t MossAudioCodec::decoder_stream_frames() const {
    return impl_ != nullptr ? impl_->decoder.stream_frames : 0;
}

bool MossAudioCodec::decode_codes_to_latents(const int32_t *      codes_fm,
                                             size_t               n_frames,
                                             size_t               n_quantizers,
                                             std::vector<float> & out_latents,
                                             std::string *        err) const {
    if (impl_ == nullptr) {
        return set_err(err, "codec is not loaded");
    }
    return impl_->decode_codes_to_latents(codes_fm, n_frames, n_quantizers, out_latents, err);
}

bool MossAudioCodec::encode_latents_to_codes(const float *          latents,
                                             size_t                 n_frames,
                                             size_t                 n_quantizers,
                                             std::vector<int32_t> & out_codes_fm,
                                             std::string *          err) const {
    if (impl_ == nullptr) {
        return set_err(err, "codec is not loaded");
    }
    return impl_->encode_latents_to_codes(latents, n_frames, n_quantizers, out_codes_fm, err);
}

bool MossAudioCodec::decode(const int32_t *      codes_fm,
                            size_t               n_frames,
                            size_t               n_quantizers,
                            std::vector<float> & out_pcm_planar,
                            std::string *        err) {
    if (impl_ == nullptr) {
        return set_err(err, "codec is not loaded");
    }
    return impl_->decode_impl(codes_fm, n_frames, n_quantizers, /*streaming=*/false, out_pcm_planar, err);
}

bool MossAudioCodec::decode_chunk(const int32_t *      codes_fm,
                                  size_t               n_frames,
                                  size_t               n_quantizers,
                                  std::vector<float> & out_pcm_planar,
                                  std::string *        err) {
    if (impl_ == nullptr) {
        return set_err(err, "codec is not loaded");
    }
    return impl_->decode_impl(codes_fm, n_frames, n_quantizers, /*streaming=*/true, out_pcm_planar, err);
}

bool MossAudioCodec::encode(const float *          pcm_planar,
                            size_t                 n_samples,
                            size_t                 n_quantizers,
                            std::vector<int32_t> & out_codes_fm,
                            std::vector<float> *   out_latents,
                            std::string *          err) {
    if (impl_ == nullptr) {
        return set_err(err, "codec is not loaded");
    }
    return impl_->encode_aligned_impl(pcm_planar, n_samples, n_quantizers, /*streaming=*/false, out_codes_fm,
                                      out_latents, err);
}

bool MossAudioCodec::encode_chunk(const float *          pcm_planar,
                                  size_t                 n_samples,
                                  size_t                 n_quantizers,
                                  std::vector<int32_t> & out_codes_fm,
                                  std::vector<float> *   out_latents,
                                  std::string *          err) {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "codec is not loaded");
    }
    if (!has_encoder()) {
        return set_err(err, "loaded GGUF does not contain an encoder");
    }
    if (impl_->encoder.stream_poisoned) {
        return set_err(err, "encoder streaming state was poisoned by a prior error; call reset_encoder() or reset()");
    }
    size_t resolved_nq = 0;
    if (!impl_->resolve_n_quantizers(n_quantizers, resolved_nq, err)) {
        return false;
    }
    if (n_samples == 0) {
        out_codes_fm.clear();
        if (out_latents != nullptr) {
            out_latents->clear();
        }
        return true;
    }
    if (pcm_planar == nullptr) {
        return set_err(err, "null pcm_planar pointer");
    }

    const size_t n_ch = impl_->cfg.num_channels;
    const size_t ds   = impl_->cfg.downsample_rate;

    size_t total_in = 0;
    if (!checked_mul_size(n_ch, n_samples, total_in)) {
        return set_err(err, "encode_chunk input PCM size overflow");
    }
    if (!all_finite_f32(pcm_planar, total_in)) {
        return set_err(err, "non-finite value in encode_chunk input PCM");
    }

    // Fast path: no buffered remainder and input is frame-aligned.
    const size_t prev_staged = impl_->encode_staged_planar.empty() ? 0 : impl_->encode_staged_planar[0].size();
    if (prev_staged == 0 && (n_samples % ds == 0)) {
        return impl_->encode_aligned_impl(pcm_planar, n_samples, n_quantizers, /*streaming=*/true, out_codes_fm,
                                          out_latents, err);
    }

    if (n_samples > std::numeric_limits<size_t>::max() - prev_staged) {
        return set_err(err, "encode_chunk staged sample count overflow");
    }
    const size_t total_avail = prev_staged + n_samples;
    const size_t emit_samps  = (total_avail / ds) * ds;

    if (emit_samps == 0) {
        for (size_t c = 0; c < n_ch; ++c) {
            const float * src = pcm_planar + c * n_samples;
            impl_->encode_staged_planar[c].insert(impl_->encode_staged_planar[c].end(), src, src + n_samples);
        }
        out_codes_fm.clear();
        if (out_latents != nullptr) {
            out_latents->clear();
        }
        return true;
    }

    // Assemble complete frames into a temporary buffer without mutating encode_staged_planar
    // until encode_aligned_impl succeeds.
    size_t batch_elems = 0;
    if (!checked_mul_size(n_ch, emit_samps, batch_elems)) {
        return set_err(err, "encode_chunk batch buffer overflow");
    }
    std::vector<float> batch_planar(batch_elems);
    const size_t       from_staged = std::min(prev_staged, emit_samps);
    const size_t       from_new    = emit_samps - from_staged;
    for (size_t c = 0; c < n_ch; ++c) {
        float * dst = batch_planar.data() + c * emit_samps;
        if (from_staged > 0) {
            std::memcpy(dst, impl_->encode_staged_planar[c].data(), from_staged * sizeof(float));
        }
        if (from_new > 0) {
            std::memcpy(dst + from_staged, pcm_planar + c * n_samples, from_new * sizeof(float));
        }
    }

    if (!impl_->encode_aligned_impl(batch_planar.data(), emit_samps, n_quantizers, /*streaming=*/true, out_codes_fm,
                                    out_latents, err)) {
        return false;
    }

    // Commit updated tail remainder only after encoding succeeds.
    const size_t rem_new = n_samples - from_new;
    for (size_t c = 0; c < n_ch; ++c) {
        auto & staged = impl_->encode_staged_planar[c];
        if (from_staged < prev_staged) {
            staged.erase(staged.begin(), staged.begin() + static_cast<ptrdiff_t>(from_staged));
            if (rem_new > 0) {
                const float * src = pcm_planar + c * n_samples + from_new;
                staged.insert(staged.end(), src, src + rem_new);
            }
        } else {
            staged.assign(pcm_planar + c * n_samples + from_new, pcm_planar + c * n_samples + n_samples);
        }
    }
    return true;
}

bool MossAudioCodec::flush_encode(size_t                 n_quantizers,
                                  std::vector<int32_t> & out_codes_fm,
                                  std::vector<float> *   out_latents,
                                  std::string *          err) {
    if (impl_ == nullptr || !impl_->loaded) {
        return set_err(err, "codec is not loaded");
    }
    if (!has_encoder()) {
        return set_err(err, "loaded GGUF does not contain an encoder");
    }
    if (impl_->encoder.stream_poisoned) {
        return set_err(err, "encoder streaming state was poisoned by a prior error; call reset_encoder() or reset()");
    }
    size_t resolved_nq = 0;
    if (!impl_->resolve_n_quantizers(n_quantizers, resolved_nq, err)) {
        return false;
    }

    const size_t n_ch = impl_->cfg.num_channels;
    if (impl_->encode_staged_planar.empty() || impl_->encode_staged_planar[0].empty()) {
        out_codes_fm.clear();
        if (out_latents != nullptr) {
            out_latents->clear();
        }
        return true;
    }

    const size_t rem = impl_->encode_staged_planar[0].size();
    size_t       batch_elems = 0;
    if (!checked_mul_size(n_ch, rem, batch_elems)) {
        return set_err(err, "flush_encode batch buffer overflow");
    }
    std::vector<float> batch_planar(batch_elems);
    for (size_t c = 0; c < n_ch; ++c) {
        std::memcpy(batch_planar.data() + c * rem, impl_->encode_staged_planar[c].data(), rem * sizeof(float));
    }

    if (!impl_->encode_aligned_impl(batch_planar.data(), rem, n_quantizers, /*streaming=*/true, out_codes_fm,
                                    out_latents, err)) {
        return false;
    }
    for (size_t c = 0; c < n_ch; ++c) {
        impl_->encode_staged_planar[c].clear();
    }
    return true;
}

} // namespace moss_tts
