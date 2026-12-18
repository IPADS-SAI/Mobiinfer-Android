#include "llama-residual-proj.h"

#include "llama-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

enum proj_sublayer_kind {
    PROJ_SUBLAYER_UNKNOWN = 0,
    PROJ_SUBLAYER_ATTN,
    PROJ_SUBLAYER_FFN_MOE,
    PROJ_SUBLAYER_FFN_SHEXP,
};

struct parsed_key {
    int32_t            layer    = -1;
    proj_sublayer_kind sublayer = PROJ_SUBLAYER_UNKNOWN;
    bool               is_B     = false;
    bool               is_s     = false;
};

static bool parse_safetensors_key(const std::string & key, parsed_key & out) {
    out = {};

    std::string base;
    if (key.size() > 2 && key.compare(key.size() - 2, 2, ".B") == 0) {
        out.is_B = true;
        base = key.substr(0, key.size() - 2);
    } else if (key.size() > 2 && key.compare(key.size() - 2, 2, ".s") == 0) {
        out.is_s = true;
        base = key.substr(0, key.size() - 2);
    } else {
        return false;
    }

    // Find "layers.<L>." anywhere in base
    size_t pos = base.find("layers.");
    if (pos == std::string::npos) {
        return false;
    }
    if (pos > 0 && base[pos - 1] != '.') {
        return false;
    }
    const size_t num_start = pos + 7; // strlen("layers.")
    const size_t dot_after = base.find('.', num_start);
    if (dot_after == std::string::npos || dot_after == num_start) {
        return false;
    }
    const std::string num_str = base.substr(num_start, dot_after - num_start);
    if (num_str.size() > 9u) {
        return false;
    }
    int64_t layer_val = 0;
    for (char c : num_str) {
        if (c < '0' || c > '9') {
            return false;
        }
        layer_val = layer_val * 10 + (c - '0');
    }
    out.layer = (int32_t) layer_val;

    std::string rest = base.substr(dot_after + 1);
    if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".weight") == 0) {
        rest.resize(rest.size() - 7);
    }

    if (rest == "self_attn.o_proj" || rest == "linear_attn.out_proj") {
        out.sublayer = PROJ_SUBLAYER_ATTN;
    } else if (rest == "mlp.experts.down_proj" || rest == "mlp.down_proj") {
        out.sublayer = PROJ_SUBLAYER_FFN_MOE;
    } else if (rest == "mlp.shared_expert.down_proj" || rest == "mlp.shared_experts.down_proj") {
        out.sublayer = PROJ_SUBLAYER_FFN_SHEXP;
    } else {
        return false;
    }

    return true;
}

static void decode_to_f32(
        const uint8_t *     raw,
        size_t              raw_bytes,
        const std::string & dtype,
        size_t              n_elems,
        std::vector<float> & dst) {
    dst.resize(n_elems);
    if (dtype == "F32") {
        if (raw_bytes % sizeof(float) != 0 || raw_bytes / sizeof(float) != n_elems) {
            throw std::runtime_error("residual-proj: F32 byte size mismatch");
        }
        if (raw_bytes > 0) {
            std::memcpy(dst.data(), raw, raw_bytes);
        }
    } else if (dtype == "F16") {
        if (raw_bytes % sizeof(ggml_fp16_t) != 0 || raw_bytes / sizeof(ggml_fp16_t) != n_elems) {
            throw std::runtime_error("residual-proj: F16 byte size mismatch");
        }
        for (size_t i = 0; i < n_elems; ++i) {
            ggml_fp16_t h = 0;
            std::memcpy(&h, raw + i * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
            dst[i] = ggml_fp16_to_fp32(h);
        }
    } else if (dtype == "BF16") {
        if (raw_bytes % sizeof(ggml_bf16_t) != 0 || raw_bytes / sizeof(ggml_bf16_t) != n_elems) {
            throw std::runtime_error("residual-proj: BF16 byte size mismatch");
        }
        for (size_t i = 0; i < n_elems; ++i) {
            ggml_bf16_t b = {};
            std::memcpy(&b, raw + i * sizeof(ggml_bf16_t), sizeof(ggml_bf16_t));
            dst[i] = ggml_bf16_to_fp32(b);
        }
    } else {
        throw std::runtime_error("residual-proj: unsupported dtype '" + dtype + "'");
    }
    for (float v : dst) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("residual-proj: non-finite tensor value");
        }
    }
}

struct host_entry {
    bool               has_B    = false;
    bool               has_s    = false;
    int32_t            rank     = 0;
    float              strength = 1.0f;
    std::vector<float> B_pt; // row-major [n_embd, rank]
};

static bool host_entries_identical(const host_entry & a, const host_entry & b) {
    if (!a.has_B || !b.has_B) {
        return false;
    }
    if (a.rank != b.rank || a.strength != b.strength || a.B_pt.size() != b.B_pt.size()) {
        return false;
    }
    return std::memcmp(a.B_pt.data(), b.B_pt.data(), a.B_pt.size() * sizeof(float)) == 0;
}

struct unique_pair_spec {
    int32_t            layer = -1;
    int32_t            rank  = 0;
    float              strength = 0.0f;
    std::string        tag;
    std::vector<float> B_ggml;   // [n_embd, rank]: B_ggml[c * n_embd + i] = B_pt[i * rank + c]
    std::vector<float> B_t_ggml; // [rank, n_embd]: B_t_ggml[i * rank + c] = B_pt[i * rank + c]
    ggml_tensor *      t_B   = nullptr;
    ggml_tensor *      t_B_t = nullptr;
};

} // namespace

llama_residual_proj::llama_residual_proj() = default;

void llama_residual_proj::clear() {
    for (auto * buf : bufs_) {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
    }
    bufs_.clear();
    for (auto * ctx : ctxs_) {
        if (ctx) {
            ggml_free(ctx);
        }
    }
    ctxs_.clear();
    layers_.clear();
    active_          = false;
    scale_.store(0.0f, std::memory_order_release);
    n_embd_          = 0;
    n_layers_active_ = 0;
    max_rank_        = 0;
    n_unique_pairs_  = 0;
    total_bytes_     = 0;
}

llama_residual_proj::~llama_residual_proj() {
    clear();
}

bool llama_residual_proj::load_safetensors(
        const std::string & path,
        int32_t             n_layer,
        int32_t             n_embd,
        float               scale,
        const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft) {
    clear();

    if (n_layer <= 0 || n_embd <= 0) {
        throw std::runtime_error("residual-proj: invalid model dimensions");
    }
    if (!std::isfinite(scale)) {
        throw std::runtime_error("residual-proj: scale must be finite");
    }

    constexpr size_t k_max_safetensors_bytes = 256u * 1024u * 1024u;

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw std::runtime_error("residual-proj: failed to open '" + path + "'");
    }
    const std::streamoff file_size_off = f.tellg();
    if (file_size_off < 8) {
        throw std::runtime_error("residual-proj: file too small '" + path + "'");
    }
    if ((uint64_t) file_size_off > (uint64_t) k_max_safetensors_bytes) {
        throw std::runtime_error(format(
                "residual-proj: file '%s' exceeds maximum size (%zu MiB)",
                path.c_str(), k_max_safetensors_bytes / (1024u * 1024u)));
    }
    const size_t file_size = (size_t) file_size_off;
    f.seekg(0, std::ios::beg);

    uint64_t header_len = 0;
    f.read(reinterpret_cast<char *>(&header_len), sizeof(header_len));
    if (!f || header_len == 0 || header_len > 64u * 1024u * 1024u || 8u + header_len > file_size) {
        throw std::runtime_error("residual-proj: invalid safetensors header length");
    }

    std::string header_json(header_len, '\0');
    f.read(&header_json[0], (std::streamsize) header_len);
    if (!f) {
        throw std::runtime_error("residual-proj: failed to read safetensors header");
    }

    const size_t data_offset = 8u + (size_t) header_len;
    const size_t data_bytes  = file_size - data_offset;
    std::vector<uint8_t> data_blob(data_bytes);
    if (data_bytes > 0) {
        f.read(reinterpret_cast<char *>(data_blob.data()), (std::streamsize) data_bytes);
        if (!f) {
            throw std::runtime_error("residual-proj: failed to read safetensors data");
        }
    }

    const nlohmann::json hdr = nlohmann::json::parse(header_json);
    if (!hdr.is_object()) {
        throw std::runtime_error("residual-proj: safetensors header is not a JSON object");
    }

    struct layer_host {
        host_entry attn;
        host_entry ffn_moe;
        host_entry ffn_shexp;
    };
    std::vector<layer_host> per_layer((size_t) n_layer);

    int32_t n_tensors_parsed = 0;
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        if (it.key() == "__metadata__") {
            continue;
        }
        parsed_key pk;
        if (!parse_safetensors_key(it.key(), pk)) {
            continue;
        }
        if (pk.layer < 0 || pk.layer >= n_layer) {
            throw std::runtime_error(format(
                    "residual-proj: tensor '%s' layer %d out of range [0, %d)",
                    it.key().c_str(), pk.layer, n_layer));
        }

        const auto & meta = it.value();
        const std::string dtype = meta.at("dtype").get<std::string>();
        const auto shape = meta.at("shape").get<std::vector<int64_t>>();
        const auto offs  = meta.at("data_offsets").get<std::vector<int64_t>>();
        if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0] || (uint64_t) offs[1] > (uint64_t) data_bytes) {
            throw std::runtime_error("residual-proj: invalid data_offsets for '" + it.key() + "'");
        }
        const uint8_t * raw   = data_blob.data() + (size_t) offs[0];
        const size_t    nbyte = (size_t) (offs[1] - offs[0]);

        layer_host & lh = per_layer[(size_t) pk.layer];
        host_entry * dst = nullptr;
        switch (pk.sublayer) {
            case PROJ_SUBLAYER_ATTN:      dst = &lh.attn; break;
            case PROJ_SUBLAYER_FFN_MOE:   dst = &lh.ffn_moe; break;
            case PROJ_SUBLAYER_FFN_SHEXP: dst = &lh.ffn_shexp; break;
            default: continue;
        }

        if (pk.is_B) {
            const int64_t max_allowed_rank = std::min<int64_t>(n_embd, 1024);
            if (shape.size() != 2 || shape[0] != n_embd ||
                shape[1] <= 0 || shape[1] > max_allowed_rank ||
                (size_t) shape[1] > std::numeric_limits<size_t>::max() / (size_t) n_embd) {
                throw std::runtime_error(format(
                        "residual-proj: tensor '%s' expected shape [%d, k] with 1 <= k <= %lld, got [%lld, %lld]",
                        it.key().c_str(), n_embd, (long long) max_allowed_rank,
                        shape.size() > 0 ? (long long) shape[0] : -1LL,
                        shape.size() > 1 ? (long long) shape[1] : -1LL));
            }
            dst->rank = (int32_t) shape[1];
            decode_to_f32(raw, nbyte, dtype, (size_t) n_embd * (size_t) shape[1], dst->B_pt);
            dst->has_B = true;
            n_tensors_parsed++;
        } else if (pk.is_s) {
            for (int64_t d : shape) {
                if (d != 1) {
                    throw std::runtime_error("residual-proj: strength tensor '" + it.key() + "' must have 1 element");
                }
            }
            std::vector<float> sval;
            decode_to_f32(raw, nbyte, dtype, 1, sval);
            dst->strength = sval[0];
            dst->has_s = true;
            n_tensors_parsed++;
        }
    }

    if (n_tensors_parsed == 0) {
        throw std::runtime_error("residual-proj: no recognized projection tensors found in '" + path + "'");
    }

    // Deduplicate bit-identical (B, strength) entries within each layer
    std::vector<unique_pair_spec> specs;
    struct layer_spec_refs {
        int32_t attn_idx      = -1;
        int32_t ffn_moe_idx   = -1;
        int32_t ffn_shexp_idx = -1;
        bool    ffn_shared    = false;
    };
    std::vector<layer_spec_refs> refs((size_t) n_layer);

    auto add_or_reuse = [&](int32_t il, const host_entry & he, const char * tag,
                            const std::vector<std::pair<const host_entry *, int32_t>> & existing) -> int32_t {
        if (!he.has_B) {
            return -1;
        }
        for (const auto & kv : existing) {
            if (host_entries_identical(*kv.first, he)) {
                return kv.second;
            }
        }
        unique_pair_spec sp;
        sp.layer    = il;
        sp.rank     = he.rank;
        sp.strength = he.strength;
        sp.tag      = tag;
        sp.B_ggml.resize((size_t) n_embd * (size_t) he.rank);
        sp.B_t_ggml.resize((size_t) he.rank * (size_t) n_embd);
        // Transpose B_pt[i * k + c] -> B_ggml[c * n_embd + i], copy -> B_t_ggml[i * k + c]
        for (int32_t i = 0; i < n_embd; ++i) {
            for (int32_t c = 0; c < he.rank; ++c) {
                const float v = he.B_pt[(size_t) i * (size_t) he.rank + (size_t) c];
                sp.B_ggml[(size_t) c * (size_t) n_embd + (size_t) i] = v;
                sp.B_t_ggml[(size_t) i * (size_t) he.rank + (size_t) c] = v;
            }
        }
        const int32_t idx = (int32_t) specs.size();
        specs.emplace_back(std::move(sp));
        return idx;
    };

    int32_t n_layers_active = 0;
    int32_t max_rank        = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        const layer_host & lh = per_layer[(size_t) il];
        if (lh.ffn_moe.has_B && lh.ffn_shexp.has_B && !host_entries_identical(lh.ffn_moe, lh.ffn_shexp)) {
            throw std::runtime_error(format(
                    "residual-proj: layer %d has distinct ffn_moe and ffn_shexp bases; only shared FFN basis is supported",
                    il));
        }

        std::vector<std::pair<const host_entry *, int32_t>> existing;

        const int32_t i_attn = add_or_reuse(il, lh.attn, "attn", existing);
        if (i_attn >= 0) {
            existing.emplace_back(&lh.attn, i_attn);
        }
        const int32_t i_moe = add_or_reuse(il, lh.ffn_moe, "ffn_moe", existing);
        if (i_moe >= 0) {
            existing.emplace_back(&lh.ffn_moe, i_moe);
        }
        const int32_t i_sh = add_or_reuse(il, lh.ffn_shexp, "ffn_sh", existing);
        if (i_sh >= 0) {
            existing.emplace_back(&lh.ffn_shexp, i_sh);
        }

        refs[(size_t) il].attn_idx      = i_attn;
        refs[(size_t) il].ffn_moe_idx   = i_moe;
        refs[(size_t) il].ffn_shexp_idx = i_sh;
        refs[(size_t) il].ffn_shared    = (i_moe >= 0 && (i_sh < 0 || i_sh == i_moe)) ||
                                          (i_moe < 0 && i_sh >= 0);

        if (i_attn >= 0 || i_moe >= 0 || i_sh >= 0) {
            n_layers_active++;
            if (i_attn >= 0) max_rank = std::max(max_rank, specs[(size_t) i_attn].rank);
            if (i_moe  >= 0) max_rank = std::max(max_rank, specs[(size_t) i_moe].rank);
            if (i_sh   >= 0) max_rank = std::max(max_rank, specs[(size_t) i_sh].rank);
        }
    }

    if (specs.empty()) {
        throw std::runtime_error("residual-proj: no projection basis (.B) tensors found in '" + path + "'");
    }

    // Group specs by backend buffer type so each unique buft gets one ggml_context + buffer
    std::map<ggml_backend_buffer_type_t, std::vector<size_t>> by_buft;
    for (size_t si = 0; si < specs.size(); ++si) {
        ggml_backend_buffer_type_t buft = select_buft(specs[si].layer);
        if (!buft) {
            throw std::runtime_error("residual-proj: select_buft returned null");
        }
        by_buft[buft].push_back(si);
    }

    size_t total_bytes = 0;
    for (const auto & kv : by_buft) {
        ggml_backend_buffer_type_t buft = kv.first;
        const auto & idxs = kv.second;

        ggml_init_params init_params = {
            /* .mem_size   = */ ggml_tensor_overhead() * idxs.size() * 2u + 4096u,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ggml_context * ctx = ggml_init(init_params);
        if (!ctx) {
            throw std::runtime_error("residual-proj: ggml_init failed");
        }
        ctxs_.push_back(ctx);

        for (size_t si : idxs) {
            unique_pair_spec & sp = specs[si];
            sp.t_B   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, sp.rank);
            sp.t_B_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sp.rank, n_embd);
            ggml_format_name(sp.t_B,   "rproj.L%d.%s.B",   sp.layer, sp.tag.c_str());
            ggml_format_name(sp.t_B_t, "rproj.L%d.%s.B_t", sp.layer, sp.tag.c_str());
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            throw std::runtime_error(format(
                    "residual-proj: failed to allocate buffer on '%s'",
                    ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs_.push_back(buf);
        total_bytes += ggml_backend_buffer_get_size(buf);

        for (size_t si : idxs) {
            unique_pair_spec & sp = specs[si];
            ggml_backend_tensor_set(sp.t_B,   sp.B_ggml.data(),   0, ggml_nbytes(sp.t_B));
            ggml_backend_tensor_set(sp.t_B_t, sp.B_t_ggml.data(), 0, ggml_nbytes(sp.t_B_t));
        }
    }

    layers_.assign((size_t) n_layer, llama_residual_proj_layer{});
    auto fill_entry = [&](int32_t si, llama_residual_proj_entry & dst) {
        if (si < 0) {
            return;
        }
        const unique_pair_spec & sp = specs[(size_t) si];
        dst.B        = sp.t_B;
        dst.B_t      = sp.t_B_t;
        dst.strength = sp.strength;
        dst.rank     = sp.rank;
    };
    for (int32_t il = 0; il < n_layer; ++il) {
        fill_entry(refs[(size_t) il].attn_idx,      layers_[(size_t) il].attn);
        fill_entry(refs[(size_t) il].ffn_moe_idx,   layers_[(size_t) il].ffn_moe);
        fill_entry(refs[(size_t) il].ffn_shexp_idx, layers_[(size_t) il].ffn_shexp);
        layers_[(size_t) il].ffn_shared = refs[(size_t) il].ffn_shared;
    }

    active_          = true;
    scale_.store(scale, std::memory_order_release);
    n_embd_          = n_embd;
    n_layers_active_ = n_layers_active;
    max_rank_        = max_rank;
    n_unique_pairs_  = (int32_t) specs.size();
    total_bytes_     = total_bytes;

    LLAMA_LOG_INFO("[residual-proj] loaded '%s': layers=%d/%d max_rank=%d unique_pairs=%d bufs=%zu bytes=%.2f MiB scale=%.3f\n",
            path.c_str(), n_layers_active_, n_layer, max_rank_, n_unique_pairs_,
            bufs_.size(), (double) total_bytes_ / (1024.0 * 1024.0), (double) scale);

    return true;
}

const llama_residual_proj_layer * llama_residual_proj::layer(int32_t il) const {
    if (!active_ || il < 0 || (size_t) il >= layers_.size()) {
        return nullptr;
    }
    return &layers_[(size_t) il];
}

struct ggml_tensor * llama_residual_proj::apply_entry(
        struct ggml_context *             ctx0,
        struct ggml_tensor *              cur,
        const llama_residual_proj_entry & entry,
        int32_t                           il,
        const char *                      tag,
        float                             scale) const {
    if (!active_ || scale == 0.0f || !std::isfinite(scale) || !cur || !entry.B || !entry.B_t) {
        return cur;
    }
    const float alpha = -entry.strength * scale;
    if (alpha == 0.0f) {
        return cur;
    }
    ggml_tensor * proj  = ggml_mul_mat(ctx0, entry.B, cur);
    ggml_format_name(proj, "rproj_%s_proj-%d", tag, il);

    proj = ggml_scale(ctx0, proj, alpha);
    ggml_format_name(proj, "rproj_%s_scale-%d", tag, il);

    ggml_tensor * delta = ggml_mul_mat(ctx0, entry.B_t, proj);
    ggml_format_name(delta, "rproj_%s_delta-%d", tag, il);

    ggml_tensor * out = ggml_add(ctx0, cur, delta);
    ggml_format_name(out, "rproj_%s_out-%d", tag, il);
    return out;
}

struct ggml_tensor * llama_residual_proj::apply_attn(
        struct ggml_context * ctx0,
        struct ggml_tensor *  cur,
        int32_t               il,
        float                 scale) const {
    const auto * lp = layer(il);
    if (!lp) {
        return cur;
    }
    return apply_entry(ctx0, cur, lp->attn, il, "attn", scale);
}

struct ggml_tensor * llama_residual_proj::apply_ffn(
        struct ggml_context * ctx0,
        struct ggml_tensor *  cur,
        int32_t               il,
        float                 scale) const {
    const auto * lp = layer(il);
    if (!lp) {
        return cur;
    }
    const auto & e = lp->ffn_moe.B ? lp->ffn_moe : lp->ffn_shexp;
    return apply_entry(ctx0, cur, e, il, "ffn", scale);
}

std::unique_ptr<llama_residual_proj> llama_residual_proj::from_params_or_env(
        const char * param_path,
        float        param_scale,
        int32_t      n_layer,
        int32_t      n_embd,
        const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft) {
    if (param_path && param_path[0] != '\0') {
        auto proj = std::make_unique<llama_residual_proj>();
        proj->load_safetensors(param_path, n_layer, n_embd, param_scale, select_buft);
        return proj;
    }
    return from_env(n_layer, n_embd, select_buft);
}

std::unique_ptr<llama_residual_proj> llama_residual_proj::from_env(
        int32_t n_layer,
        int32_t n_embd,
        const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft) {
    const char * path = std::getenv("LLAMA_RESIDUAL_PROJ_PATH");
    if (!path || path[0] == '\0') {
        return nullptr;
    }

    float scale = 1.0f;
    if (const char * scale_str = std::getenv("LLAMA_RESIDUAL_PROJ_SCALE")) {
        if (scale_str[0] != '\0') {
            char * end = nullptr;
            errno = 0;
            const float parsed = std::strtof(scale_str, &end);
            if (errno != 0 || end == scale_str || *end != '\0' || !std::isfinite(parsed)) {
                throw std::runtime_error(format(
                        "residual-proj: invalid LLAMA_RESIDUAL_PROJ_SCALE='%s'", scale_str));
            }
            scale = parsed;
        }
    }

    auto proj = std::make_unique<llama_residual_proj>();
    proj->load_safetensors(path, n_layer, n_embd, scale, select_buft);
    return proj;
}
