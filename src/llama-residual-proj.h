#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct llama_residual_proj_entry {
    struct ggml_tensor * B        = nullptr; // [n_embd, k] F32: ggml_mul_mat(B, cur) -> [k, T] = B^T @ cur
    struct ggml_tensor * B_t      = nullptr; // [k, n_embd] F32: ggml_mul_mat(B_t, proj) -> [n_embd, T] = B @ proj
    float                strength = 0.0f;
    int32_t              rank     = 0;
};

struct llama_residual_proj_layer {
    llama_residual_proj_entry attn;
    llama_residual_proj_entry ffn_moe;
    llama_residual_proj_entry ffn_shexp;
    bool                      ffn_shared = false; // true when ffn_moe & ffn_shexp share identical (B, strength)
};

// Runtime low-rank residual projection:
//   y' = y - (strength * scale) * B @ (B^T @ y)
// Equivalent to offline output-dimension weight edit W' = (I - s B B^T) W
// without modifying quantized weights or touching MoE slot banks.
class llama_residual_proj {
public:
    llama_residual_proj();
    ~llama_residual_proj();

    llama_residual_proj(const llama_residual_proj &) = delete;
    llama_residual_proj & operator=(const llama_residual_proj &) = delete;

    // Load per-layer projection bases from a .safetensors file.
    // Supported tensor keys:
    //   <prefix>.layers.<L>.<sublayer>.B  (shape [n_embd, k], F32/F16/BF16)
    //   <prefix>.layers.<L>.<sublayer>.s  (shape [1] or [], F32/F16/BF16; defaults to 1.0 if omitted)
    // where <sublayer> matches attention output projection or FFN down projection.
    // Throws std::runtime_error on I/O, format, or shape mismatch errors.
    bool load_safetensors(
            const std::string & path,
            int32_t             n_layer,
            int32_t             n_embd,
            float               scale,
            const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft);

    bool  is_active() const { return active_ && scale_.load(std::memory_order_acquire) != 0.0f; }
    float scale() const     { return scale_.load(std::memory_order_acquire); }
    void  set_scale(float s) { scale_.store(s, std::memory_order_release); }

    int32_t n_layers_active() const { return n_layers_active_; }
    int32_t max_rank() const        { return max_rank_; }
    int32_t n_unique_pairs() const  { return n_unique_pairs_; }
    size_t  total_bytes() const     { return total_bytes_; }

    const llama_residual_proj_layer * layer(int32_t il) const;

    // Apply projection to a [n_embd, T] F32 activation tensor using pure ggml ops:
    //   proj  = ggml_mul_mat(ctx0, entry.B, cur)             -> [k, T]
    //   proj  = ggml_scale(ctx0, proj, -entry.strength * s)  -> [k, T]
    //   delta = ggml_mul_mat(ctx0, entry.B_t, proj)          -> [n_embd, T]
    //   cur   = ggml_add(ctx0, cur, delta)                   -> [n_embd, T]
    // Returns cur unchanged when inactive, scale == 0.0, or layer/sublayer has no entry.
    struct ggml_tensor * apply_attn(struct ggml_context * ctx0, struct ggml_tensor * cur, int32_t il, float scale) const;
    struct ggml_tensor * apply_ffn(struct ggml_context * ctx0, struct ggml_tensor * cur, int32_t il, float scale) const;
    struct ggml_tensor * apply_entry(
            struct ggml_context * ctx0,
            struct ggml_tensor * cur,
            const llama_residual_proj_entry & entry,
            int32_t il,
            const char * tag,
            float scale) const;

    struct ggml_tensor * apply_attn(struct ggml_context * ctx0, struct ggml_tensor * cur, int32_t il) const {
        return apply_attn(ctx0, cur, il, scale());
    }
    struct ggml_tensor * apply_ffn(struct ggml_context * ctx0, struct ggml_tensor * cur, int32_t il) const {
        return apply_ffn(ctx0, cur, il, scale());
    }

    // Resolve from model params (params.residual_proj_path / scale) if provided,
    // otherwise fall back to LLAMA_RESIDUAL_PROJ_PATH / LLAMA_RESIDUAL_PROJ_SCALE (default 1.0).
    // Returns nullptr if neither specifies a path.
    static std::unique_ptr<llama_residual_proj> from_params_or_env(
            const char * param_path,
            float        param_scale,
            int32_t      n_layer,
            int32_t      n_embd,
            const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft);

    // Read LLAMA_RESIDUAL_PROJ_PATH and LLAMA_RESIDUAL_PROJ_SCALE (default 1.0).
    // Returns nullptr if LLAMA_RESIDUAL_PROJ_PATH is unset or empty.
    static std::unique_ptr<llama_residual_proj> from_env(
            int32_t n_layer,
            int32_t n_embd,
            const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft);

private:
    void clear();

    bool               active_          = false;
    std::atomic<float> scale_           { 1.0f };
    int32_t n_embd_          = 0;
    int32_t n_layers_active_ = 0;
    int32_t max_rank_        = 0;
    int32_t n_unique_pairs_  = 0;
    size_t  total_bytes_     = 0;

    std::vector<llama_residual_proj_layer> layers_;
    std::vector<struct ggml_context *>     ctxs_;
    std::vector<ggml_backend_buffer_t>     bufs_;
};
