#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moss_tts {

// Configuration parsed from MOSS-TTS GGUF metadata (moss_tts.*).
// Supports both v1.5 Local Depth (1L RoPE-GPT2, d=2560, h=32, head_dim=80,
// n_inner=9728, SiLU, NORMAL RoPE base=1e6, 12 RVQ + independent binary head)
// and generic N-layer RoPE-GPT2 reuse (e.g. Nano 12L gelu_new / 16 RVQ).
struct MossLocalDepthConfig {
    uint32_t    schema_version = 1;
    std::string architecture;
    std::string variant;
    std::string tensor_prefix = "moss_tts.local.";

    std::string backbone_type       = "gpt2";
    uint32_t    block_count         = 0;
    uint32_t    embedding_length    = 0;
    uint32_t    feed_forward_length = 0;
    uint32_t    head_count          = 0;
    uint32_t    head_dim            = 0;
    uint32_t    max_seq_len         = 0;
    std::string norm_type           = "layer_norm";
    float       norm_eps            = 1e-6f;
    std::string rope_type           = "normal"; // "normal" or "none"
    float       rope_freq_base      = 1000000.0f;
    std::string activation          = "silu";   // "silu", "gelu_new", "gelu", "gelu_erf"

    uint32_t              n_vq             = 0;
    uint32_t              audio_vocab_size = 0;
    std::vector<uint32_t> audio_codebook_sizes;
    uint32_t              audio_pad_token_id = 0;
    uint32_t              sampling_rate      = 48000;
    float                 frame_rate_hz      = 12.5f;

    std::string           local_text_head_mode = "binary"; // "binary" or "full_vocab"
    std::vector<uint32_t> local_text_candidate_ids;
    bool                  local_text_head_present     = false;
    bool                  local_text_head_independent = false;
    std::vector<bool>     tied_audio_lm_heads;
    bool                  local_kv_must_be_f16 = true;

    int32_t pad_token_id                  = 151643;
    int32_t im_start_token_id             = 151644;
    int32_t im_end_token_id               = 151645;
    int32_t audio_start_token_id          = 151669;
    int32_t audio_end_token_id            = 151670;
    int32_t audio_user_slot_token_id      = 151654;
    int32_t audio_assistant_slot_token_id = 151656;
};

struct MossLocalDepthParams {
    int            n_threads = 4;
    ggml_backend_t backend   = nullptr; // Non-owning accelerator/CPU backend; nullptr uses internal CPU backend.

    // Static KV cache dtype. Defaults to GGML_TYPE_F16 (required for head_dim=80
    // Hexagon HTP compatibility). GGML_TYPE_F32 is also accepted for CPU oracle checks;
    // quantized KV types (e.g. Q8_0 / Q4_0) are always rejected fail-closed.
    ggml_type kv_type = GGML_TYPE_F16;

    // When false, only loads the N-layer RoPE-GPT2 transformer blocks and output_norm
    // (for reusing this module as a standalone GPT-2 backbone without RVQ heads).
    bool load_heads_and_audio_embd = true;

    // Optional overrides when loading a non-local GPT-2 prefix (e.g. global Nano stack).
    std::string meta_prefix_override;   // Defaults to "moss_tts.local."
    std::string tensor_prefix_override; // Defaults to "moss_tts.local."
};

// Config-driven N-layer RoPE-GPT2 Local Depth Transformer + tied RVQ embeddings/heads
// + independent binary stop/continue head.
class MossLocalDepth {
public:
    MossLocalDepth();
    ~MossLocalDepth();

    MossLocalDepth(const MossLocalDepth &)             = delete;
    MossLocalDepth & operator=(const MossLocalDepth &) = delete;
    MossLocalDepth(MossLocalDepth &&) noexcept;
    MossLocalDepth & operator=(MossLocalDepth &&) noexcept;

    // Load Local Depth Transformer weights and metadata from a MOSS-TTS GGUF file.
    // Atomic on failure: if loading fails, any previously loaded instance remains intact.
    bool load(const std::string &          gguf_path,
              const MossLocalDepthParams & params = {},
              std::string *                err    = nullptr);

    void unload();

    // Safe to call on a moved-from instance.
    bool                         is_loaded() const;
    const MossLocalDepthConfig & config() const;
    ggml_type                    active_kv_type() const;
    bool                         is_kv_poisoned() const;
    int64_t                      kv_length() const;

    // Clear the static KV cache slots, reset position to 0, and clear any poison state.
    void reset_kv();

    // Read one row from audio_embeddings.{channel}.weight into F32 vector [embedding_length].
    bool lookup_audio_embedding(uint32_t             channel,
                                int32_t              code,
                                std::vector<float> & out_embd,
                                std::string *        err = nullptr) const;

    // Accumulate sum_{k=0..n_vq-1} I(codes_row[k] != audio_pad_token_id) * audio_embd[k][codes_row[k]]
    // into dst_embd[0..embedding_length-1].
    bool add_audio_embeddings_to_row(const int32_t * codes_row,
                                     size_t          n_codes,
                                     float *         dst_embd,
                                     std::string *   err = nullptr) const;

    // Local frame step 0:
    //   - Resets the static KV cache to position 0.
    //   - Runs the N-layer RoPE-GPT2 stack on global hidden state h_g [embedding_length] at pos=0 -> h_l0.
    //   - Computes binary text stop/continue logits via local_text_lm_head(h_l0) -> [2]
    //     (index 0 = continue slot token, index 1 = audio_end token).
    //   - Reuses h_l0 to compute RVQ channel 0 logits via audio_lm_head[0](h_l0) -> [codebook_sizes[0]].
    bool step_initial(const float *        h_g,
                      std::vector<float> & out_text_logits,
                      std::vector<float> & out_audio0_logits,
                      std::vector<float> * out_h_l0 = nullptr,
                      std::string *        err      = nullptr);

    // Local frame step k (1 <= channel < n_vq):
    //   - Requires kv_length() == channel and !is_kv_poisoned().
    //   - Fetches audio_embeddings[channel - 1](prev_audio_code) via GET_ROWS on the shared weight.
    //   - Runs the N-layer RoPE-GPT2 stack at pos=channel attending over KV slots [0..channel] -> h_lk.
    //   - Computes RVQ channel k logits via audio_lm_head[channel](h_lk) -> [codebook_sizes[channel]].
    bool step_channel(uint32_t             channel,
                      int32_t              prev_audio_code,
                      std::vector<float> & out_audio_logits,
                      std::vector<float> * out_h_lk = nullptr,
                      std::string *        err      = nullptr);

    // Generic N-layer RoPE-GPT2 forward returning final LayerNorm'd hidden states [n_tokens, embedding_length].
    //   - use_kv == false: stateless causal forward (pos 0..n_tokens-1), does not touch persistent KV cache.
    //   - use_kv == true:  appends n_tokens to persistent KV cache starting at kv_length().
    bool forward_hidden(const float *        embd_seq,
                        int64_t              n_tokens,
                        bool                 use_kv,
                        std::vector<float> & out_hidden,
                        std::string *        err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace moss_tts
