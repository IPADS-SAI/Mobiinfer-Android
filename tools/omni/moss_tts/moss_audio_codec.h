#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moss_tts {

enum class MossAudioCodecRole {
    UNKNOWN = 0,
    ENCODER = 1,
    DECODER = 2,
    UNIFIED = 3,
};

enum class MossAudioKvType {
    AUTO = 0, // F32 on CPU for uniform flash-attn accumulation; F16 on accelerator backends.
    F16  = 1, // Force F16 ring KV cache.
    F32  = 2, // Force F32 ring KV cache.
};

struct MossAudioStageConfig {
    uint32_t module_index = 0;
    bool     is_patch     = false;
    uint32_t patch_size   = 1;

    // Valid when !is_patch (ProjectedTransformer stage):
    uint32_t    input_dim       = 0;
    uint32_t    output_dim      = 0;
    uint32_t    d_model         = 0;
    uint32_t    num_heads       = 0;
    uint32_t    num_layers      = 0;
    uint32_t    dim_feedforward = 0;
    uint32_t    context_tokens  = 0;
    float       layer_scale     = 0.0f;
    float       max_period      = 10000.0f;
    bool        causal          = true;
    std::string norm            = "layer_norm";
    std::string gating          = "none";
};

struct MossAudioQuantizerConfig {
    std::string type           = "rlfq";
    uint32_t    input_dim      = 0;
    uint32_t    rvq_dim        = 0;
    uint32_t    output_dim     = 0;
    uint32_t    num_quantizers = 0;
    uint32_t    codebook_size  = 0;
    uint32_t    codebook_dim   = 0;
    float       l2_norm_eps    = 1e-12f;
};

struct MossAudioCodecConfig {
    uint32_t           schema_version = 1;
    std::string        variant;      // "v2", "nano", "custom"
    std::string        architecture; // "moss_audio_encoder", "moss_audio_decoder", "moss_audio_codec"
    MossAudioCodecRole role = MossAudioCodecRole::UNKNOWN;

    uint32_t    sample_rate               = 48000;
    uint32_t    downsample_rate           = 3840;
    uint32_t    num_channels              = 2;
    bool        enable_channel_interleave = true;
    uint32_t    channel_interleave_factor = 2;
    uint32_t    internal_sample_rate      = 96000;
    float       frame_rate_hz             = 12.5f;
    std::string channel_layout            = "interleaved_stereo";
    uint32_t    code_dim                  = 0;

    std::string activation = "gelu_erf"; // "gelu_erf" (v2) or "gelu" (tanh approx)
    float       norm_eps   = 1e-5f;
    std::string rope_type  = "normal";

    std::vector<MossAudioStageConfig> encoder_stages;
    std::vector<MossAudioStageConfig> decoder_stages;
    MossAudioQuantizerConfig          quantizer;

    std::vector<uint32_t> encoder_block_contexts() const;
    std::vector<uint32_t> decoder_block_contexts() const;
};

struct MossAudioCodecParams {
    int             n_threads                      = 4;
    ggml_backend_t  backend                        = nullptr; // Non-owning accelerator/CPU backend; nullptr uses internal CPU backend.
    MossAudioKvType kv_type                        = MossAudioKvType::AUTO;
    int64_t         max_non_streaming_stage_tokens = 1024;
};

// Planar PCM layout:      [channel][sample] => pcm[c * n_samples + t].
// Interleaved PCM layout: [sample][channel] => pcm[t * n_channels + c].
bool interleave_pcm_and_pad(const float *        pcm_planar,
                            size_t               n_channels,
                            size_t               n_samples,
                            size_t               downsample_rate,
                            bool                 enable_interleave,
                            std::vector<float> & out_interleaved,
                            size_t *             out_padded_samples = nullptr,
                            std::string *        err                = nullptr);

bool deinterleave_pcm(const float *        pcm_interleaved,
                      size_t               n_interleaved_samples,
                      size_t               n_channels,
                      bool                 enable_interleave,
                      std::vector<float> & out_planar,
                      std::string *        err = nullptr);

// Code layout conversion helpers:
//   frame-major:     codes[t * n_quantizers + q] (default for streaming API)
//   quantizer-major: codes[q * n_frames + t]     (matches PyTorch [n_vq, 1, T])
void codes_quantizer_major_to_frame_major(const int32_t *        src_qm,
                                          size_t                 n_quantizers,
                                          size_t                 n_frames,
                                          std::vector<int32_t> & dst_fm);

void codes_frame_major_to_quantizer_major(const int32_t *        src_fm,
                                          size_t                 n_frames,
                                          size_t                 n_quantizers,
                                          std::vector<int32_t> & dst_qm);

// Config-driven streaming 48 kHz stereo C++/ggml audio codec supporting
// MOSS-Audio-Tokenizer-v2 and MOSS-Audio-Tokenizer-Nano (split encoder,
// split decoder, or unified GGUF).
class MossAudioCodec {
public:
    MossAudioCodec();
    ~MossAudioCodec();

    MossAudioCodec(const MossAudioCodec &)             = delete;
    MossAudioCodec & operator=(const MossAudioCodec &) = delete;
    MossAudioCodec(MossAudioCodec &&) noexcept;
    MossAudioCodec & operator=(MossAudioCodec &&) noexcept;

    // Load a causal MOSS-Audio-Tokenizer GGUF (split encoder, split decoder, or unified).
    // Atomic on failure: if loading fails, any previously loaded model remains intact.
    bool load(const std::string &          gguf_path,
              const MossAudioCodecParams & params = {},
              std::string *                err    = nullptr);

    void unload();

    // Safe to call even on a moved-from instance (returns false / defaults).
    bool is_loaded() const;
    bool has_encoder() const;
    bool has_decoder() const;

    const MossAudioCodecConfig & config() const;
    ggml_type                    active_kv_type() const;

    // Reset streaming ring KV caches, poison flags, and any buffered PCM remainder.
    void reset();
    void reset_encoder();
    void reset_decoder();

    int64_t encoder_stream_frames() const;
    int64_t decoder_stream_frames() const;

    // Pure CPU F32 quantizer helpers.
    // codes_fm layout: [n_frames, n_quantizers] (frame-major).
    // latents layout:  [n_frames, code_dim]     (frame-major).
    // Passing n_quantizers == 0 uses all config().quantizer.num_quantizers.
    bool decode_codes_to_latents(const int32_t *      codes_fm,
                                 size_t               n_frames,
                                 size_t               n_quantizers,
                                 std::vector<float> & out_latents,
                                 std::string *        err = nullptr) const;

    bool encode_latents_to_codes(const float *          latents,
                                 size_t                 n_frames,
                                 size_t                 n_quantizers,
                                 std::vector<int32_t> & out_codes_fm,
                                 std::string *          err = nullptr) const;

    // Stateless full-sequence decode (does not mutate streaming KV state).
    // out_pcm_planar has shape [num_channels, n_frames * downsample_rate].
    bool decode(const int32_t *      codes_fm,
                size_t               n_frames,
                size_t               n_quantizers,
                std::vector<float> & out_pcm_planar,
                std::string *        err = nullptr);

    // Stateful streaming decode for an arbitrary-length chunk (e.g. first chunk 2..4, steady-state 8).
    // Writes THIS chunk's planar PCM [num_channels, n_frames * downsample_rate] into out_pcm_planar.
    bool decode_chunk(const int32_t *      codes_fm,
                      size_t               n_frames,
                      size_t               n_quantizers,
                      std::vector<float> & out_pcm_planar,
                      std::string *        err = nullptr);

    // Stateless full-sequence encode (does not mutate streaming KV state).
    // pcm_planar has shape [num_channels, n_samples]; zero-padded to a multiple of downsample_rate.
    // out_codes_fm has shape [ceil(n_samples / downsample_rate), n_quantizers_used].
    bool encode(const float *          pcm_planar,
                size_t                 n_samples,
                size_t                 n_quantizers,
                std::vector<int32_t> & out_codes_fm,
                std::vector<float> *   out_latents = nullptr,
                std::string *          err         = nullptr);

    // Stateful streaming encode chunk.
    // Buffers any trailing remainder (< downsample_rate) across calls and emits all complete frames.
    bool encode_chunk(const float *          pcm_planar,
                      size_t                 n_samples,
                      size_t                 n_quantizers,
                      std::vector<int32_t> & out_codes_fm,
                      std::vector<float> *   out_latents = nullptr,
                      std::string *          err         = nullptr);

    // Zero-pad any buffered streaming encode remainder to downsample_rate and emit the final frame.
    // No-op (clears outputs, returns true) when no remainder is buffered.
    bool flush_encode(size_t                 n_quantizers,
                      std::vector<int32_t> & out_codes_fm,
                      std::vector<float> *   out_latents = nullptr,
                      std::string *          err         = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace moss_tts
