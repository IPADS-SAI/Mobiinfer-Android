#pragma once

#include "moss_audio_codec.h"
#include "moss_local_depth.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace moss_tts {

enum class MossTtsPromptMode {
    GENERATION   = 0, // Plain TTS or reference-audio voice cloning.
    CONTINUATION = 1, // Prompt-audio continuation inside the assistant turn.
};

struct MossTtsPromptRequest {
    MossTtsPromptMode mode = MossTtsPromptMode::GENERATION;

    // Text to synthesize (supports inline control tags such as "[pause 0.5s]").
    std::string text;

    // Optional structured instruction fields matching MossTTSLocalProcessor.
    // Empty/whitespace strings and tokens < 0 render as "None".
    std::string language;
    std::string instruction;
    int32_t     tokens = -1;
    std::string quality;
    std::string sound_event;
    std::string ambient_sound;

    // GENERATION mode: optional list of reference audio RVQ code sequences.
    // Each entry is frame-major [T_ref * n_vq].
    std::vector<std::vector<int32_t>> reference_audio_codes;

    // CONTINUATION mode: optional prompt audio RVQ codes (frame-major [T_prompt * n_vq]).
    std::vector<int32_t> continuation_audio_codes;
};

struct MossTtsSamplingParams {
    bool do_sample = true; // false => deterministic greedy argmax

    // Binary local text head (continue slot vs audio_end).
    float   text_temperature = 1.0f;
    int32_t text_top_k       = 50;
    float   text_top_p       = 1.0f;

    // RVQ audio heads (channels 0..n_vq-1).
    float              audio_temperature        = 1.7f;
    int32_t            audio_top_k              = 25;
    float              audio_top_p              = 0.8f;
    float              audio_repetition_penalty = 1.0f;
    std::vector<float> channel_repetition_penalties; // Optional per-channel overrides (empty => use audio_repetition_penalty).

    uint64_t seed = 42;

    int32_t max_new_frames     = 250; // 12.5 Hz => 20s default budget
    int32_t min_new_frames     = 1;
    int32_t first_chunk_frames = 4;   // Lower TTFA for the first streaming chunk
    int32_t chunk_frames       = 8;   // Steady-state streaming chunk size

    bool decode_audio     = true;  // Decode RVQ codes via MossAudioCodec when a decoder is loaded
    bool capture_trace    = false; // Record hidden states and per-step logits in MossTtsSynthesisResult
    bool force_all_frames = false; // Ignore early EOS stop (for fixed-length parity trace comparison)
};

struct MossTtsRuntimeParams {
    int32_t         n_threads     = 4;
    int32_t         n_gpu_layers  = 0;
    uint32_t        n_ctx         = 2048;
    uint32_t        n_batch       = 512;
    uint32_t        n_ubatch      = 512;
    bool            use_mmap      = true;
    ggml_type       local_kv_type = GGML_TYPE_F16;
    MossAudioKvType codec_kv_type = MossAudioKvType::AUTO;
    ggml_backend_t  local_backend = nullptr; // Non-owning optional backend for Local Depth
    ggml_backend_t  codec_backend = nullptr; // Non-owning optional backend for Audio Codec
};

struct MossTtsSynthesisResult {
    // Row-major [prompt_tokens, n_vq + 1] prompt matrix fed to Global Backbone.
    std::vector<int32_t> prompt_input_ids;
    size_t               prompt_tokens = 0;

    // Frame-major [generated_frames, n_vq] RVQ audio codes.
    std::vector<int32_t> generated_codes;
    size_t               generated_frames = 0;

    // Planar stereo PCM [num_channels, num_samples_per_channel] at sample_rate (48 kHz).
    std::vector<float> pcm_planar;
    uint32_t           sample_rate             = 48000;
    uint32_t           num_channels            = 2;
    size_t             num_samples_per_channel = 0;

    bool stopped_by_eos = false;
    bool cancelled      = false;

    // Populated only when MossTtsSamplingParams::capture_trace == true:
    std::vector<float>   global_inputs_embeds; // [prompt_tokens, d_model]
    std::vector<float>   global_hidden_states; // [generated_frames, d_model]
    std::vector<float>   local_hidden_steps;   // [generated_frames, n_vq, d_model]
    std::vector<float>   local_text_logits;    // [generated_frames, 2]
    std::vector<int32_t> local_text_token_ids; // [generated_frames]
    std::vector<float>   local_audio_logits;   // [generated_frames, n_vq, audio_vocab_size]
};

// Return true to cancel synthesis cleanly.
using MossTtsCancelCallback = std::function<bool()>;

// Streaming stereo PCM callback. Return false to cancel synthesis cleanly.
// On trailing EOS flush when no pending decoded frames remain (and at least one
// non-final chunk was previously emitted), the runtime may invoke this callback
// once with (nullptr, num_channels, 0, true) to signal end-of-stream.
using MossTtsAudioChunkCallback = std::function<bool(const float * pcm_planar,
                                                     uint32_t      num_channels,
                                                     size_t        n_samples_per_channel,
                                                     bool          is_final)>;

using MossTtsTokenizerFn =
    std::function<bool(const std::string & text, std::vector<int32_t> & out_ids, std::string * err)>;

// Exact C++ port of MossTTSLocalProcessor prompt construction.
// Produces row-major [out_n_tokens, cfg.n_vq + 1] matrix (col 0 = text token ID,
// cols 1..n_vq = RVQ audio codes or cfg.audio_pad_token_id).
bool build_moss_tts_prompt_input_ids(const MossLocalDepthConfig & cfg,
                                     const MossTtsPromptRequest & request,
                                     const MossTtsTokenizerFn &   tokenize_fn,
                                     std::vector<int32_t> &       out_input_ids,
                                     size_t &                     out_n_tokens,
                                     std::string *                err = nullptr);

// Exact C++ port of MossTTSLocalModel._sample_next_token:
//   1. Finiteness validation on logits
//   2. Repetition penalty on unique previous_tokens
//   3. Greedy argmax when !do_sample
//   4. Temperature scaling -> top-k -> top-p (keeping top-1) -> categorical sample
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
                       std::string *                err = nullptr);

// Reference audio preprocessing aligned with MossTTSLocalProcessor:
//   - Mono duplicated to 2 channels; >2 channels truncated to first 2 channels.
//   - Resampled to target_sample_rate (default 48000 Hz) if needed.
//   - Loudness normalized to target_dbfs (-20.0 dBFS) clamped to [min_gain_db, max_gain_db] ([-3, +3] dB).
bool prepare_reference_audio(const float *        pcm_planar,
                             uint32_t             num_channels,
                             size_t               n_samples_per_channel,
                             uint32_t             sample_rate,
                             uint32_t             target_sample_rate,
                             std::vector<float> & out_stereo_planar,
                             size_t &             out_samples_per_channel,
                             float                target_dbfs = -20.0f,
                             float                min_gain_db = -3.0f,
                             float                max_gain_db = 3.0f,
                             std::string *        err         = nullptr);

// 16-bit PCM WAV I/O (supports mono and 48 kHz stereo planar buffers).
bool write_wav_i16(const std::string & path,
                   const float *       pcm_planar,
                   uint32_t            num_channels,
                   size_t              n_samples_per_channel,
                   uint32_t            sample_rate,
                   std::string *       err = nullptr);

bool read_wav_f32(const std::string &  path,
                  std::vector<float> & out_pcm_planar,
                  uint32_t &           out_num_channels,
                  size_t &             out_n_samples_per_channel,
                  uint32_t &           out_sample_rate,
                  std::string *        err = nullptr);

// Unified MOSS-TTS end-to-end runtime:
//   Global Qwen3 Backbone (skipping unused lm_head, CPU token_embd)
//   + MossLocalDepth (12.5 Hz synchronous 13-step frame loop, F16 KV)
//   + MossAudioCodec (48 kHz stereo chunked streaming decode & reference encode).
class MossTtsRuntime {
public:
    MossTtsRuntime();
    ~MossTtsRuntime();

    MossTtsRuntime(const MossTtsRuntime &)             = delete;
    MossTtsRuntime & operator=(const MossTtsRuntime &) = delete;
    MossTtsRuntime(MossTtsRuntime &&) noexcept;
    MossTtsRuntime & operator=(MossTtsRuntime &&) noexcept;

    // Load MOSS-TTS GGUF and optional audio decoder / encoder GGUF files.
    // Atomic on failure: if loading fails, any previously loaded instance remains intact.
    // decoder_gguf_path and encoder_gguf_path may be empty (codes-only or decode-only mode).
    // If decoder_gguf_path is a unified codec GGUF and encoder_gguf_path is empty, the unified
    // codec serves both encoding and decoding without loading a second copy.
    bool load(const std::string &          tts_gguf_path,
              const std::string &          decoder_gguf_path = "",
              const std::string &          encoder_gguf_path = "",
              const MossTtsRuntimeParams & params            = {},
              std::string *                err               = nullptr);

    void unload();

    // Safe to call even on a moved-from instance.
    bool                         is_loaded() const;
    bool                         has_audio_decoder() const;
    bool                         has_audio_encoder() const;
    const MossLocalDepthConfig & local_config() const;
    uint32_t                     global_hidden_size() const;
    int32_t                      vocab_size() const;

    // Tokenize text using the embedded GGUF vocabulary (add_special=false, parse_special=true).
    bool tokenize_text(const std::string & text, std::vector<int32_t> & out_ids, std::string * err = nullptr) const;

    // Build prompt input_ids [n_tokens, n_vq + 1] via MossTTSLocalProcessor rules.
    bool build_prompt_input_ids(const MossTtsPromptRequest & request,
                                std::vector<int32_t> &       out_input_ids,
                                size_t &                     out_n_tokens,
                                std::string *                err = nullptr) const;

    // Preprocess (stereo + resample + loudness normalize) and encode reference audio into [T, n_vq] codes.
    bool encode_reference_pcm(const float *          pcm_planar,
                              uint32_t               num_channels,
                              size_t                 n_samples_per_channel,
                              uint32_t               sample_rate,
                              std::vector<int32_t> & out_codes_fm,
                              size_t &               out_n_frames,
                              std::string *          err = nullptr);

    bool encode_reference_wav_file(const std::string &    wav_path,
                                   std::vector<int32_t> & out_codes_fm,
                                   size_t &               out_n_frames,
                                   std::string *          err = nullptr);

    // End-to-end synthesis from a structured prompt request.
    bool synthesize(const MossTtsPromptRequest &      request,
                    const MossTtsSamplingParams &     sampling,
                    MossTtsSynthesisResult &          out_result,
                    const MossTtsAudioChunkCallback & chunk_cb  = nullptr,
                    const MossTtsCancelCallback &     cancel_cb = nullptr,
                    std::string *                     err       = nullptr);

    // End-to-end synthesis from an explicit pre-built [n_prompt_tokens, n_vq + 1] input_ids matrix.
    bool synthesize_from_input_ids(const int32_t *                   prompt_input_ids,
                                   size_t                            n_prompt_tokens,
                                   const MossTtsSamplingParams &     sampling,
                                   MossTtsSynthesisResult &          out_result,
                                   const MossTtsAudioChunkCallback & chunk_cb  = nullptr,
                                   const MossTtsCancelCallback &     cancel_cb = nullptr,
                                   std::string *                     err       = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace moss_tts
