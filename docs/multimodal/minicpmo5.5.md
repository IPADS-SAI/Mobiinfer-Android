# MiniCPM-o 5.5 Developer Guide

MiniCPM-o 5.5 (`MiniCPMO` in `config.json`, [openbmb/MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5)) is an end-to-end multimodal, speech-to-speech, and full-duplex omnimodal model built on a **Qwen3.5-MoE 35B-A3B** hybrid backbone.

This guide covers:
1. **5-Module Architecture** (Qwen3.5-MoE + 4D Canvas M-RoPE, SigLIP 16x/4x VPM, Whisper-medium APM, 20-layer Llama TTS, CausalHiFT Token2Wav)
2. **One-Command HF -> GGUF Conversion & Hexagon HTP LES MoE Packing** (`Q4_0`, `Q3_K Compact`, `Fast-LES-Q4_0+Q2_K`)
3. **Deployment Directory Layouts** (Host/Server GGUF bundle & Android Hexagon LES bundle)
4. **Simplex CLI (`llama-mtmd-cli`, `llama-omni-cli`) & Full-Duplex (`llama-omni-server`)**
5. **Android `OmniEngine` Integration**

---

## 1. Five-Module Architecture

MiniCPM-o 5.5 decomposes inference across five decoupled GGUF sub-graphs orchestrated by `omni_context` (`tools/omni/omni.h`):

```text
Image / Video Frames ──► [2. SigLIP VPM + Merger (16x / 4x)] ──┐
                                                               ▼
16 kHz Mono PCM ───────► [3. Whisper-medium APM (25 Hz)] ────► [1. Qwen3.5-MoE 35B-A3B + 4D Canvas M-RoPE]
                                                               │
Text / Tool Schema ────────────────────────────────────────────┘
                                                               │  Text tokens + last-layer hidden states (2048-d)
                                                               ▼
                         [4. Semantic Projector (2048->768) + 20L Llama TTS (25 Hz S3 tokens)]
                                                               │  28-token sliding window (25 active + 3 lookahead)
                                                               ▼
                         [5. Token2Wav: Conformer Encoder + CFM DiT + CausalHiFT Vocoder] ──► 24 kHz Mono PCM
```

| # | Module | HF Weight Prefix | GGUF Artifact(s) | Key Specifications |
|---|---|---|---|---|
| **1** | **LLM Backbone** | `llm.*` | `model.gguf` (or `models/*-les.gguf` + `experts/`) | `qwen35moe` **35B-A3B**: 40 trunk layers (`blk.0..39`), `n_embd = 2048`, **30:10 hybrid Gated DeltaNet (GDN)** linear attention (75%) + full attention (25%), 256 routed experts (top-8 active) + 1 shared expert, vocab `248,168`, **4D Canvas M-RoPE** (`n_pos_per_embd = 4`, sections `[11, 11, 10, 0]`). |
| **2** | **Vision (VPM)** | `vpm.*`, `resampler.mlp.*` | `vision/MiniCPM-o-5-vision-F16.gguf` | SigLIP ViT + window-attention `vit_merger` + `DownsampleMLP`. Default **`16x`** (`4x4` patch merge, 64 tokens/slice) or **`4x`** high-res (`2x2` merge, 256 tokens/slice); dynamic slicing (`max_slice_nums <= 9`). |
| **3** | **Audio (APM)** | `apm.*`, `audio_projection_layer.*` | `audio/MiniCPM-o-5-audio-F16.gguf` | 24-layer Whisper-medium encoder (`d_model = 1024`, 16 kHz mono Slaney log-mel) + 2-layer `audio_projector` emitting **25 Hz** embeddings into `2048`-d LLM space. |
| **4** | **Streaming TTS** | `tts.*` | `tts/MiniCPM-o-5-tts-F16.gguf`, `tts/projector.gguf` | 2-layer ReLU + L2-normalized `projector_semantic` (`2048 -> 768 -> 768`) + **20-layer Llama** causal decoder (`d_model = 768`, `emb_text` `[248144, 768]`, `emb_code` / `head_code` `6562` S3 speech codebook at **25 Hz**). |
| **5** | **Token2Wav** | `assets/token2wav_causal_vocoder/` | `token2wav-gguf/{encoder,flow_matching,flow_extra,causal_hift,prompt_cache}.gguf` | UpsampleConformer (`pre_lookahead = 3`, `25 -> 50 Hz`) + 5-step CFM DiT (`192`-d CamPlus speaker embedding) + **CausalHiFT** vocoder (`hift.causal = true`, `conv_pre_look_right = 4`) outputting **24 kHz** float32 PCM. |

### Key Architectural Details

- **4D Canvas M-RoPE (`qwen35moe.rope.section_order = "zyxt"`)**
  Plane 0 holds the monotonic KV cache position (`pos`), which can be shared by spatial tokens in an embedding batch. Planes 1 and 2 hold the spatial coordinates `H` and `W`. Plane 3 holds the temporal coordinate `T`, which stays at the image group's `base` across its spatial tokens. For 1D text, audio, and slot tokens, all four planes use the token's running `pos`. `canvas_pos.text_pos` tracks the logical canvas token cursor.
  High-resolution slices tile a unified `(slice_rows * slice_gh) x (slice_cols * slice_gw)` canvas. The overview thumbnail spans the full canvas via `round(linspace(0, canvas_extent - 1, thumb_dim))`.
- **Hybrid GDN + KV System State Snapshotting**:
  Because 75% of Qwen3.5-MoE trunk layers maintain recurrent Gated DeltaNet state alongside 25% KV-cache layers, `omni_context` captures a full `llama_state` + `OmniCanvasPosState` snapshot immediately after system-prompt and voice-reference prefill (`index = 0`), guaranteeing drift-free session resets and context rollovers.
- **Dynamic TTS Conditioning**:
  For every spoken text token `tid`, the TTS conditioning graph evaluates `emb_text[tid] + L2_norm(linear2(relu(linear1(h_llm))))`. Special, thinking (`<think>...</think>`), and duplex slot boundary tokens are dynamically filtered out via `omni_is_valid_tts_token()` across the full `248,144` text vocabulary.
- **CausalHiFT Low-Latency Streaming**:
  `causal_hift.gguf` folds all PyTorch `weight_norm` parameterizations offline and replaces legacy transposed convolutions (`ConvTranspose1d` in `hifigan2.gguf`) with causal `Conv1d` upsampling (`conv_pre_look_right = 4`) plus harmonic-plus-noise iSTFT synthesis, eliminating non-causal chunk boundary artifacts during real-time streaming.

---

## 2. Conversion & Hexagon LES MoE Packing

### 2.1 Build Host Binaries

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target \
    llama-quantize llama-imatrix llama-mtmd-cli \
    llama-omni-cli llama-omni-server token2wav-example -j$(nproc)
```

*(For CUDA acceleration on Linux servers, add `-DGGML_CUDA=ON`.)*

If you plan to pack externally stored MoE experts (**Hexagon LES**) for Qualcomm Snapdragon NPUs, also build the host-only Hexagon repacker shim on your Linux x86_64 workstation (no Android NDK or Hexagon SDK required):

```bash
cmake --build build --target ggml-base -j$(nproc)
bash tools/moe/build_host_pack.sh . build
ls -lh build/bin/libggml-base.so build/bin/libggml-hexagon.so
```

### 2.2 Convert Token2Wav Checkpoints & Export `prompt_cache.gguf`

Convert `assets/token2wav_causal_vocoder/{flow.pt,hift.pt,config.yaml}` from the Hugging Face checkpoint into F32 GGUF files (`encoder.gguf`, `flow_matching.gguf`, `flow_extra.gguf`, `causal_hift.gguf`, and optional legacy `hifigan2.gguf`):

```bash
python3 tools/omni/convert/convert_token2wav.py \
    --model-dir ./MiniCPM-o-5_5 \
    --output-dir ./MiniCPM-o-5_5-gguf/token2wav-gguf \
    --ref-wav tools/omni/assets/default_ref_audio/default_ref_audio.wav \
    --verify
```

- Passing `--ref-wav` extracts a 3-file voice-cloning prompt bundle (`spk_f32.bin`, `prompt_tokens_i32.bin`, `prompt_mel_btc_f32.bin`) using `campplus.onnx` and `speech_tokenizer_v2_25hz.onnx` from `assets/token2wav_causal_vocoder/`.
- To pre-bake `prompt_cache.gguf` (`mtmd.prompt_cache.version = 2`) for instant cold starts without runtime prompt encoding, run one initialization pass with `T2W_EXPORT_CACHE_DIR` pointing to `token2wav-gguf/`:

```bash
T2W_EXPORT_CACHE_DIR=./MiniCPM-o-5_5-gguf/token2wav-gguf \
    ./build/bin/llama-omni-cli -m ./MiniCPM-o-5_5-gguf/model.gguf --test tools/omni/assets/default_ref_audio/default_ref_audio 0
```

### Sidecar selection and precision comparisons

The C++ Omni runtime automatically prefers the available `encoder-Q8_0.gguf`,
`flow_matching-Q8_0.gguf`, and `flow_extra-Q8_0.gguf` in the bundle's
`token2wav-gguf/` directory, paired with `causal_hift-F16.gguf` when available.
It can also load older bundles with unsuffixed files. Set `OMNI_T2W_PRECISION`
in the runtime process to compare weight sets:

| Value | Encoder and flow matching | Flow extra | Vocoder |
|---|---|---|---|
| `q8_0` | Q8_0 | Q8_0 | F16 CausalHiFT |
| `f16` | F16 | F16 if available, otherwise F32 | F16 CausalHiFT |
| `f32` | F32 (including the original unsuffixed files) | F32 | F32 CausalHiFT |

A forced set must be present for C++ Token2Wav to initialize. Backend fallback
to CPU reuses the selected files. Startup logs show the paths used.

Android video calls and native duplex auto-discovery prefer the compact
`MiniCPM-o-5-vision-Q8_0-pad4320.gguf` and fall back to
`MiniCPM-o-5-vision-F16-pad4320.gguf` when Q8_0 is absent. Set
`OMNI_VISION_PRECISION=q8_0` or `OMNI_VISION_PRECISION=f16` in the runtime
process to select that compact file explicitly. A native caller that passes an
explicit vision path controls its own selection.

The `vision-4x` weights are intended for simplex OCR and VQA. Both projector
variants use `clip.projector_type=minicpmv4_7` and 14-pixel patches. For a 448-pixel
square tile, the compact scale-factor-4 projector uses the intermediate
ViT merger and produces 64 tokens. The scale-factor-2 projector omits that
merger and produces 256 tokens. The GGUF controls the scale. The C++ prefill
path reads the resulting grid and token count from the vision encoder.
For live video, `max_slice_nums=1` limits the frame to the overview tile.

### 2.3 One-Command Full Bundle Conversion (`convert_o55.sh`)

`tools/omni/convert/convert_o55.sh` converts all sub-modules (LLM, Vision `mmproj`, Whisper APM, 20L Llama TTS + Semantic Projector) and stages `token2wav-gguf/` in one command:

```bash
# Standard desktop / server GGUF bundle (e.g. Q4_K_M LLM + F16 multimodal towers)
bash tools/omni/convert/convert_o55.sh \
    ./MiniCPM-o-5_5 \
    ./MiniCPM-o-5_5-gguf \
    --build-dir ./build \
    --quant Q4_K_M \
    --token2wav-dir ./MiniCPM-o-5_5-gguf/token2wav-gguf
```

#### Optional: Exporting the `4x` High-Resolution Vision Projector

By default, `convert_hf_to_gguf.py --mmproj` exports the `16x` DownsampleMLP merger (`MiniCPM-o-5-vision-F16.gguf`, 64 tokens per slice). For dense OCR and fine-grained document grounding (`256` tokens per slice), export a `4x` projector by setting `MINICPMO_DOWNSAMPLE_MODE=4x` (or `"downsample_mode": "4x"` in `preprocessor_config.json`):

```bash
MINICPMO_DOWNSAMPLE_MODE=4x python3 ./convert_hf_to_gguf.py \
    ./MiniCPM-o-5_5 \
    --mmproj \
    --outtype f16 \
    --outfile ./MiniCPM-o-5_5-gguf/vision/MiniCPM-o-5-vision-4x-F16.gguf
```

### 2.4 Hexagon HTP LES MoE Quantization & Packing Tiers

For Snapdragon 8 Elite series Android devices, routed MoE experts (`blk.0..39.ffn_{gate,up,down}_exps.weight`) are stripped from the resident dense GGUF and packed into `O_DIRECT`-aligned Hexagon HTP expert shards with per-expert IEEE CRC32 checksums.

First, calibrate a multi-domain importance matrix (`200 x 512` tokens across English, Chinese, code, math, and tool-call transcripts) on the F16 LLM GGUF (`--keep-f16`):

```bash
./build/bin/llama-imatrix \
    -m ./MiniCPM-o-5_5-gguf/model-f16.gguf \
    -f ./calibration_multidomain.txt \
    -o ./minicpm-o55-imatrix.gguf \
    --output-format gguf --chunks 200 -c 512 -b 512 -ngl 99 -fa on --no-ppl
```

Choose one of the three verified Hexagon HTP tiers below, then pack with `tools/moe/convert_gguf_hexagon.py`:

| Tier | Target Device RAM | Dense Trunk | Routed Experts (`40 x 256`) | Packed Layout | Approx. Full Omni Bundle |
|---|---|---|---|---|---:|
| **`Q4_0`** | 16–24 GB | `Q4_K_M` | `imatrix Q4_0` | `hexagon-tiled-v1` (`1.000x`) | `~26.5 GB` |
| **`Q3_K Compact`** | 12–16 GB (Recommended) | `Q4_K_M` | `imatrix Q3_K` (`--compact-q3k`) | `hexagon-tiled-q3k-compact-v1` (`1.000x`) | `~21.5 GB` |
| **`Fast-LES-Q4_0+Q2_K`** | 8–12 GB | `Q4_0` + `Q6_K` `lm_head` | `imatrix Q2_K` | `hexagon-tiled-v1` (`1.000x`) | `~16.5 GB` |

#### Tier A: `Q3_K Compact` (12–16 GB Daily Driver)

One-command uniform `Q3_K` + LES packing via `convert_o55.sh`:
```bash
bash tools/omni/convert/convert_o55.sh \
    ./MiniCPM-o-5_5 \
    ./MiniCPM-o-5_5-q3k-bundle \
    --build-dir ./build \
    --quant Q3_K \
    --hexagon-les \
    --compact-q3k
```

Or using the imatrix-calibrated layered recipe (`Q4_K_M` dense trunk + `Q3_K` routed experts, preserving dense GDN/attention accuracy at minimal byte overhead):
```bash
./build/bin/llama-quantize \
    --imatrix ./minicpm-o55-imatrix.gguf \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q3_k' \
    ./MiniCPM-o-5_5-gguf/model-f16.gguf \
    ./minicpm-o55-q4km-expq3k.gguf \
    Q4_K_M 32

python3 tools/moe/convert_gguf_hexagon.py \
    --model ./minicpm-o55-q4km-expq3k.gguf \
    --out-dir ./MiniCPM-o-5_5-hexagon-q3k \
    --out-gguf-name minicpm-o55-les-hexagon.gguf \
    --lib-dir ./build/bin \
    --compact-q3k \
    --basename-source
```

#### Tier B: `Q4_0` (16–24 GB High-Precision 4-Bit HTP)

```bash
./build/bin/llama-quantize \
    --imatrix ./minicpm-o55-imatrix.gguf \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q4_0' \
    ./MiniCPM-o-5_5-gguf/model-f16.gguf \
    ./minicpm-o55-q4km-expq40.gguf \
    Q4_K_M 32

python3 tools/moe/convert_gguf_hexagon.py \
    --model ./minicpm-o55-q4km-expq40.gguf \
    --out-dir ./MiniCPM-o-5_5-hexagon-q40 \
    --out-gguf-name minicpm-o55-les-hexagon.gguf \
    --lib-dir ./build/bin \
    --basename-source
```

#### Tier C: `Fast-LES-Q4_0+Q2_K` (8–12 GB Low-Memory Devices)

Keeps all dense attention/GDN/shared-expert projections on Hexagon's fast `Q4_0` HVX path and `output.weight` at `Q6_K` while compressing the 40 routed expert layers to `imatrix Q2_K`:

```bash
./build/bin/llama-quantize \
    --imatrix ./minicpm-o55-imatrix.gguf \
    --output-tensor-type Q6_K \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q2_k' \
    ./MiniCPM-o-5_5-gguf/model-f16.gguf \
    ./minicpm-o55-fastq40-expq2k.gguf \
    Q4_0 32

python3 tools/moe/convert_gguf_hexagon.py \
    --model ./minicpm-o55-fastq40-expq2k.gguf \
    --out-dir ./MiniCPM-o-5_5-hexagon-q2k \
    --out-gguf-name minicpm-o55-les-hexagon.gguf \
    --lib-dir ./build/bin \
    --basename-source
```

---

## 3. Deployment Directory Layout

Both `llama-omni-cli` and `llama-omni-server` auto-discover MiniCPM-o 5.5 sub-models relative to the parent directory of `-m <llm.gguf>`.

### 3.1 Host / Server GGUF Bundle (`MiniCPM-o-5_5-gguf/`)

```text
MiniCPM-o-5_5-gguf/
├── model.gguf                                  # Qwen3.5-MoE 35B-A3B (F16 / Q4_K_M / Q4_0 / Q3_K)
├── vision/
│   ├── MiniCPM-o-5-vision-F16.gguf             # Default 16x VPM + merger (auto-discovered)
│   └── MiniCPM-o-5-vision-4x-F16.gguf          # Optional 4x high-res VPM (select via --mmproj / --vision)
├── audio/
│   └── MiniCPM-o-5-audio-F16.gguf              # Whisper-medium APM + audio_projector
├── tts/
│   ├── MiniCPM-o-5-tts-F16.gguf                # 20-layer Llama TTS + emb_text/emb_code/head_code
│   └── projector.gguf                          # F32 2-layer semantic projector (2048 -> 768)
└── token2wav-gguf/
    ├── encoder.gguf                            # UpsampleConformer flow encoder (F32)
    ├── flow_matching.gguf                      # CFM DiT estimator (F32)
    ├── flow_extra.gguf                         # Input embedding + speaker affine + encoder_proj (F32)
    ├── causal_hift.gguf                        # Primary CausalHiFT vocoder (preferred over hifigan2.gguf)
    └── prompt_cache.gguf                       # Pre-baked reference voice cache (version 2)
```

### 3.2 Android / Hexagon HTP LES Bundle (Crown HQ3 / HQ4)

The Crown catalog bundles use the same layout under their respective model directories. This example shows HQ3.

```text
minicpm-o-5_5-iq3-nl-g16/
├── models/
│   ├── dspark-MiniCPM-o-5_5-IQ4_NL.gguf    # Optional draft
│   └── minicpm-o55-les-hexagon.gguf            # Stripped dense base GGUF (resident on HTP0)
├── experts/
│   ├── layer_000.bin ... layer_039.bin         # 40 Hexagon-packed expert shards (O_DIRECT aligned)
│   └── manifest.json                           # Layout metadata, SHA-256 & per-expert IEEE CRC32
├── vision/
│   └── MiniCPM-o-5-vision-F16-pad4320.gguf
├── audio/
│   └── MiniCPM-o-5-audio-Q8_0.gguf
├── tts/
│   ├── MiniCPM-o-5-tts-Q8_0.gguf
│   └── projector.gguf
├── token2wav-gguf/
│   ├── encoder-Q8_0.gguf
│   ├── flow_matching-Q8_0.gguf
│   ├── flow_extra-Q8_0.gguf
│   ├── causal_hift.gguf
│   └── prompt_cache-nt3.gguf
└── SHA256SUMS                                  # Download integrity manifest
```

---

## 4. Simplex CLI & Full-Duplex Server Usage

### 4.1 Simplex Vision-Language (`llama-mtmd-cli`)

Use `llama-mtmd-cli` for text + image/video VLM inference with either the `16x` or `4x` vision projector:

```bash
# Single-turn image QA with default 16x vision projector
./build/bin/llama-mtmd-cli \
    -m ./MiniCPM-o-5_5-gguf/model.gguf \
    --mmproj ./MiniCPM-o-5_5-gguf/vision/MiniCPM-o-5-vision-F16.gguf \
    -c 8192 -ngl 99 --jinja \
    --image ./example.jpg \
    -p "Describe everything visible in this image."

# High-resolution OCR / document reading with 4x vision projector (explicitly control thinking via --chat-template-kwargs)
./build/bin/llama-mtmd-cli \
    -m ./MiniCPM-o-5_5-gguf/model.gguf \
    --mmproj ./MiniCPM-o-5_5-gguf/vision/MiniCPM-o-5-vision-4x-F16.gguf \
    -c 8192 -ngl 99 --jinja \
    --chat-template-kwargs '{"enable_thinking": false}' \
    --image ./document.png \
    -p "Transcribe all text and tables in markdown."
```

### 4.2 Simplex Speech & Omnimodal Inference (`llama-omni-cli`)

`llama-omni-cli` loads the full 5-module pipeline (`LLM + VPM + APM + TTS + Token2Wav`) from `-m`:

```bash
# Interactive or scripted audio-to-speech mode with custom reference voice
./build/bin/llama-omni-cli \
    -m ./MiniCPM-o-5_5-gguf/model.gguf \
    --ref-audio ./ref_voice.wav \
    -c 8192 -ngl 99

# Omnimodal (audio + image frames) multi-chunk test sequence (0000.{wav,jpg} .. 0004.{wav,jpg})
./build/bin/llama-omni-cli \
    -m ./MiniCPM-o-5_5-gguf/model.gguf \
    --omni \
    --vision-batch-encode \
    --test ./test_chunks/clip_ 5

# Text-only response (disable TTS & Token2Wav synthesis)
./build/bin/llama-omni-cli \
    -m ./MiniCPM-o-5_5-gguf/model.gguf \
    --no-tts
```

### 4.3 Full-Duplex Streaming (`llama-omni-server`)

#### MiniCPM-o 5.5 Duplex Slot Protocol

When `omni_init` detects MiniCPM-o 5.5's six duplex slot boundary tokens in the LLM vocabulary, it automatically enables:
1. **Duplex Slot Protocol (`duplex_slot_protocol = 1`)**: Each streaming time-slice (typically 1 second of 16 kHz audio + optional video frame) is framed into structured modality slots in a single fused prefill batch:
   ```text
   <unit><user_video_slot><image>...</image></user_video_slot><user_audio_slot>[APM 25Hz embeds]</user_audio_slot><ai_spoken_slot>
   ```
   All slot boundary tokens are masked to `-inf` during token sampling, and speaking turns are closed cleanly with `</ai_spoken_slot>`. Furthermore, Whisper APM enables a `< 5s` streaming mel floor (`audition_set_streaming_mel_floor`) to stabilize short 1-second duplex audio chunks.
2. **Binary Listen/Speak Decision (`ls_decision_mode = "binary"`, `ls_speak_threshold = 0.3`)**: At step 0 of each unit decode, `omni_binary_listen_speak_decide()` computes the 2-way softmax probability between `<|speak|>` and `<|listen|>`:
   $$P(\text{speak}) = \frac{1}{1 + \exp(\text{logit}_{\text{listen}} - \text{logit}_{\text{speak}})}$$
   If $P(\text{speak}) \ge 0.3$ (or if the assistant is mid-turn locked and not interrupted by user barge-in), the model emits `<|speak|>` and streams text + 24 kHz TTS audio; otherwise it emits `<|listen|>` and waits for the next unit.

The FDB v3 parser and state machine are available as C++ components. Server-side tool-call and tool-result routing still needs integration.

#### Start `llama-omni-server`

```bash
./build/bin/llama-omni-server \
    -m ./MiniCPM-o-5_5-gguf/model.gguf \
    --host 127.0.0.1 \
    --port 8080 \
    -c 8192 \
    -ngl 99
```

Verify server readiness:
```bash
curl -s http://127.0.0.1:8080/health
# {"engine":"comni","status":"ok"}
```

#### WebSocket Full-Duplex Protocol (`ws://127.0.0.1:8080/backend`)

1. **`session.init` (Client -> Server)** — initialize a `full_duplex` session with binary listen/speak decisions:
   ```json
   {
     "type": "session.init",
     "mode": "full_duplex",
     "use_tts": true,
     "ls_decision_mode": "binary",
     "ls_speak_threshold": 0.3,
     "duplex_slot_protocol": 1,
     "config": {
       "force_listen_count": 3,
       "max_new_speak_tokens_per_chunk": 26,
       "tts_temperature": 0.8
     }
   }
   ```
   The server replies with `{"type": "session.created", "session_id": "...", "mode": "full_duplex", "metrics": {...}}`.

2. **`input.append` (Client -> Server)** — stream 1-second units of base64-encoded 16 kHz mono `float32` PCM (`audio`) and optional base64 JPEG frames (`video_frames`):
   ```json
   {
     "type": "input.append",
     "audio": "<base64_16khz_mono_float32_pcm>",
     "video_frames": ["<base64_jpeg_frame>"],
     "max_slice_nums": 1,
     "force_listen": false
   }
   ```

3. **Downstream Events (Server -> Client)**:
   - **Listening step**: `{"type": "response.output.delta", "kind": "listen", "session_id": "...", "response_id": "..."}`
   - **Speaking step**:
     - `{"type": "response.output.delta", "kind": "text", "text": "..."}` (stream-sanitized UTF-8 text)
     - `{"type": "response.output.delta", "kind": "audio", "audio": "<base64_24khz_mono_float32_pcm>"}` (real-time 24 kHz CausalHiFT chunks)
     - `{"type": "response.done", "full_text": "...", "reason": "turn_end", "metrics": {...}}`

#### Legacy HTTP + SSE Endpoints

For HTTP-only orchestration, use the default voice reference. To provide custom reference audio, upload it through the `/backend` WebSocket.
- `POST /v1/stream/omni_init` — accepts `{"media_type": 2, "use_tts": true, "duplex_mode": true, "ls_decision_mode": "binary", "ls_speak_threshold": 0.3, "duplex_slot_protocol": 1, "system_prompt": "..."}`
- `POST /v1/stream/prefill` — accepts `{"audio_path_prefix": "/path/to/chunk_0.wav", "img_path_prefix": "/path/to/chunk_0.jpg", "text": "", "cnt": 1, "max_slice_nums": 1}`
- `POST /v1/stream/decode` — streams Server-Sent Events (`text/event-stream`) with `{"content": "...", "is_listen": bool, "end_of_turn": bool, "stop": bool}` followed by `data: [DONE]`
- `POST /v1/stream/update_session_config` — live-updates `ls_decision_mode`, `ls_speak_threshold`, or `duplex_slot_protocol`

---

## 5. Android `OmniEngine` Integration

Android uses `com.mobiinfer.demo.OmniEngine`, backed by `app/src/main/cpp/minicpmo_jni.cpp`.

On a fresh v0.5.16 install, open **Model Management → Duplex**, select **Crown HQ3** or **Crown HQ4**, and tap **Download**. Tap **Call** for live duplex audio and video or **Hold-to-talk** to open the turn-based voice screen. The Android build uses AGP 9.1.1 and the Gradle 9.3.1 wrapper. Allow microphone access, choose **Transcribe** or **Voice reply**, then hold the record button while speaking and release it to submit. Transcribe displays the text in the spoken language. Voice reply displays the answer and plays synthesized speech. Each recording starts a new turn in a turn-based voice session. Stop any exposed Local API session before opening the voice screen.

The voice screen opens in Transcribe mode and loads the audio encoder and language model. When you submit a recording in Voice reply mode, the app first releases the transcription engine, then starts the reply engine with the bundle's TTS components and Token2Wav prompt cache. Repeated turns in the same mode reuse the engine. Audio processing stays on the phone. Temporary recordings and generated WAV files are removed when the voice session closes.

Omni starts the reply engine on three parallel lanes by default when the
target and draft use HTP0, the audio encoder and Token2Mel use Vulkan, and
TTS and HiFT use the CPU. With a compatible prompt cache, the CPU lane
loads HiFT while the Vulkan lane prepares Token2Mel. Omni retries through
the standard Token2Wav loader if split loading fails. Set
`OMNI_PARALLEL_INIT=0` to select serial startup.

For C++ GGUF duplex speech, `OMNI_T2W_FIRST_CHUNK_TOKENS` sets the size of the first two non-final windows in each speaking turn, including three lookahead tokens. The default is 28 (25 + 3). Values outside 16–28 also select 28. Later streaming windows always use 28. With a setting of 16, the first two windows each advance by 13 tokens. The second needs one more token after a full 25-token packet. The final window uses the full graph to drain the remaining audio.

Set `OMNI_T2W_NT=2` to opt into the two-step ODE profile with a matching `token2wav-gguf/prompt_cache-nt2.gguf`. If the two-step cache is unavailable or fails validation, the engine tries `prompt_cache-nt3.gguf` and then `prompt_cache.gguf` before the other installed defaults. `OMNI_T2W_PROMPT_CACHE` takes precedence for explicit profile and voice selections.


### 5.1 Architecture & Hardware Isolation on Snapdragon

- **Strict JNI Separation**: `OmniEngine` (`minicpmo_jni.cpp`) is isolated from `LlamaEngine` (text/VLM) and `TtsEngine` (VoxCPM2) so existing engine lifecycles and JNI signatures remain untouched.
- **Accelerator Partitioning**:
  - **Qwen3.5-MoE 35B-A3B (`models/minicpm-o55-les-hexagon.gguf` + `experts/`)** runs on the **Qualcomm Hexagon NPU (`HTP0`)** with elastic `O_DIRECT` LES expert streaming and per-expert CRC32 verification.
  - **SigLIP VPM and Whisper APM** automatically skip `HTP*` devices and execute on mobile Vulkan GPU / ARM CPU.
  - **20L Llama TTS and the CausalHiFT vocoder** normally run on ARM CPU. JNI requests Vulkan for Token2Mel, which can fall back to CPU.
- **Catalog Entries (`ModelInfo.kt`)**:
  - `minicpm-o-5_5-iq3-nl-g16` — *Crown HQ3 (IQ3_NL_G16, NPU)* (~26.8 GB)
  - `minicpm-o-5_5-iq4-nl` — *Crown HQ4 (IQ4_NL, NPU)* (~30.8 GB)
  - `minicpm-o-5_5-q3k` — *MiniCPM-o 5.5 35B-A3B (Q3_K Compact, NPU)* (`~21.5 GB`)
  - `minicpm-o-5_5-q40` — *MiniCPM-o 5.5 35B-A3B (Q4_0, NPU)* (`~26.5 GB`)

Place Crown HQ3 in `<app_files_dir>/models/minicpm-o-5_5-iq3-nl-g16/` or Crown HQ4 in `<app_files_dir>/models/minicpm-o-5_5-iq4-nl/` (Section 3.2).

#### Full-duplex runtime settings

- `OMNI_KV_TYPE=f16` or `q8_0` overrides the standalone Hexagon duplex target’s KV precision. Short Q8_0 contexts reserve resident KV by default. An explicit paging configuration takes precedence.
- `LLAMA_MOE_LIVE_UNION_INDEXED=1` enables indexed live-union MoE admission by default. Set it to `0` to use the scanning path.
- `GGML_VK_PIPELINE_CACHE_DIR` sets the Vulkan pipeline cache directory. `GGML_VK_PIPELINE_CACHE_BUILD` adds a build identifier to its key. Android supplies both at startup.

##### CPU budgets

By default, Android schedules full-duplex TTS and CausalHiFT threads across the allowed CPUs. With `OMNI_DUPLEX_CPU_AFFINITY=1`, Omni reads the calling thread's allowed CPU mask and each allowed CPU's `cpufreq/cpuinfo_max_freq` from sysfs. With at least six usable CPUs and complete frequency data, it gives CPU TTS decode and batch work and the CPU CausalHiFT vocoder separate ggml pools. Each pool assigns one thread per selected CPU, including the graph caller. It leaves both fastest cores free when they form a two-core prime tier. Otherwise, it leaves one core at each end of the frequency ranking free. Both pools stay on the fastest remaining tier when it can supply at least one core per stage. FastRPC and Android audio, UI, and camera threads remain under their existing scheduling policies.

On a 2+6 Oryon topology, each pool gets three performance cores and both prime cores stay available. A 1+5+2 topology gives TTS three and the vocoder two performance cores. With only three performance cores available, TTS gets two and the vocoder one. Equal-frequency CPUs are ordered by descending CPU ID. Set the following environment variables before creating the Omni context.

| Variable | Values and effect |
| --- | --- |
| `OMNI_DUPLEX_CPU_AFFINITY` | Disabled by default. Set `1`, `true`, `on`, or `yes` to opt in on Android. `force` also enables it on Linux hosts, lowers the minimum to four usable CPUs, and treats unavailable frequency data as a uniform topology. Values are case-insensitive. |
| `OMNI_DUPLEX_VIDEO_SPEECH_BUDGET` | Default `0`. Set `1` before context creation to enable topology-based affinity in full-duplex video sessions with CPU TTS and CPU vocoder, capping each pool at two threads (including callers). The TTS pool honors `OMNI_TTS_POLL` (`1` by default on Android duplex, `0` elsewhere), while the CPU vocoder pool keeps polling disabled (`poll=0`). This enables affinity even when `OMNI_DUPLEX_CPU_AFFINITY` is unset or disabled; `force` retains its host-testing behavior. Lower explicit pool limits are preserved. |
| Android properties | `adb shell setprop debug.mobiinfer.omni_video_speech_budget 1` sets `OMNI_DUPLEX_VIDEO_SPEECH_BUDGET`, and `debug.mobiinfer.omni_tts_gpu_layers <n>` sets the existing `OMNI_TTS_N_GPU_LAYERS` (TTS-LLaMA backbone layers on Adreno Vulkan0, CPU if Vulkan0 is absent). Both are read at `nativeInit`; an explicit environment value wins. Unset leaves today's CPU defaults. |
| `OMNI_DUPLEX_TTS_THREADS` | Maximum threads for the TTS pool. Accepts a decimal integer from 1 to 512, with a default of 3. |
| `OMNI_DUPLEX_VOCODER_THREADS` | Maximum threads for the CPU vocoder pool. Accepts a decimal integer from 1 to 512, with a default of 3. |

Thread limits are capped by the available cores after reserving headroom and keeping at least one core per stage. Invalid limits use the defaults. CPU Token2Mel and an uncoordinated vocoder still use `TOKEN2WAV_THREADS`. Simplex sessions and sessions with an explicit NUMA strategy use the existing settings. The standard opt-in requires Android and at least six usable CPUs.

The video speech budget is selected at context initialization (`media_type=2`); voice-only contexts retain their existing settings, including when later upgraded to video without recreating the context. On a 2+6 topology it assigns TTS CPUs 5/4 and vocoder CPUs 3/2, leaving four CPUs outside those pools. These masks separate the two speech stages, but do not reserve cores against VPM/APM, Token2Mel, or other process threads. Consequently, four speech workers is not a guarantee of eight total runnable threads. Unknown frequency data, a restricted mask, unsupported platforms, or explicit NUMA settings retain the existing scheduling path; a pool allocation failure uses the existing CPU backend fallback. The initialization log reports the planned thread counts (zero means existing settings), and pool logs confirm attachment. Disable the flag and recreate the context to revert. Validate token parity and end-to-end latency on the target device before enabling it in a deployment.

### 5.2 Kotlin Simplex & Full-Duplex Usage Example

`OmniEngine` accepts **16 kHz** mono `FloatArray` PCM (`OmniEngine.INPUT_SAMPLE_RATE = 16000`) plus JPEG/PNG `ByteArray` frames, and streams **24 kHz** mono `FloatArray` PCM (`OmniEngine.OUTPUT_SAMPLE_RATE = 24000`) to `AudioChunkListener`:

```kotlin
import com.mobiinfer.demo.AudioChunkListener
import com.mobiinfer.demo.ModelInfo
import com.mobiinfer.demo.OmniEngine
import com.mobiinfer.demo.RuntimeBackend
import java.io.File

fun runOmniDuplexSession(modelsRoot: File, micChunks16k: Sequence<Pair<FloatArray, ByteArray?>>) {
    val modelInfo = ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON)
        ?: error("MiniCPM-o 5.5 model catalog entry not available on this backend")
    val modelDir = File(modelsRoot, modelInfo.effectiveDirName)

    OmniEngine().use { engine ->
        // 1. Register streaming 24 kHz PCM listener (invoked from native Token2Wav thread)
        engine.setAudioChunkListener(AudioChunkListener { samples, sampleRate, isFinal, _ ->
            // Write float32 PCM [-1.0f, 1.0f] at 24000 Hz to AudioTrack (ENCODING_PCM_FLOAT)
            playPcmFloat24k(samples, sampleRate, isFinal)
        })

        // 2. Initialize all 5 modules (Hexagon LES enabled automatically via modelInfo.expertsDirectory)
        val ok = engine.init(
            modelDir = modelDir,
            model = modelInfo,
            useTts = true,
            duplexMode = true,
            nCtx = 8192,
            nThreads = 4,
        )
        check(ok) { "OmniEngine.init failed" }

        // 3. Prefill system prompt & optional reference voice WAV (unit index 0)
        check(
            engine.initSystemPrompt(
                systemPrompt = "You are a concise, real-time multimodal assistant.",
                refAudioPath = "", // empty uses pre-baked token2wav-gguf/prompt_cache.gguf
            )
        )

        // 4. Full-duplex 1-second unit loop: prefillUnit -> decodeUnit
        micChunks16k.forEachIndexed { idx, (pcm16k, jpegBytes) ->
            val prefillOk = engine.prefillUnit(
                audioPcm16k = pcm16k,      // 16 kHz mono float32 [-1.0, 1.0]
                imageBytes = jpegBytes,    // optional JPEG or PNG frame bytes
                text = "",
                unitIndex = idx + 1,
                isEnd = false,
            )
            if (!prefillOk) return@forEachIndexed

            val unit = engine.decodeUnit(maxTokens = 256)
            if (!unit.ok) return@forEachIndexed

            if (unit.isListen) {
                // Model chose <|listen|> — keep capturing user audio/video
            } else {
                // Model chose <|speak|> — unit.text holds spoken/tool text;
                // 24 kHz audio chunks stream asynchronously via AudioChunkListener
                onAssistantTextDelta(unit.text, unit.endOfTurn)
            }
        }

        // 5. Reset KV + hybrid GDN state back to the post-system-prompt snapshot for a new conversation
        engine.reset()
    }
}
```
