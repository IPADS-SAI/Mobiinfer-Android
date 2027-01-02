# MOSS-TTS GGUF Converters & Reference Exporter

Offline conversion, verification, and PyTorch-to-GGUF numerical reference tools
for the **MOSS-TTS** family (`MOSS-TTS-Local-Transformer-v1.5`, `MOSS-TTS-Nano`)
and **MOSS-Audio-Tokenizer** family (`MOSS-Audio-Tokenizer-v2`,
`MOSS-Audio-Tokenizer-Nano`).

Both GGUF converters operate with **pure Python + NumPy + in-repo `gguf-py`**
(zero `torch` or `safetensors` runtime dependency) and stream weights
tensor-by-tensor with bounded memory.

## 1. Convert MOSS-TTS Backbone & Local Depth Transformer

```bash
# Dry-run inspection (verifies tied weights, local_text_lm_head independence, and guards)
python3 tools/omni/moss_tts/convert_moss_tts_to_gguf.py \
  --model-dir /path/to/MOSS-TTS-Local-Transformer-v1.5 \
  --dry-run

# Convert v1.5 (Qwen3-4B Global + 1L Local Depth + 12 RVQ) or Nano (12L GPT-2 + 1L Depth + 16 RVQ)
python3 tools/omni/moss_tts/convert_moss_tts_to_gguf.py \
  --model-dir /path/to/MOSS-TTS-Local-Transformer-v1.5 \
  --output /tmp/moss-tts-v1.5-f16.gguf \
  --outtype f16

# Verify exported GGUF metadata, tensor layout, and lossless local_text_lm_head parity
python3 tools/omni/moss_tts/convert_moss_tts_to_gguf.py \
  --verify-only /tmp/moss-tts-v1.5-f16.gguf \
  --model-dir /path/to/MOSS-TTS-Local-Transformer-v1.5
```

### Key Guarantees
- **Byte-level tied-weight deduplication**: compares `text_lm_head.weight`
  against `transformer.embed_tokens.weight` (or `transformer.wte.weight`) and
  each `audio_lm_heads.{i}.weight` against `audio_embeddings.{i}.weight`
  byte-for-byte before dropping redundant tied heads (`moss_tts.tied.*`). Any
  head that differs from its embedding is retained automatically without silent
  precision loss.
- **Independent `local_text_lm_head` preservation**: `local_text_lm_head.weight`
  (`[2, hidden_size]`) is independently fine-tuned and differs from the
  corresponding slice of `embed_tokens`. It is always exported verbatim and
  losslessly as `moss_tts.local_text_lm_head.weight` and listed in
  `moss_tts.quant_guard.no_quant_tensors`.
- **Hexagon / ggml guards**: norm and bias tensors are stored as `F32`;
  `moss_tts.quant_guard.local_kv_must_be_f16` flags `local.head_dim % 32 != 0`
  (e.g., `head_dim=80` on v1.5).

## 2. Convert MOSS-Audio-Tokenizer (v2 / Nano)

```bash
# Split into separate Encoder and Decoder GGUFs (12-codebook prefix for v1.5)
python3 tools/omni/moss_tts/convert_moss_audio_codec_to_gguf.py \
  --model-dir /path/to/MOSS-Audio-Tokenizer-v2 \
  --split both \
  --output-dir /tmp/moss-audio-v2 \
  --outtype f16 \
  --num-quantizers 12

# Export a unified single GGUF (all codebooks in config.json)
python3 tools/omni/moss_tts/convert_moss_audio_codec_to_gguf.py \
  --model-dir /path/to/MOSS-Audio-Tokenizer-Nano \
  --split unified \
  --output /tmp/moss-audio-nano-f16.gguf \
  --outtype f16

# Verify exported GGUF
python3 tools/omni/moss_tts/convert_moss_audio_codec_to_gguf.py \
  --verify-only /tmp/moss-audio-v2/MOSS-Audio-Tokenizer-v2-decoder-f16.gguf
```

### Key Guarantees
- **`weight_norm` folding**: merges both PyTorch 2.x
  (`parametrizations.weight.original0/original1`) and legacy
  (`weight_g`/`weight_v`) pairs in float64 precision and verifies channel norms.
- **Per-block sliding context windows**: accounts for stereo channel
  interleaving (`internal_sample_rate = sample_rate * num_channels`, e.g.
  `48000 * 2 = 96000 Hz`) and per-module `context_duration`, yielding exact
  per-block windows (v2 encoder `[400, 400, 400, 400, 250, 125]`, decoder
  `[125, 250, 400, 400, 400, 400]`).
- **Built-in alignment & quantization safety guards**:
  - `dim=240` audio patch projections (`ne[0] % 32 != 0` and final 240-dim PCM
    patch output projection) are forced to `F16`/`F32` (never `BF16` or
    low-bit quantized) and recorded in `moss_audio.quant_guard.no_quant_tensors`.
  - Non-256-aligned layers (`ne[0] ∈ {384, 640}`) are recorded in
    `moss_audio.quant_guard.no_kquant_tensors` (forbidding `Q4_K`/`Q6_K`).
  - All `quantizer.*` codebooks, folded projections, biases, norms, and
    layer scales are forced to `F32`.

## 3. Export Golden Numerical Reference Bundle

```bash
# Offline synthetic mini reference (no external weights)
python3 tools/omni/moss_tts/export_moss_tts_ref.py \
  --synthetic \
  --output-dir /tmp/moss-tts-ref-mini \
  --num-frames 2 \
  --write-wav

# Real local checkpoint reference
python3 tools/omni/moss_tts/export_moss_tts_ref.py \
  --tts-model-dir /path/to/MOSS-TTS-Local-Transformer-v1.5 \
  --codec-model-dir /path/to/MOSS-Audio-Tokenizer-v2 \
  --output-dir /tmp/moss-tts-ref-v15 \
  --text "Hello world." \
  --language en \
  --num-frames 4

# Validate an exported bundle (pure NumPy, no PyTorch required)
python3 tools/omni/moss_tts/export_moss_tts_ref.py --validate /tmp/moss-tts-ref-mini
```

## 4. Command-Line Synthesis (`llama-moss-tts-cli`)

```bash
# Build runtime, CLI, and offline tests
cmake --build build --target moss-tts-runtime llama-moss-tts-cli test-moss-tts-forward

# Basic 48 kHz stereo TTS synthesis (supports [pause Xs])
./build/bin/llama-moss-tts-cli \
  -m /tmp/moss-tts-v1.5-f16.gguf \
  -d /tmp/moss-audio-v2/MOSS-Audio-Tokenizer-v2-decoder-f16.gguf \
  -t "Hello world [pause 0.5s] from MOSS-TTS." \
  -l en \
  -j 8 \
  --stream \
  -o /tmp/output.wav

# Voice cloning with a reference WAV
./build/bin/llama-moss-tts-cli \
  -m /tmp/moss-tts-v1.5-f16.gguf \
  -d /tmp/moss-audio-v2/MOSS-Audio-Tokenizer-v2-decoder-f16.gguf \
  -e /tmp/moss-audio-v2/MOSS-Audio-Tokenizer-v2-encoder-f16.gguf \
  -r /tmp/reference.wav \
  -t "Voice cloning test." \
  -l en \
  -o /tmp/cloned.wav
```

## 5. Offline Unit Tests & Real-Checkpoint Parity

```bash
# Python converter & exporter unit tests
python3 -B -m unittest discover -s tools/omni/moss_tts -p 'test_*.py' -v

# C++ offline zero-weight L0/ASan suite (Qwen3 skip-lm_head, Local Depth, runtime, adversarial guards)
ctest --test-dir build -R "^(test-moss-audio-codec|test-moss-tts-forward)$" --output-on-failure

# Real-checkpoint 13-step logits and prompt-tokenization parity check
./build/bin/test-moss-tts-forward \
  --tts-gguf /tmp/moss-tts-v1.5-f16.gguf \
  --ref-npz /tmp/moss-tts-ref-v15/ref_data.npz \
  --threads 8 \
  --local-kv f16
```
