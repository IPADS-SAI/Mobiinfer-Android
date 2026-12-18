# `tools/draft_align` — Accelerated Draft Quant-Drift Alignment Toolkit

Self-contained toolkit for aligning speculative decoding draft models to a quantized target GGUF (`Q2_K`, `Q3_K_COMPACT`, `GSQ-RCO-Q3_K`, `Q4_0`, `Q4_K_M`, etc.) via on-policy rollouts, bit-exact hidden-state / top-K logit dumping, and fused `Q4_0`/`Q8_0` STE quantization-aware training (QAT).

- **Shared across DFlash2 & DSpark**: `dump_dflash_data_fast.cpp`, `build_dump_tool.sh`, `rollout_and_dump_fast.py`, and `triton_q4_0.py`.
- **DFlash2-specific trainer**: `dflash2_fast_pt.py` and `train_dflash2_fast.py` (Qwen4 5-layer GQA + shortlist selector).

See the full methodology, loss formulations, and model-specific recipes (including MiniCPM5 `DSpark` `conf_proj` quantization rules) in [`docs/draft-quant-drift-alignment-guide.md`](../../docs/draft-quant-drift-alignment-guide.md).

---

## Directory Layout

| File | Purpose |
|---|---|
| `dump_dflash_data_fast.cpp` | Fast C++17 / OpenMP hidden-state (`htap`) + top-K target logit dumper linked directly against `libllama` |
| `build_dump_tool.sh` | Builds `dump_dflash_data_fast` against any existing CMake build directory of this repository |
| `rollout_and_dump_fast.py` | Multi-GPU Stage 1 (on-policy greedy `llama-server` rollouts) + Stage 2 (parallel `dump_dflash_data_fast`) |
| `triton_q4_0.py` | Bit-exact fused Triton GGML `Q4_0` / `Q8_0` fake-quantization & STE helpers (with pure-PyTorch fallback) |
| `dflash2_fast_pt.py` | Accelerated PyTorch DFlash2 model (split-KV shared-context GQA, `torch.compile`, cached QAT, GGUF export) |
| `train_dflash2_fast.py` | Single-GPU / multi-GPU DDP shortlist-aware DFlash2 alignment trainer (KL + CE + D-PACE + EAL + margin + QAT) |
| `test_draft_align_cli.py` | Offline unit & CLI test suite (requires only Python 3; runs extra QAT parity checks when PyTorch/Triton are present) |

---

## Prerequisites

- **C++ build** of this repository (`llama`, `llama-cli`, `llama-server`, `llama-quantize`), e.g. with CUDA (`-DGGML_CUDA=ON`) or CPU:
  ```sh
  cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
  cmake --build build-cuda --target llama llama-cli llama-server llama-quantize -j$(nproc)
  ```
- **Python 3.10+**:
  ```sh
  pip install torch triton numpy requests
  pip install -e ./gguf-py
  ```
  *(Triton is optional on CPU-only test hosts; `triton_q4_0.py` automatically falls back to bit-exact PyTorch reference kernels.)*

---

## Quickstart

### 1. Build `dump_dflash_data_fast`

```sh
tools/draft_align/build_dump_tool.sh . build-cuda
# Output: build-cuda/bin/dump_dflash_data_fast
```

### 2. Prepare Prompt Shards

Place one or more `.jsonl` (or `.meta.json`) files in a prompt directory (e.g. `./prompts/`). Each `.jsonl` line contains:

```json
{"id": "code_0001", "split": "train", "bucket": "code", "prompt": "Write a lock-free ring buffer in C++17."}
```

Keep held-out evaluation prompts strictly marked `"split": "val"` (never included in training updates).

### 3. On-Policy Rollout + Hidden-State / Top-K Logit Dump

```sh
python3 tools/draft_align/rollout_and_dump_fast.py \
    --tgt-model /path/to/Target-Quantized.gguf \
    --src-prompt-dir ./prompts \
    --out-dir ./rollout_data \
    --llama-server build-cuda/bin/llama-server \
    --dump-bin build-cuda/bin/dump_dflash_data_fast \
    --draft-gguf /path/to/Base-Draft-Q4_0.gguf \
    --spec-type draft-dflash \
    --layers 20,24,28,32,36 \
    --gpus 0,1,2,3
```

### 4. Fast `Q4_0` STE QAT Alignment Training

Single GPU:
```sh
python3 tools/draft_align/train_dflash2_fast.py \
    --init-f16 /path/to/Draft-Base-F16.gguf \
    --target-gguf /path/to/Target-Quantized.gguf \
    --base-data-dir ./rollout_data \
    --sl-ids-npy /path/to/shortlist_ids.npy \
    --sl-out-f32-npy /path/to/shortlist_head_f32.npy \
    --out-f16 ./runs/draft_aligned_f16.gguf \
    --out-head-npy ./runs/draft_aligned_head.npy \
    --qat-trunk --qat-sel-mode q4_0 --train-head --qat-head --eval-qat \
    --epochs 3
```

Multi-GPU DDP (exact effective batch size preserved automatically):
```sh
torchrun --nproc_per_node=4 tools/draft_align/train_dflash2_fast.py \
    --init-f16 /path/to/Draft-Base-F16.gguf \
    --target-gguf /path/to/Target-Quantized.gguf \
    --base-data-dir ./rollout_data \
    --sl-ids-npy /path/to/shortlist_ids.npy \
    --sl-out-f32-npy /path/to/shortlist_head_f32.npy \
    --out-f16 ./runs/draft_aligned_f16.gguf \
    --out-head-npy ./runs/draft_aligned_head.npy \
    --qat-trunk --qat-sel-mode q4_0 --train-head --qat-head --eval-qat \
    --epochs 3
```

### 5. Offline Verification Tests

```sh
python3 -m unittest -v tools/draft_align/test_draft_align_cli.py
```
