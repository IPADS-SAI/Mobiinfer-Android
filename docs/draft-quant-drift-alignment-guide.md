# Draft Model Quantization-Drift Alignment Guide (DFlash2 & DSpark)

This guide explains why speculative decoding draft models trained against BF16/FP16 checkpoints lose acceptance rate when paired with quantized on-device target models (`Q2_K`, `Q3_K_COMPACT`, `GSQ-RCO-Q3_K`, `Q4_0`, `Q4_K_M`), and provides a complete, reproducible workflow and accelerated toolkit ([`tools/draft_align/`](../tools/draft_align/)) to recover — and often exceed — BF16 draft acceptance in **~10–15 minutes on 4× A100** (or **~1–2 hours on a single GPU**).

---

## 1. Why Quant-Drift Alignment Matters

In speculative decoding (`--spec-type draft-dflash` and `--spec-type draft-dspark`), the draft model consumes tapped intermediate hidden states (`htap`) from the target model and predicts the next $B - 1$ tokens that the quantized target verifier will accept.

When the target model is quantized for mobile deployment (for example, 35B MoE routed experts in `Q2_K` / `Q3_K_COMPACT` / `GSQ-RCO-Q3_K` / `Q4_0`), **two systematic distribution shifts occur simultaneously**:

1. **Hidden-state & logit drift on the target side**: Low-bit quantization shifts the scale, direction, and argmax boundaries of both tapped hidden states and final verifier logits. A BF16-trained draft commonly drops **15%–30% in mean accepted tokens per step** (e.g., losing `0.4–1.0` accepted tokens on `Q2_K`/`Q3_K` targets) even though both models remain individually strong.
2. **Draft-side quantization error**: On mobile NPUs (such as Snapdragon Hexagon HTP), the draft model itself is quantized to `Q4_0` (or selective `Q8_0`/`Q4_0`) so each draft forward pass stays fast (`~6–12 ms`) and fits in `~200–450 MiB`. Naive post-training quantization (PTQ) of a draft model introduces additional argmax flips in the selector and shortlist LM head.

### Core Principle: On-Policy Verifier-Matched Alignment + STE QAT

Direct hidden-state reconstruction against a BF16 teacher fails to close the acceptance gap because it optimizes the wrong objective. Instead, the alignment pipeline follows four principles:

- **On-policy target trajectories**: Roll out completions directly from the **exact quantized target GGUF** under greedy decoding (`temperature=0, top_k=1`) so there is zero exposure bias between training sequences and runtime verification.
- **Exact verifier supervision**: Record the target GGUF's actual tapped hidden states (`htap`) and top-$K$ logits ($K=16$) via `libllama`, verifying `~99.5%+` greedy top-1 token match.
- **Acceptance-oriented distillation**: Combine CE + forward/skewed-reverse KL with **D-PACE** expected-acceptance position weighting, **EAL** (Expected Accepted Length surrogate), pairwise **margin loss**, **L2SP** anchoring, and **EMA**.
- **Bit-exact `Q4_0`/`Q8_0` STE QAT**: Simulate exact GGML `Q4_0`/`Q8_0` block quantization during training so the exported quantized draft suffers near-zero PTQ drop.

---

## 2. Accelerated Pipeline Overview

```text
Quantized Target GGUF + Prompt Shards (.jsonl / .meta.json)
        │
        ▼
[Step 1] Build dump_dflash_data_fast against libllama
        │
        ▼
[Step 2] tools/draft_align/rollout_and_dump_fast.py
         ├─ Stage 1: Multi-GPU llama-server greedy on-policy rollouts
         └─ Stage 2: Parallel C++/OpenMP htap (.f16) + top-K logit dumping
        │
        ▼
[Step 3] tools/draft_align/train_dflash2_fast.py  (1 GPU or torchrun DDP)
         ├─ Fused Triton GGML Q4_0/Q8_0 STE QAT (cached once/step)
         ├─ Split-KV shared-context GQA + torch.compile(dynamic=True)
         └─ KL + CE + D-PACE + EAL + Margin + L2SP + EMA
        │
        ▼
[Step 4] Model Souping + Selective Q4_0 / Q8_0 GGUF Export + E2E Verification
```

### Performance of the Accelerated Toolkit (`tools/draft_align/`)

All optimizations in `tools/draft_align/` are mathematically equivalent to the unoptimized reference (same loss, same effective batch size `eff_batch=4`, bit-exact GGML QAT):

| Component | Baseline | Accelerated (`tools/draft_align/`) | Speedup |
|---|---:|---:|---:|
| GGML `Q4_0` STE fake-quant | Python reshape/argmax per micro-batch | Fused Triton kernel cached once per optimizer step | **~90×** |
| Attention + layer compute | Per-anchor expanded `k_ctx` + eager Python | Split-KV `enable_gqa=True` + shared `torch.compile` | **~13×** |
| Validation (`eval_all`) | Sequential single-sequence eager | Packed `M=8` batched cached-QAT | **~10×** |
| **End-to-end 3-epoch align (1 GPU)** | ~60–90 min | **~7–10 min** | **~7×–10×** |
| **End-to-end 3-epoch align (4× A100 DDP)** | ~60–90 min | **~2.5–3.5 min** | **~25×** |

---

## 3. Step 1 — Build the Target Engine & Fast Dumper

Build `llama`, `llama-cli`, `llama-server`, and `llama-quantize` from this repository (CUDA strongly recommended for fast rollout & dumping):

```sh
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build-cuda --target llama llama-cli llama-server llama-quantize -j$(nproc)
```

Compile `dump_dflash_data_fast` against `build-cuda/bin/libllama.so`:

```sh
tools/draft_align/build_dump_tool.sh . build-cuda
# Produces: build-cuda/bin/dump_dflash_data_fast
```

Install the Python dependencies:

```sh
pip install torch triton numpy requests
pip install -e ./gguf-py
```

---

## 4. Step 2 — On-Policy Rollout & Bit-Exact Dumping

### 4.1 Prompt Corpus Hygiene (Strict Zero-Leakage)

Prepare a balanced multi-domain prompt set (typically **1,000–2,500 prompts** across coding, math/reasoning, English QA, Chinese QA, and multi-step tool/agent tasks) as `.jsonl` (or `.meta.json`) shards in a directory (e.g., `./prompts/`):

```json
{"id": "code_0001", "split": "train", "bucket": "code", "prompt": "Implement an LRU cache in C++17 with O(1) get and put."}
{"id": "code_0099", "split": "val",   "bucket": "code", "prompt": "Write a thread-safe bounded queue in Rust."}
```

- Keep all validation prompts (`"split": "val"`) strictly disjoint from training prompts and from your final E2E benchmark suite.
- If you maintain a deduplication list, pass `--leakage-audit leakage_audit.json` (JSON object with `"cur_skip_src_val_dup_ids": [...]`) so duplicate IDs are automatically excluded from training.

### 4.2 Run Multi-GPU Rollout & Dump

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
    --topk 16 \
    --gpus 0,1,2,3
```

Notes:
- Passing `--draft-gguf` accelerates Stage 1 rollouts by `2×–3×`; under greedy decoding (`temperature=0, top_k=1`), speculative verification produces **bit-identical** token trajectories to standalone target rollouts. Omit `--draft-gguf` if you do not yet have a compatible draft checkpoint.
- Stage 2 prints `VERIFY first 5 seqs top-1 match: ... (99.5%–100.0%)`. If this number is significantly below `98%`, verify that `--tgt-model` matches the exact GGUF used in Stage 1.
- Each shard writes `<shard>.bin`, `<shard>.meta.json`, `<shard>_data.htap.f16`, `<shard>_data.topk_ids.i32`, `<shard>_data.topk_logits.f16`, and `<shard>_data.meta.json`.

---

## 5. Step 3 — Fast `Q4_0` STE QAT Alignment Training (DFlash2)

> **Toolkit Scope**: Steps 1–2 (`dump_dflash_data_fast`, `rollout_and_dump_fast.py`), the `Q4_0`/`Q8_0` STE QAT kernels (`triton_q4_0.py`), and Step 4 (`llama-quantize` + E2E verification) are shared across **both DFlash2 and DSpark**. The bundled trainer (`train_dflash2_fast.py` / `dflash2_fast_pt.py`) specifically implements **Qwen4 DFlash2** (5-layer GQA + shortlist selector) training; for **DSpark**, reuse the same Stage 1–2 dumped shards and `triton_q4_0.py` QAT helpers with your DSpark Markov + `conf_proj` training loop (see Section 7.2).

### 5.1 Objective Summary

For each sampled anchor token in a sequence, `train_dflash2_fast.py` trains the draft trunk, selector, and (optionally) shortlist LM head jointly with:

- **Mixed CE + Forward/Skewed-Reverse KL** (`--kl-w 0.45`, `--rkl-alpha 0.30`, `--srkl-skew 0.10`) over the dumped top-$K$ target logits.
- **D-PACE Position Weighting** (`--dpace-beta 0.20`): weights each draft position $t$ proportionally to its expected contribution to cumulative accepted block length.
- **EAL + Pairwise Margin Loss** (`--eal-w 1.2`, `--margin-w 0.8`, `--margin-m 0.5`): directly maximizes expected consecutive greedy match length and widens the gap between the target's top-1 token and the hardest negative.
- **Dual-Mode Block Training** (`--block-sizes 4,6`, `--block-probs 0.45,0.55`, `--noncausal-prob 0.20`): generalizes cleanly across both `n_max=5` and `n_max=6` speculative verification and causal/non-causal draft modes.
- **Scheduled Sampling + Selector Dropout** (`--sel-ss-prob 0.30`, `--sel-drop 0.12`): prevents pairwise selector over-reliance on teacher-forced predecessor tokens.
- **Regularization**: L2SP (`--l2sp-lambda 1.2e-4`, `--head-l2sp 2.0e-3`), selector embedding anchoring (`--emb-anchor-reg 1.5e-3`), and EMA (`--ema-decay 0.992`).

### 5.2 Launching Training (1 GPU or Multi-GPU DDP)

Single GPU:
```sh
python3 tools/draft_align/train_dflash2_fast.py \
    --init-f16 /path/to/DFlash2-Base-F16.gguf \
    --target-gguf /path/to/Target-Quantized.gguf \
    --base-data-dir ./rollout_data \
    --sl-ids-npy /path/to/shortlist_ids.npy \
    --sl-out-f32-npy /path/to/shortlist_head_f32.npy \
    --out-f16 ./runs/arm1_f16.gguf \
    --out-head-npy ./runs/arm1_head_f16.npy \
    --qat-trunk --qat-sel-mode q4_0 --train-head --qat-head --eval-qat \
    --epochs 3 --eval-mid --seed 1061
```

4× GPU DDP (automatically divides `micro_batch` across ranks while preserving the exact effective batch size `--eff-batch 4`):
```sh
torchrun --nproc_per_node=4 tools/draft_align/train_dflash2_fast.py \
    --init-f16 /path/to/DFlash2-Base-F16.gguf \
    --target-gguf /path/to/Target-Quantized.gguf \
    --base-data-dir ./rollout_data \
    --sl-ids-npy /path/to/shortlist_ids.npy \
    --sl-out-f32-npy /path/to/shortlist_head_f32.npy \
    --out-f16 ./runs/arm1_f16.gguf \
    --out-head-npy ./runs/arm1_head_f16.npy \
    --qat-trunk --qat-sel-mode q4_0 --train-head --qat-head --eval-qat \
    --epochs 3 --eval-mid --seed 1061
```

> **Tip**: To reuse `token_embd.weight` across multiple training runs without re-reading a 15+ GB GGUF each time, extract it once into `target_io.pt` (`{"token_embd.weight": tensor}`) and pass `--target-io-pt target_io.pt`.

---

## 6. Step 4 — Model Souping, Selective Quantization & Verification

### 6.1 Model Souping (Recommended)

Training 2–3 complementary arms (e.g., Arm A with standard learning rate and Arm B with lower LR / stronger L2SP or a different random seed) and averaging their F16 state dicts + shortlist head weights (`0.50 / 0.50` or `0.65 / 0.35`) consistently adds **`+0.03` to `+0.08` accepted tokens** and improves cross-domain stability with zero extra runtime cost.

### 6.2 Quantizing the Aligned Draft GGUF

Quantize the aligned F16 draft GGUF with `llama-quantize`:

- **Full `Q4_0` (compact mobile footprint, ~300–450 MiB)**:
  ```sh
  ./build-cuda/bin/llama-quantize --pure \
      ./runs/draft_soup_f16.gguf \
      ./runs/draft_aligned_Q4_0.gguf \
      Q4_0 16
  ```
- **Selective `Q8_0` + `Q4_0` (higher acceptance for sensitive projection/selector tensors)**:
  ```sh
  ./build-cuda/bin/llama-quantize \
      --tensor-type "fc\.weight=q8_0" \
      --tensor-type "selector_hidden\.weight=q8_0" \
      ./runs/draft_soup_f16.gguf \
      ./runs/draft_aligned_Q4_0_selQ8.gguf \
      Q4_0 16
  ```
- **Shortlist LM head packaging (DFlash2 phone shortlist)**:
  When using a vocabulary shortlist (`dflash_shortlist.ids` + shortlist `output.weight`), quantize the trained shortlist head (`arm_head_f16.npy`) to `Q4_0` via `gguf.quants.quantize(..., GGMLQuantizationType.Q4_0)` and embed both `dflash_shortlist.ids` (`I32`, sorted) and `output.weight` (`[n_embd, n_sl]`, `Q4_0`) into the quantized draft GGUF.

### 6.3 End-to-End Verification

Verify acceptance length (`AL = 1 + accepted / drafts`), greedy parity, and wall-clock throughput on held-out prompts using `llama-cli` or `llama-server`:

```sh
./build-cuda/bin/llama-cli \
    -m /path/to/Target-Quantized.gguf \
    --spec-type draft-dflash \
    -md ./runs/draft_aligned_Q4_0.gguf \
    --spec-draft-n-max 5 \
    -ngl 99 -ngld 99 -fa on \
    --temp 0 --seed 42 -n 256 \
    -p "Explain how speculative decoding preserves exact target output distribution."
```

Check the printed summary line (`draft acceptance rate`, `#acc tokens / #gen drafts`) and confirm that greedy outputs with speculative decoding match standalone target decoding bit-for-bit.

---

## 7. Model-Specific Recipes

### 7.1 Qwen4-35B-A3B (`DFlash2` on `Q2_K` / `Q3_K_COMPACT` / `GSQ-RCO-Q3_K` / `Q4_0`)

| Setting | Recommended Value | Notes |
|---|---|---|
| Speculative type | `--spec-type draft-dflash` | Native Hexagon HTP + CUDA support |
| Target tap layers | `--layers 20,24,28,32,36` | 5 layers × `2048` = `10240`-dim `htap` |
| Control token guard | `--ctrl-id-range 248044,248077` | Ensures all 33 Qwen4 special/control tokens remain in shortlist |
| Shortlist size | `80,000` tokens (`SL80K`) | Keeps draft LM head in `~90 MiB` (`Q4_0`) with `<0.3%` OOS rate |
| QAT flags | `--qat-trunk --qat-sel-mode q4_0 --train-head --qat-head --eval-qat` | Matches full `Q4_0` on-device draft deployment |
| Block sizes | `--block-sizes 4,6 --block-probs 0.45,0.55 --noncausal-prob 0.20` | Strong acceptance for both `n_max=5` and `n_max=6` |
| Typical hyperparameters | `--epochs 3 --trunk-lr 1.8e-5 --fc-lr-mult 2.0 --l2sp-lambda 1.2e-4` | Safe starting point for `Q2_K`, `Q3_K_COMPACT`, `GSQ-RCO-Q3_K`, and `Q4_0` |

Typical observed improvement on held-out multi-domain prompts:
- **`Q2_K` / `Q3_K_COMPACT` / `GSQ-RCO-Q3_K`**: **`+0.35` to `+0.90` mean accepted tokens/step** (`n_max=5..6`), translating to **`~1.25×–1.55×`** higher on-device speculative decode speed.
- **`Q4_0` target**: **`+0.15` to `+0.35` mean accepted tokens/step** while keeping full `Q4_0` draft footprint (`~340 MiB`).

### 7.2 MiniCPM5-15B-A2.5B (`DSpark` on `Q3_K_S` / `Q4_K_M`)

`DSpark` (`--spec-type draft-dspark`) pairs a lightweight draft trunk with a factored Markov head (`markov_w1.weight`, `markov_w2.weight`) and a learned **dynamic confidence gate** (`conf_proj.weight`, `conf_proj.bias`) that halts drafting early when predicted token acceptance drops below threshold.

| Setting | Recommended Value | Notes |
|---|---|---|
| Speculative type | `--spec-type draft-dspark` | Automatically activates `markov_w1/w2` + `conf_proj` path |
| Target tap layers | Match `dflash.target_layers` from the base DSpark GGUF metadata | Pass via `--layers <csv>` to `rollout_and_dump_fast.py` |
| Training loop | DSpark Markov (`markov_w1/w2`) + `conf_proj` BCE/CE/KL trainer | Reuses the exact Stage 1–2 `.htap.f16` / `.topk_*` shards from `rollout_and_dump_fast.py` and `triton_q4_0.py` STE QAT helpers |
| Quantization rule (**Critical**) | Preserve `conf_proj` in FP16/FP32! | Quantizing `conf_proj.weight` (`[n_embd + markov_rank, 1]`) to 4-bit severely degrades confidence calibration |
| Recommended `llama-quantize` command | `--tensor-type "conf_proj\.weight=f16" --tensor-type "markov_w1\.weight=q8_0"` | Keeps `DSpark` draft at `~235 MiB` (`Q4_0`) with intact confidence calibration |

Example `DSpark` quantization command preserving `conf_proj`:

```sh
./build-cuda/bin/llama-quantize \
    --tensor-type "conf_proj\.weight=f16" \
    --tensor-type "markov_w1\.weight=q8_0" \
    ./runs/MiniCPM5-15B-A2.5B-DSpark-aligned-F16.gguf \
    ./runs/MiniCPM5-15B-A2.5B-DSpark-aligned-Q4_0.gguf \
    Q4_0 16
```

Verify on device or host with `--spec-type draft-dspark`:

```sh
./build-cuda/bin/llama-cli \
    -m MiniCPM5-15B-A2.5B-Q3_K_S.gguf \
    --spec-type draft-dspark \
    -md ./runs/MiniCPM5-15B-A2.5B-DSpark-aligned-Q4_0.gguf \
    --spec-draft-n-max 4 \
    -ngl 99 -ngld 99 -fa on --temp 0 --seed 42 -n 256 \
    -p "Summarize the trade-offs between sparse MoE routing and dense transformers."
```

---

## 8. Troubleshooting

| Symptom | Likely Cause & Fix |
|---|---|
| `VERIFY first 5 seqs top-1 match < 98%` | Stage 1 rollout and Stage 2 dump used different target GGUFs, different `--n-ctx`, or non-greedy sampling. Re-run both stages with the exact same quantized GGUF. |
| High training loss / NaN in QAT | Verify all linear weight inner dimensions are multiples of `32` (`QK4_0=32`), and keep norm weights (`attn_norm`, `ffn_norm`, `enc.output_norm`, `output_norm`) in FP32. |
| Strong validation score but lower E2E speedup | Check that `--export-causal` matches the runtime mode (`dflash.attention.causal`), and verify `eval_qat` was enabled so checkpoint selection reflects quantized `Q4_0` weights rather than unquantized BF16 weights. |
| `train_oos > 1%` (shortlist out-of-shortlist rate) | Ensure `--sl-ids-npy` is strictly sorted, covers the target tokenizer's high-frequency tokens, and includes all special/control tokens (`--ctrl-id-range`). |
| OOM during GPU preloading | Pass `--preload-gpu off` to stream `.htap.f16` from memory-mapped host storage instead of preloading into VRAM, or reduce `--micro-batch` to `2` (effective batch size `--eff-batch 4` is preserved automatically via gradient accumulation). |
| `DSpark` drafts stop at 1 token after quantization | `conf_proj.weight` was quantized to `Q4_0`. Re-quantize with `--tensor-type "conf_proj\.weight=f16"`. |

---

## See Also

- [`docs/speculative.md`](speculative.md) — Speculative decoding CLI flags and statistics reference.
- [`docs/gguf-imatrix-quantization-guide.md`](gguf-imatrix-quantization-guide.md) — Multi-domain MoE `imatrix` calibration and layered mobile quantization recipes (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`).
- [`docs/gguf-hexagon-conversion-guide.md`](gguf-hexagon-conversion-guide.md) — Packing MoE GGUF target models (`Q2_K`, `Q3_K_COMPACT`, `GSQ-RCO-Q3_K`, `Q4_0`) for Qualcomm Hexagon HTP.
- [`tools/draft_align/README.md`](../tools/draft_align/README.md) — Toolkit CLI quickstart and unit tests.
