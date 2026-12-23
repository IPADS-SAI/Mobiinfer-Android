# `bench/accuracy/` — Unified Accuracy & Lossless Parity Suite

Standardized, 100% automated evaluation suite for verifying model quality across quantization tiers (`F16` / `Q4_K` / `Q3_K` / `Q2_K`), KV-cache compression (`Q8_0` / Hadamard / QSA top-k), and speculative decoding lossless parity (`DFlash` / `DSpark` / `N-gram`).

## Unified Alignment With `bench/speed/`

`bench/speed/` runs fixed top-5 slices from the same core public datasets (`MT-Bench`, `GSM8K`, `HumanEval`, `LongBench`). `bench/accuracy/` evaluates the full/large objective splits of those shared datasets plus **3 objective stress gates** (requiring no LLM-as-a-Judge):

| Group | Tasks | Input Length | Default Output Cap (Natural EOS) | Metric | Role |
|---|---|---:|---:|---|---|
| **Shared — LongBench** | `gov_report` (EN summary), `vcsum` (ZH summary), `multifieldqa_en`, `multifieldqa_zh`, `repobench_p` (code) | 4K–16K | 1024 (summary) / 512 (QA) / 256 (code) | ROUGE-L / QA F1 / EditSim | Real-world bilingual long-document summarization, QA, and cross-file code completion |
| **Shared — Math & Code** | `gsm8k` (200 or full 1,319), `humaneval` (164) | 0.1K–0.3K | 2048 (`gsm8k`), 1024 (`humaneval`) | Pass@1 | Core math reasoning and sandboxed Python synthesis |
| **Extra Gate 1 — RULER** | `ruler_niah_mk`, `ruler_niah_mv`, `ruler_vt`, `ruler_fwe` | 4K / 8K / 16K / 32K | 192 | Exact / Multi-item Recall | Deterministic long-context stress (zero external downloads) catching sparse-attention / KV-quant degradation |
| **Extra Gate 2 — MATH-500** | `math500` (100 or full 500) | 0.2K–0.5K | 4096 | Pass@1 | High-difficulty long-CoT math reasoning where GSM8K saturates |
| **Extra Gate 3 — Knowledge** | `mmlu` (200), `ceval` (200) | 0.1K–0.3K | 32 | Accuracy | Fast bilingual knowledge floor most sensitive to aggressive weight quantization |

> **Why natural EOS + high safety cap?** Accuracy runs let the model stop naturally at `<eos>` instead of clipping at 128–512 tokens, while keeping a high ceiling (`1024–4096`) to prevent degenerate repetition loops from stalling the run.

## Quick Start

### 1. Offline Self-Check (no server or network needed)

```bash
python3 -B bench/accuracy/run_accuracy_bench.py self-test
python3 -B -m unittest -v bench/accuracy/test_accuracy_bench.py
```

### 2. Prepare Standardized Datasets

```bash
# Generate offline RULER splits + download LongBench / Reasoning / Knowledge splits
# Optional mirror: export HF_ENDPOINT=https://hf-mirror.com
python3 bench/accuracy/run_accuracy_bench.py prepare \
  --suite all \
  --ctx-sizes 4096,8192,16384 \
  --data-dir bench/accuracy/data
```

### 3. Evaluate a Model Endpoint (`llama-server` or Android Local API)

```bash
# Example: compare F16 KV baseline vs Q8_0 KV + Speculative candidate
python3 bench/accuracy/run_accuracy_bench.py run \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --label baseline_f16 \
  --suite all \
  --ctx-sizes 4096,8192,16384 \
  --workers 4 \
  --data-dir bench/accuracy/data \
  --out-dir bench/accuracy/runs/acc_baseline

python3 bench/accuracy/run_accuracy_bench.py run \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --label candidate_q8_spec \
  --suite all \
  --ctx-sizes 4096,8192,16384 \
  --workers 4 \
  --data-dir bench/accuracy/data \
  --out-dir bench/accuracy/runs/acc_candidate \
  --parity-ref bench/accuracy/runs/acc_baseline

python3 bench/accuracy/run_accuracy_bench.py compare \
  --a bench/accuracy/runs/acc_baseline \
  --b bench/accuracy/runs/acc_candidate \
  --out bench/accuracy/runs/acc_compare.md
```

Each run writes `results.json`, `summary.csv`, `report.md`, and per-task `<task>.predictions.jsonl` (including per-sample `sha256`, `finish_reason`, token counts, and server decode `t/s`).
