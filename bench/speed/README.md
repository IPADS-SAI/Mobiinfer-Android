# `bench/speed/` — Dual-Track (`en/` Paper + `zh/` App) Speed & VLM Suite

Unified OpenAI-SSE benchmark runner working identically against:
- **`llama-server`** (desktop / GPU / on-device CLI)
- **MobiInfer Android App Local API** (`adb forward tcp:8080 tcp:8080`)

## Symmetric Real Dataset Packs (`datasets/en/` & `datasets/zh/`, 4×5 = 20 Prompts Each)

Every dataset ships verbatim first-5 public samples spanning **4 distinct domains** and **short-to-long input lengths** (with natural-EOS generation cap `1024`).

### English Paper Track (`--lang en`, default — 20 prompts)

| Domain | File | Source | Input Tokens (Qwen) | Output Profile |
|---|---|---|---:|---|
| `qa` | [`datasets/en/mt_bench_top5.jsonl`](datasets/en/mt_bench_top5.jsonl) | `HuggingFaceH4/mt_bench_prompts` (5 categories: writing / reasoning / stem / humanities / extraction) | `22 – 172` | Everyday open-ended QA (300–700 tok) |
| `math` | [`datasets/en/gsm8k_top5.jsonl`](datasets/en/gsm8k_top5.jsonl) | `openai/gsm8k` (`test[0..4]`) | `48 – 133` | Multi-step math CoT (100–500 tok) |
| `code` | [`datasets/en/humaneval_top5.jsonl`](datasets/en/humaneval_top5.jsonl) | `openai/openai_humaneval` (`test[0..4]`) | `91 – 130` | Python function synthesis (80–250 tok) |
| `long_summary` | [`datasets/en/longbench_gov_report_top5.jsonl`](datasets/en/longbench_gov_report_top5.jsonl) | `THUDM/LongBench:gov_report` (first 5 `<=10K`) | `4,133 – 9,767` | Long document summarization (700–1024 tok) |

### Chinese App Track (`--lang zh` — 20 prompts)

| Domain | File | Source | Input Tokens (Qwen) | Output Profile |
|---|---|---|---:|---|
| `qa` | [`datasets/zh/coig_cqia_top5.jsonl`](datasets/zh/coig_cqia_top5.jsonl) | `m-a-p/COIG-CQIA` (`zhihu_9.0-10`, 5 clean everyday topics) | `11 – 24` | Everyday Chinese QA (300–800 tok) |
| `math` | [`datasets/zh/gsm8k_zh_top5.jsonl`](datasets/zh/gsm8k_zh_top5.jsonl) | `meta-math/GSM8K_zh` (`test[0..4]`) | `47 – 119` | Chinese math reasoning (100–500 tok) |
| `code` | [`datasets/zh/humaneval_zh_top5.jsonl`](datasets/zh/humaneval_zh_top5.jsonl) | `HumanEval-zh` (`test[0..4]`, Chinese docstrings + Python signatures) | `94 – 140` | Python function synthesis (80–250 tok) |
| `long_summary` | [`datasets/zh/longbench_vcsum_top5.jsonl`](datasets/zh/longbench_vcsum_top5.jsonl) | `THUDM/LongBench:vcsum` (first 5 `<=10K`) | `4,987 – 7,958` | Chinese meeting summarization (700–1024 tok) |

> Every sample in both `en/` and `zh/` is strictly `<= 10K` input tokens, fitting comfortably inside `16K` device context with full headroom for `1024`-token natural-EOS responses.

## Active Modes

| Mode | What it Measures | Key Metrics |
|---|---|---|
| `prefill-decode` | Real 4×5 (`--lang en`, `--lang zh`, or `--lang both`) multi-domain, multi-length prompts | Prefill t/s, Decode t/s, TTFT, ITL p50/p95/p99, Acceptance Length (`AL`), greedy SHA-256 parity |
| `multimodal` | Single/multi-image VLM requests (real images or built-in deterministic PNGs) | Vision encode + Prefill TTFT, Decode t/s, output SHA-256 |
| `compare` | Paired A/B summary table grouped by dataset | Delta % + Greedy SHA-256 exact parity % |

> Deferred dimensions (multi-turn & snapshot resume, cold-start load, sustained thermal & power) live in [`../future_work/`](../future_work/README.md).

## Quick Start

```bash
# 1. Offline self-check
python3 -B bench/speed/run_speed_bench.py self-test
python3 -B -m unittest -v bench/speed/test_speed_bench.py

# 2. Paper English track (MT-Bench + GSM8K + HumanEval + GovReport, 20 prompts)
adb forward tcp:8080 tcp:8080
python3 bench/speed/run_speed_bench.py prefill-decode \
  --base-url http://127.0.0.1:8080/v1 --lang en --label paper_en \
  --out-dir bench/speed/runs/paper_en

# 3. App Chinese track (COIG-CQIA + GSM8K_zh + HumanEval-zh + VCSUM, 20 prompts)
python3 bench/speed/run_speed_bench.py prefill-decode \
  --base-url http://127.0.0.1:8080/v1 --lang zh --label app_zh \
  --out-dir bench/speed/runs/app_zh

# 4. VLM multimodal E2E & A/B compare
python3 bench/speed/run_speed_bench.py multimodal \
  --base-url http://127.0.0.1:8080/v1 --image-size 512 --repeats 3 \
  --out-dir bench/speed/runs/vlm
python3 bench/speed/run_speed_bench.py compare \
  --a bench/speed/runs/baseline/results.json \
  --b bench/speed/runs/paper_en/results.json \
  --out bench/speed/runs/compare.md
```
