# `bench/` — MobiInfer Unified Benchmark Suite

This directory is the single source of truth for evaluating MobiInfer across active performance, accuracy, coexistence, and memory dimensions. **Speed and accuracy share the same underlying public datasets**: `bench/speed/` runs fixed top-5 slices (`en/` for paper evaluation, `zh/` for Chinese app evaluation), while `bench/accuracy/` runs the full/large splits plus objective quantization and long-context stress suites.

[Qwen4 multi-turn regression](qwen4-multiturn/README.md) checks Chinese chat follow-ups, recall and per-turn timings against a running server.

## Active Benchmark Matrix

| # | Dimension | Entrypoint | Datasets & What It Measures |
|---|---|---|---|
| **1** | **Speed, Long-Context & Long-Gen** | [`speed/run_speed_bench.py`](speed/README.md) (`prefill-decode`) | Dual-track **4×5** real packs: `en/` (`MT-Bench`, `GSM8K`, `HumanEval`, `LongBench/GovReport`) & `zh/` (`COIG-CQIA`, `GSM8K_zh`, `HumanEval-zh`, `LongBench/VCSUM`) — Prefill/Decode (`t/s`), TTFT, ITL p50/p95/p99, Acceptance Length (`AL`), greedy SHA-256 parity |
| **2** | **Accuracy & Lossless Parity** | [`accuracy/run_accuracy_bench.py`](accuracy/README.md) | Shared full splits (**LongBench** `gov_report`/`vcsum`/`multifieldqa`/`repobench_p`, **GSM8K**, **HumanEval**) + 3 objective accuracy gates (**RULER 4K–32K**, **MATH-500**, **MMLU / C-Eval**) + greedy parity |
| **3** | **Multimodal VLM E2E** | [`speed/run_speed_bench.py`](speed/README.md) (`multimodal`) | Single- and multi-image vision encode + prefill TTFT and decode throughput via OpenAI `image_url` |
| **4** | **Foreground App Coexistence** | [`coexistence/run_mobiinfer.py`](coexistence/README.md) | Paired A/B contention under 5 synthetic foreground workloads (browser, social feed, video, heavy 3D game, camera); see [runtime contract](../docs/mobiinfer-runtime-contract.md) |
| **5** | **Memory Pressure & Cold-UFS KV** | [`kv_first_pressure_bench.py`](README_kv_first_pressure.md) & [`qwen4_kv_ufs_bench.cpp`](README_kv_first_pressure.md) | Elastic memory pressure ladder (KV trim → Full-Attention KV flash offload → MoE slot shrink) and 16K–128K cold-UFS prefetch microbenchmarks |
| **6** | **Text-to-Image (T2I) E2E** | [`t2i/run_t2i_bench.py`](t2i/README.md) | Multi-resolution T2I (`256x256` & `1024x1024`) E2E wall time, stage breakdown (load / TE / DiT `ms/step` / VAE), `ΔMemAvailable`, thermal, PNG/JPEG variance & SHA-256 verification, 0 SSR / 0 crash gate |

## Future Work (Deferred)

- [`future_work/`](future_work/README.md) — Deferred tracks intentionally outside the active regression matrix: **multi-turn & KV/draft snapshot resume**, **cold-start load**, and **sustained thermal & power steady-state**.

## Shared Utilities

- [`dropcache.py`](dropcache.py) — Drop page cache (`posix_fadvise(DONTNEED)`) on model/expert/draft files without root (`test_dropcache.py`).
- [`opbuf_stats.py`](opbuf_stats.py) — Parse and verify Hexagon HTP `opbuf` memory conservation logs.

## Offline Verification (L0 Regression Gate)

All active benchmark harnesses ship with deterministic offline unit tests and self-checks (no phone, GPU, or network required), and are invoked automatically by [`scripts/run-regression-suite.sh`](../scripts/run-regression-suite.sh):

```bash
python3 -B bench/accuracy/run_accuracy_bench.py self-test
python3 -B -m unittest -v bench/accuracy/test_accuracy_bench.py

python3 -B bench/speed/run_speed_bench.py self-test
python3 -B -m unittest -v bench/speed/test_speed_bench.py

python3 -B bench/t2i/run_t2i_bench.py --self-test
python3 -B -m unittest -v bench/t2i/test_t2i_bench.py

python3 -B bench/kv_first_pressure_bench.py self-test
python3 -B -m unittest -v bench/test_kv_first_pressure_bench.py

cd bench/coexistence && python3 -B -m unittest -v test_mobiinfer.py && cd ../..
python3 -B bench/coexistence/run_mobiinfer.py plan >/dev/null
python3 -B -m unittest -v bench/test_dropcache.py
```
