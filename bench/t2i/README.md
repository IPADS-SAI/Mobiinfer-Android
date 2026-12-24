# `bench/t2i/` — Text-to-Image (T2I) Performance Benchmark

Reproducible on-device Text-to-Image (T2I) benchmark harness for MobiInfer Android (`MOSS-Image` on Qualcomm Hexagon HTP/NPU). Defaults to a two-resolution matrix (**`256x256`** and **`1024x1024`**) and requires **only Python 3 stdlib + `adb`** (zero external Python packages required; Pillow is used automatically as an optional fast path if installed).

## What It Measures

| Metric | Source |
|---|---|
| **End-to-End Wall Time** | Host monotonic clock from send trigger to native completion |
| **Stage Breakdown** | Parsed from `files/pipeline.log`: **Load** (`new_sd_ctx`), **Text Encoder** (`get_learned_condition` / `qwen3.5`), **DiT Diffusion** (total, overall `ms/step`, step-1 weight upload `wstart`, steady-state steps `2..N` `ms/step`), **VAE Decode** (`decode_first_stage` + tile count) |
| **Memory (`ΔMemAvailable`)** | `/proc/meminfo` `MemAvailable` before, after, and 1 Hz in-flight minimum (`peak_mem_delta_mib`) — captures ION/DMA-BUF allocations invisible to `VmRSS` |
| **Thermal** | `dumpsys battery` temperature before and after each run |
| **Output Image Verification** | Pure-stdlib PNG/JPEG format & CRC integrity, exact `WxH` dimensions, non-blank pixel variance (`luma_std`, `dynamic_range`), and SHA-256 |
| **Health Gate** | `logcat` scan for app crashes (`FATAL EXCEPTION`, `SIGSEGV`/`SIGABRT`, ANR) and Qualcomm CDSP SSR (`cdsp_ssr`, `subsys-restart`, `TLBMISS`, `AEE_ECONNRESET`), plus PID continuity check |

## Usage

### 1. Offline Self-Test & Unit Tests (No Device Required)

```bash
python3 -B bench/t2i/run_t2i_bench.py --self-test
python3 -B -m unittest -v bench/t2i/test_t2i_bench.py
```

### 2. Dry-Run (Plan & Schema Check)

```bash
python3 -B bench/t2i/run_t2i_bench.py \
  --sizes 256x256,1024x1024 \
  --steps 8 --seed 42 --runs 1 --warmup 0 \
  --out /tmp/t2i-dryrun --dry-run
```

### 3. On-Device Android App Benchmark (`--mode app`, default)

Prerequisites:
- An imagegen-enabled MobiInfer debug APK (`libimagegen.so` packaged) installed on the target Android device.
- The target T2I model (default `sd-moss-image-q4` + shared `qwen3.5-9b-q4km.gguf`, `flux2-vae.safetensors`, `tokenizer.json`) downloaded in the app.
- Device screen unlocked (the harness wakes the display if asleep).

```bash
python3 -B bench/t2i/run_t2i_bench.py \
  --serial "$ANDROID_SERIAL" \
  --adb-port "${ANDROID_ADB_SERVER_PORT:-5037}" \
  --model sd-moss-image-q4 \
  --sizes 256x256,1024x1024 \
  --steps 8 \
  --cfg 1.0 \
  --seed 42 \
  --runs 1 \
  --warmup 0 \
  --out /tmp/t2i-bench-out
```

Safety guarantees in `--mode app`:
- Backs up `shared_prefs/model_prefs.xml` before touching preferences and always restores it verbatim in `finally`.
- Uses graceful `KEYCODE_BACK` teardown before fallback `am force-stop` so DMA-BUF/HTP memory is released cleanly.
- Never runs `adb uninstall`, never runs `adb kill-server`, and never deletes model files.

### 4. OpenAI HTTP Endpoint Mode (`--mode http`)

Also supports benchmarking any OpenAI-compatible `/v1/images/generations` server (e.g., `sd-server` over `adb forward`):

```bash
python3 -B bench/t2i/run_t2i_bench.py \
  --mode http \
  --base-url http://127.0.0.1:8080/v1 \
  --sizes 256x256,1024x1024 \
  --steps 8 --seed 42 \
  --out /tmp/t2i-http-out
```

## Outputs

When `--out <dir>` is passed, the benchmark writes:
- `<dir>/report.json` — Full schema-versioned metrics, per-step arrays, memory/thermal telemetry, image verification, and health checks.
- `<dir>/report.md` — Markdown comparison table across resolutions plus per-run details.
- `<dir>/images/` — Pulled generated PNG/JPEG files for visual inspection.
- `<dir>/logs/` — Per-run `pipeline.log` slices.
