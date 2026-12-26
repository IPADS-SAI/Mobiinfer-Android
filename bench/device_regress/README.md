# `bench/device_regress/` — Fast-Runtime Unified Device Regression Suite

Hardware-agnostic, pure-Python stdlib (optional Pillow fallback for exotic image formats) regression runner for verifying MobiInfer on-device and local-API health across text, long-context KV cache, VLM, T2I, and Android instrumentation tests.

## Suites

| Suite | What it verifies | Speed / Payload |
|---|---|---|
| `text_spec` (`quick` default) | 2 deterministic greedy completions (`temp=0, seed=42, max_tokens=64`) via Local API or `--cli-cmd`, exact `R1 == R2` SHA-256 parity, 0 CDSP/Hexagon SSR & 0 crash in `logcat`, `ΔMemAvailable`, and optional `--baseline` TPS / memory regression gate | ~seconds |
| `longctx_kvsnap` | Long-context needle prompt (`--longctx-tokens`, default `8192`) + second-turn KV-cache/snapshot reload latency & needle hit | 2 short turns |
| `vlm` | Generates a deterministic 64x64 high-contrast geometric PNG in pure Python, sends `/v1/chat/completions` (`image_url` data URI), checks HTTP 200 + non-empty reply + 0 SSR/crash | 1 small image |
| `imagegen` | Calls `/v1/images/generations` (`256x256`, 4 steps by default) or inspects `--image-out` PNG on disk, checks dimensions `>= 64x64` and pixel luma `std >= 5.0` (catches solid-grey/solid-black regressions) | 4-step small PNG |
| `android_ui` | Runs `adb shell am instrument -w` (supports `--ui-filter`), parses `OK (N tests)` / `FAILURES!!!`, checks 0 SSR/crash | Targeted class |
| `full` | Runs `text_spec + longctx_kvsnap + vlm + imagegen + android_ui` (individually skippable with `--skip-longctx`, `--skip-vlm`, `--skip-imagegen`, `--skip-android-ui`) | Combined smoke |

## Usage

Dry-run plan preview (no device or server required):

```sh
python3 -B bench/device_regress/run_device_regress.py \
  --suite full --dry-run --json-out /tmp/regress_dry.json
```

Quick greedy parity + SSR + baseline check against forwarded Local API:

```sh
python3 -B bench/device_regress/run_device_regress.py \
  --serial "$ANDROID_SERIAL" --adb-port "${ANDROID_ADB_SERVER_PORT:-5037}" \
  --suite quick --server-url http://127.0.0.1:8080 \
  --baseline /tmp/prev_baseline.json --max-tps-drop-pct 5.0 --max-mem-rise-mib 200.0 \
  --json-out /tmp/regress_quick.json --md-out /tmp/regress_quick.md
```

Delegation from `scripts/run-regression-suite.sh` (`L2`):

```sh
bash scripts/run-regression-suite.sh \
  --tier L2 --l2-suite quick \
  --serial "$ANDROID_SERIAL" --out-dir /tmp/l2_regress
```

## Offline Unit Tests

Wired into `L0` of `scripts/run-regression-suite.sh`:

```sh
python3 -B -m unittest -v bench/device_regress/test_device_regress.py
```
