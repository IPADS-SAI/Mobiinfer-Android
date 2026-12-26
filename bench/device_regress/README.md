# `bench/device_regress/` — Fast-Runtime Unified Device Regression Suite

Hardware-agnostic, pure-Python stdlib (optional Pillow fallback for exotic image formats) regression runner for verifying MobiInfer on-device and local-API health across text, long-context KV cache, VLM, T2I, and Android instrumentation tests.

## Suites

| Suite | What it verifies | Speed / Payload |
|---|---|---|
| `text_spec` (`quick` default) | 2 deterministic greedy completions (`temp=0, seed=42, max_tokens=64`) via Local API or `--cli-cmd`, exact `R1 == R2` SHA-256 parity, 0 CDSP/Hexagon SSR & 0 crash in `logcat`, `ΔMemAvailable`, and optional `--baseline` TPS / memory regression gate | ~seconds |
| `longctx_kvsnap` | Two distinct, seeded verification codes in one long prompt (`--longctx-tokens`, default `8192`). Requires each visible reply to give the complete `NEBULA-######` code and records any reported second-turn prompt reuse | 2 short turns |
| `vlm` | Sends the same question with red/white and blue/white checkerboards. Checks HTTP 200 and a short affirmative color answer in English or Chinese | 2 small images |
| `imagegen` | Calls `/v1/images/generations` (`256x256`, 4 steps by default) or inspects `--image-out` PNG on disk, checks dimensions `>= 64x64` and pixel luma `std >= 5.0` (catches solid-grey/solid-black regressions) | 4-step small PNG |
| `android_ui` | Runs `adb shell am instrument -w -r` with `--ui-filter`. Requires a positive test count, matching starts and successful completions, and a successful runner exit. Failures and skips fail the suite. | Targeted class |
| `full` | Runs `text_spec + longctx_kvsnap + vlm + imagegen + android_ui` (individually skippable with `--skip-longctx`, `--skip-vlm`, `--skip-imagegen`, `--skip-android-ui`) | Combined smoke |

The `longctx_kvsnap` name is retained for compatibility. The runner resends the
conversation and requests prompt caching. A pass verifies recall. It does not
test a process restart or a disk snapshot reload. `turn2_cached_tokens` is
`null` when the server omits this metric.

The default UI filter runs only the example package check. Select a class or
method via `--ui-filter` for feature coverage. With `--serial`, a missing or
unreadable logcat interval fails the suite. HTTP-only runs without a serial
leave the SSR and crash counts at `null` and report `logcat_checked=false`.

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

Chat and ImageGen use separate loopback services on ports 8080 and 8081 by
default. Forward both ports and start the corresponding services before
running both suites. The image request uses the installed default unless
`--image-model` selects a specific installed image model.

```sh
python3 -B bench/device_regress/run_device_regress.py \
  --suite full --skip-android-ui \
  --server-url http://127.0.0.1:8080 --api-key "$CHAT_KEY" \
  --image-server-url http://127.0.0.1:8081 --image-api-key "$IMAGE_KEY"
```

For compatibility, passing only a non-default `--server-url` selects a shared
gateway and shares its `--api-key`. Set `--image-server-url` explicitly for
independent services. Separate image endpoints use only `--image-api-key`.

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
