# KV-First Pressure Ladder — 4-Scenario End-to-End & Cold-UFS Benchmark Suite

Reproducible evaluation harness comparing:
- **Group A (Baseline)**: Memory pressure shrinks MoE `chunk_paging` expert cache slots first while keeping KV caches resident in DRAM.
- **Group B (Treatment — KV-First Pressure Ladder)**: Tier 1 `llama_memory_trim()` → Tier 2 Qwen4 10-layer Full-Attention KV Flash offload (Mode B1 3:1 async double-buffered prefetch / Mode B2 QSA top-2048 block-sparse gather) → Tier 3 MoE slot shrinking only as a last resort.

## Components

| File | Purpose |
|---|---|
| `bench/kv_first_pressure_bench.py` | Unified CLI (`ufs-bench`, `e2e`, `compare`, `self-test`) for cold UFS microbenchmarking, 4-scenario Android E2E testing, and A/B JSON + Markdown report rendering. |
| `bench/qwen4_kv_ufs_bench.cpp` | Real-device cold-UFS microbenchmark wrapping production `llama_qwen4_kv_streamer` (`src/llama-qwen4-kv-streamer.{h,cpp}`) across 16K/32K/64K/128K × `Q8_0`/`F16`, verifying true block-layer reads via `/proc/self/io` `read_bytes`. |
| `bench/test_kv_first_pressure_bench.py` | Offline unit tests covering Qwen4 KV math, Group A/B logcat parsers, tier degradation ordering, ITL percentile calculation, prompt determinism, and A/B Markdown rendering. |

## 1. Build ARM64 Device Binaries

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk-r27
NDK_CXX="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang++"
mkdir -p build-bench

"$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -static-libstdc++ \
  -DQWEN4_KV_UFS_BENCH_STANDALONE -Iggml/include -Isrc \
  bench/qwen4_kv_ufs_bench.cpp src/llama-qwen4-kv-streamer.cpp \
  -o build-bench/qwen4_kv_ufs_bench_arm64

"$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -static-libstdc++ \
  bench/coexistence/app_workload_replayer.cpp -o build-bench/app_workload_replayer_arm64
```

## 2. Offline Self-Check

```bash
python3 bench/kv_first_pressure_bench.py self-test
cd bench && python3 -B -m unittest -v test_kv_first_pressure_bench.py
```

## 3. Run Cold-UFS Hardware Microbench (Mode B1 & Mode B2)

```bash
python3 bench/kv_first_pressure_bench.py ufs-bench \
  --serial "$ANDROID_SERIAL" --adb-port "${ANDROID_ADB_SERVER_PORT:-5037}" \
  --transport auto --device-label android-arm64 \
  --contexts 16384,32768,65536,131072 --kv-types q8_0,f16 \
  --build-dir ./build-bench \
  --json-out results/ufs_summary.json --md-out results/ufs_summary.md
```

## 4. Run 4-Scenario End-to-End Pressure Suite

Reuses PR #27 synthetic foreground workloads (`bench/coexistence/templates/01_browser_burst.csv` and `04_heavy_3d_game.csv`):
- **Scenario 1 (`16K` Active Decode + Moderate Pressure)**: `TRIM_MEMORY_RUNNING_MODERATE` + `01_browser_burst`.
- **Scenario 2 (`32K` Long Context + Heavy Pressure)**: `TRIM_MEMORY_RUNNING_CRITICAL` + `04_heavy_3d_game`, checking 0 LMKD kills and tier degradation order.
- **Scenario 3 (`32K` Background Cold Offload + Foreground Restore Path-A)**: After `TRIM_MEMORY_UI_HIDDEN`, the bench waits for idle eviction across the five-second debounce. It checks for a save followed by a restore in the original process and compares nonempty replies on both turns against a foreground run. A first-turn mismatch makes the restore comparison inconclusive. Failed checks return a nonzero exit status after writing the reports.
- **Scenario 4 (`10×` `NORMAL ↔ CRITICAL` Oscillation Stress)**: Zero crashes, PSS drift/leak check, and full post-oscillation decode speed recovery.

```bash
# Group A (Baseline)
python3 bench/kv_first_pressure_bench.py e2e \
  --serial "$ANDROID_SERIAL" --adb-port "${ANDROID_ADB_SERVER_PORT:-5037}" \
  --arm A --arm-label A_baseline --model qwen4-35b-a3b-q2k --kv-type q8_0 \
  --scenarios 1,2,3,4 --build-dir ./build-bench \
  --json-out results/baseline_A.json --md-out results/baseline_A.md

# Group B (Treatment — after installing KV-First APK)
python3 bench/kv_first_pressure_bench.py e2e \
  --serial "$ANDROID_SERIAL" --adb-port "${ANDROID_ADB_SERVER_PORT:-5037}" \
  --arm B --arm-label B_kv_first --model qwen4-35b-a3b-q2k --kv-type q8_0 \
  --scenarios 1,2,3,4 --build-dir ./build-bench \
  --json-out results/treatment_B.json --md-out results/treatment_B.md

# Render Unified A/B Comparison Table
python3 bench/kv_first_pressure_bench.py compare \
  --baseline results/baseline_A.json \
  --treatment results/treatment_B.json \
  --ufs-json results/ufs_summary.json \
  --out results/ab_comparison.md
```
