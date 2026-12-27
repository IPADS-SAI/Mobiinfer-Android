# MoE runtime regressions

## Offline checks

Run from the repository root on a Linux host with CMake, Ninja, a C++17 compiler,
Python 3, NumPy and PyYAML. Use the in-tree gguf-py package. The runner generates
small Qwen3MoE and Qwen3.5MoE models and expert bundles in temporary directories.
It downloads no weights. Missing Python dependencies can result in skipped tests.
Check the CTest summary for skips.

```sh
bash scripts/run-regression-suite.sh --tier L0 --configure-host --skip-android
```

For just the runtime probes, append
`--skip-python --ctest-regex '^test-moe-(production-decode|prefetch-threshold|graph-recovery-|pressure-|resize-)'`.
The probes still use Python to prepare temporary files. The default shared-library
build includes scheduler fault injection via symbol interposition. Static builds
omit that one case. The idle-pool probe can also exercise HTP paths with packed
weights on supported devices. Its CPU run does not establish HTP coverage.

| Probe group | What is checked |
| --- | --- |
| production-decode | Greedy tokens, rejection of mismatched expert manifests and subsequent clean load |
| prefetch-threshold | All logits against a disabled-prefetch-all run, including warm and cold inputs near row thresholds |
| graph-recovery | Decode after cancellation, scheduler failure or a short read from a private expert copy |
| pressure | Release, restore, cooldown, failed allocation and trimming of idle pool memory |
| resize | Static rejection, dynamic width changes, rollback and decode after failed rebuild |

## Android

L0 includes the JVM pressure-session handoff test unless `--skip-android` is set.
Run device tests on a dedicated test installation. They change model selection,
unload engines and exercise cancellation. Install the debug app and test APK
with matching signatures. For example, from Android-App/MobiInfer-Android:

```sh
./gradlew :app:installDebug :app:installDebugAndroidTest
adb shell am instrument -w -e class \
  com.mobiinfer.demo.VisionFirstImageTest#prefillImageBeforeVisionLoadFailsCleanly \
  com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner
```

For the model-backed cases select a downloaded chat model and provision a
compatible Hexagon vision MoE bundle, including mmproj and experts. Run each
class in a fresh instrumentation process. Inspect assumption failures for
missing weights, unsupported backends and incompatible runtime settings.

```sh
for case in ChatBackgroundCancelTest VisionFirstImageTest LocalApiVisionTest VisionPreloadBudgetTest \
            VisionReloadCancelTest VisionReloadFailureTest
do
  adb shell am instrument -w -e class "com.mobiinfer.demo.$case" \
    com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner
done
```

For #574, select the Qwen4-35B-A3B Q4_0 bundle with its matching projector.
`LocalApiVisionTest` uses authenticated loopback port 19574 and checks text,
two distinct 2559×1512 PNGs via `image_url`, then text again. Run with deferred
mmproj loading and no custom runtime overrides. Missing weights skip the
instrumentation case and fail the explicit device gate. From the repo root:

```sh
bash scripts/run-regression-suite.sh --tier L2 --vision-only --serial "$ANDROID_SERIAL" --out-dir build/vision-test
```

The recovery case uses the FAST vision preset and a 16,384-token context,
capped at the selected model's device limit (4,096 for MiniCPM-V 4.7).
It checks unreadable media, a mixed valid/invalid pair and a request exceeding
the context limit. Each rejection must return the expected 400 error type
and leave the same server usable. The test also checks the order of four
different image colors after recovery and restores its settings on exit.

```sh
bash scripts/run-regression-suite.sh --tier L2 --vision-recovery-only --serial "$ANDROID_SERIAL" --out-dir build/vision-recovery
```

The separate long-context case needs a device that supports a 262144-token
context for this bundle. It selects the 256-token vision preset and sends a
deterministic history of about 82K tokens, followed by four images, a new image
on the same prefix and a short text request. It checks prompt lengths and
the order of the four colors, then restores the context and resolution
settings on exit. Allow several minutes for the first prefill.

```sh
bash scripts/run-regression-suite.sh --tier L2 --vision-long-only --serial "$ANDROID_SERIAL" --out-dir build/vision-long
```

For #583, use a dedicated test install with an installed Hexagon MoE model
selected and MOSS-Image Q4 installed. Start in a fresh process with both
local services stopped and loopback ports 19583 and 19584 free. The test
checks busy responses in both directions, PNG generation after the first
rejection, and a usable chat API after releasing the image runtime.
The explicit opt-in fails if the models are missing.

```sh
adb shell am instrument -w -r -e dualStack true \
  -e class com.mobiinfer.demo.LocalApiDualStackTest#busyAndIdleHandoffs \
  com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner
```

Require both `INSTRUMENTATION_STATUS_CODE: 0` and `INSTRUMENTATION_CODE: -1`.
A skipped test does not count as a pass.

## Local services

L0 runs the offline protocol checks on Linux. The following standalone
programs start servers on loopback and require real model files. Use a Linux
test host with user and network namespaces enabled. Set BIN to the directory
containing llama-omni-server and llama-tts-server, OMNI to the MiniCPM-o GGUF
with its companion files, and BASE and ACOUSTIC to the VoxCPM2 model pair.
Check each runner's --help for TLS and reference audio options. Exit 77 means
the scenario was skipped.

```sh
d=tools/server/tests/runtime-services
python3 -B "$d/run_omni_http.py" --bin-dir "$BIN" --model "$OMNI"
python3 -B "$d/run_omni_reconnect.py" --bin-dir "$BIN" --model "$OMNI"
python3 -B "$d/run_voice_speech.py" --bin-dir "$BIN" --base-lm "$BASE" --acoustic "$ACOUSTIC"
python3 -B "$d/run_voice_disconnect.py" --bin-dir "$BIN" --base-lm "$BASE" --acoustic "$ACOUSTIC"
python3 -B "$d/run_voice_reload.py" --bin-dir "$BIN" --voxcpm2-base-lm "$BASE" --voxcpm2-acoustic "$ACOUSTIC"
```
