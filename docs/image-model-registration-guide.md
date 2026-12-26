# Registering Text-to-Image and Image-MoE Models

This guide explains how to register a new text-to-image model on Android after the
`vendor/sdcpp-hexagon` -> `third_party/stable-diffusion.cpp` submodule + patch-replay
migration.

## 1. Dense models already supported by `stable-diffusion.cpp` (e.g. Krea 2)

No C++ changes are required.

1. **Confirm upstream support and files**
   - Check `third_party/stable-diffusion.cpp/docs/<model>.md` (and `src/model/`).
   - Record exact filenames, remote subpaths, exact byte sizes, whether an external
     `tokenizer.json` or `connectors` file is required, and recommended `steps` / `cfg`.
   - Check the model's `ModelDefinition::traits.vae_kind` (queried per generation via
     `imagegen_vae_kind()` -> `sd_get_vae_kind_name()`). 2D VAEs (`kl`, `flux`, `flux2`)
     and already-mapped 3D VAEs (`wan`, `hunyuan`, `ltxav`, `minimax_h3`, `mage`) are
     handled automatically by `tools/imagegen/image_policy.h`; if a newly integrated
     upstream model adds a new `ModelVAEKind` with a 3D/video VAE, add its mapping to
     `sd_get_vae_kind_name()` and `imagegen_policy::parse_vae_family()` so adaptive VAE
     tiling stays within the Hexagon 32-bit VMEM window.

2. **Add an entry to `ModelInfo.AVAILABLE_MODELS`**
   (`Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt`)
   - `id` **must** start with `sd-` (or contain `stable-diffusion`) so
     `ModelInfo.isImage` recognizes it as an image model.
   - `ggufFileName` is the local filename saved on disk for the DiT checkpoint.
     If the file lives inside a repository subdirectory, set `ggufRemoteName`
     (e.g. `"TURBO/Krea-2-Turbo-Q4_K_M.gguf"`).
   - `extraFiles` uses **fixed positional indices** (see `ModelStorage.kt`):
     - `0`: text encoder (`llmPath`)
     - `1`: VAE (`vaePath`)
     - `2`: optional external `tokenizer.json`
     - `3`: optional `connectors` bundle (e.g. LLaDA-Image)
     - `4`: optional external MoE expert `manifest.json`
     > **Important:** Because indices `3` and `4` are read positionally, do **not**
     > omit index `2` (`tokenizer.json`) if index `3` or `4` is present — omitting a
     > middle entry shifts later indices and breaks role mapping. Only trailing unused
     > entries may be omitted.
     > **Note on MoE shards:** Registering `manifest.json` at index `4` in `extraFiles`
     > does **not** automatically download, verify, or expand the `layer_*.bin` expert
     > shard files it references. External expert packs need dedicated download and
     > directory-isolation logic.
   - Pin exact byte lengths in `ggufBytes` and `extraFileBytes` (used for progress
     bars and skipping already-complete files).
   - If shared `extraFiles` live in different upstream repositories, declare
     per-file overrides via `extraFileSources` (`ExtraFileSource`). See
     `sd-krea2-turbo-q4` and `sd-krea2-raw-q4` in `ModelInfo.kt` for a working example.
   - Set `defaultSteps` and `defaultCfg`. Sibling quantizations that share the same
     `extraFiles` filenames only download each shared file once under `files/models/shared/`.

3. **Add localized descriptions**
   - Add `<string name="model_desc_...">` matching `descriptionResName` to both:
     - `Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml`
     - each maintained locale overlay under `Android-App/MobiInfer-Android/app/src/main/res/values-*/strings.xml`

4. **Add a unit test and verify**
   - Follow `Android-App/MobiInfer-Android/app/src/test/java/com/mobiinfer/demo/Krea2CatalogTest.kt`
     to validate mirror URLs, `isImage`, `installedBytes > 0`, shared files, and defaults.
   - Run `:app:testDebugUnitTest --no-daemon -PskipImageGen=1` on the Android build host.
   - On a target device, verify: download succeeds -> first load & image generation ->
     Hexagon HTP operator coverage and adaptive VAE tiling log (`vae=<kind>(<family>)`,
     check for unexpected CPU fallback, VMEM overflow fallback, or OOM on a new
     DiT/VAE) -> visual output quality and peak PSS.

## 2. MoE models with external expert offloading

The cross-library MoE bridge infrastructure is **already unified** and does not need
to be duplicated per model:

- `patches/sdcpp/60-sd-moe-context.patch`: C ABI (`sd_moe_provider.h`), per-context
  `BindingTable`, `custom_op_callback` (`n_tasks=1`/`ith==0`, explicit `nb[]` strided
  reads, exception/error short-circuit), `new_sd_ctx_with_moe`, atomic
  prepare/rollback, and drain/release on TE unload or context teardown.
- `src/moe/`: standalone `expert_store` (`layer_major_expert`, CRC32, `expert_order`
  bijection, and `hexagon-tiled-v1` host/format parser aligned with `pack_hexagon.py` —
  real Hexagon HTP execution is still pending on-device verification) and
  `expert_executor` (bounded slots, grouped batching including `C < K`, `CPU` / `AUTO` /
  `HTP` backends, `reported_arena_bytes()`). Note: `hexagon-tiled-q3k-compact-v1` is
  **not currently supported** (reserved/rejected until Q3_K ABI and dtype mappings land).
- `Android-App/MobiInfer-Android/app/src/main/cpp/moe_sd_provider.cpp` &
  `image_jni.cpp`: pure-C `mobi_sd_moe_*_v1` exports from `libmobiinfer.so`, loaded
  lazily via `dlopen`/`dlsym` only when `moeMode != 0` (zero link dependency when off).

Because upstream `stable-diffusion.cpp` does not share a single unified MoE base class
(each architecture writes its own router, weight naming, activation, and shared-expert
handling), adding a **new MoE architecture** requires a thin per-architecture hook:

1. **Add a thin forward-hook patch under `patches/sdcpp/`**
   - Follow `patches/sdcpp/70-sd-moe-llada2.patch`: keep the model's router and
     `shared_experts` untouched, and branch only the routed FFN to `moe_bridge` when
     the layer is externally bound.
   - Update `patches/sdcpp/series` and `patches/sdcpp/source.lock`, then re-run
     `python3 -m unittest discover -s tools/imagegen -p 'test_*.py' -v`.
2. **Add tensor-name mapping in `tools/moe/sdcpp_experts.py`**
   - Map source tensor names to standard roles (e.g. `w1/w2/w3` -> `gate/down/up`).
   - Only extend `src/moe/sd_moe_abi.h` and `src/moe/` when the architecture introduces
     a new activation, per-expert bias, or interleaved gate/up layout.
3. **Validate and enable `moeMode`**
   - Inspect and extract a real checkpoint with `tools/moe/sdcpp_experts.py`, verify
     single-layer parity against native SDCPP, then enable `moeMode` for that model in
     `ImageStackLifecycleCoordinator.kt`.

## 3. Models not yet supported by upstream `stable-diffusion.cpp`

1. On a dedicated upgrade branch, bump `third_party/stable-diffusion.cpp` (and its
   nested `ggml` gitlink) to a pinned upstream commit that supports the architecture.
2. Replay `patches/sdcpp/`, resolve any conflicts, update `patches/sdcpp/source.lock`,
   and pass host CI + Android build + device MOSS regression before registering the model.

## 4. Chat / VLM / MoE LLM models (non-`sd-*`)

These use the main-repo inference engine rather than `stable-diffusion.cpp`: configure
`expertsDirectory`, `bundleManifestFile`, `mmprojFileName`, and `SHA256SUMS` in
`ModelInfo.kt`, and keep the `llmIds` ordering assertion in
`ModelInfoDualRepoTest.kt` in sync.
