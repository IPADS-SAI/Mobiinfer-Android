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

2. **Register the checkpoint in [ImageModels.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/model/definitions/ImageModels.kt)**
   - Add a `singleModel(id, title, weights)` entry to `imageModels` in display order.
     Use a stable, unique ID. The `sd-` prefix follows the existing naming convention.
     `ModelInfo.isImage` checks the package type.
   - Use `ImagePackage` for the weights. Follow the `moss` or `krea` helper to set
     the description, checkpoint, `ModelSource`, `steps` and `cfg`.
     [ModelCatalog](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/model/ModelResolver.kt)
     already includes `imageModels`. The resolver currently exposes image packages on Hexagon.
   - Set `PackageFile.path` to the local checkpoint filename and `bytes` to its exact
     size. For a file in a remote subdirectory, supply the full `remotePath`
     (e.g. `TURBO/Krea-2-Turbo-Q4_K_M.gguf`). See the [checksum guidance](../Android-App/AGENTS.md#6-model-consistency)
     for standalone files and bundles.
   - List shared filenames and exact byte lengths in an ordered `extraBytes` map.
     Its key order defines `ModelInfo.extraFiles`. [ModelStorage.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelStorage.kt)
     reads the following positions.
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
   - Use `extraSources` to override the source of a shared file. Key each
     `ExtraFileSource` by its local filename, as in `kreaSources`. Checkpoints
     reuse files with the same name in `files/models/shared/`, so share names
     only for identical files.

3. **Add localized descriptions**
   - Add a `ModelDescriptionKey` and map it in `ModelTextCatalog.descriptionRes`
     in [ModelTextCatalog.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelTextCatalog.kt).
     Pass that key to the image package. Add the matching `model_desc_...` string to
     - `Android-App/MobiInfer-Android/app/src/main/res/values/strings.xml`
     - each maintained locale overlay under `Android-App/MobiInfer-Android/app/src/main/res/values-*/strings.xml`

4. **Add a unit test and verify**
   - Follow `Android-App/MobiInfer-Android/app/src/test/java/com/mobiinfer/demo/Krea2CatalogTest.kt`
     to validate mirror URLs, `isImage`, `installedBytes > 0`, shared files, and defaults.
   - Run `:app:testDebugUnitTest --no-daemon -PskipImageGen=1` on the Android build host.
   - On a target device, verify: download succeeds -> first load & image generation ->
     Hexagon HTP operator coverage (check for unexpected CPU fallback or OOM on a new
     DiT/VAE) -> visual output quality and peak PSS.

## 2. MoE models with external expert offloading

The cross-library MoE bridge infrastructure is **already unified** and does not need
to be duplicated per model:

- `patches/sdcpp/sdcpp-pipeline/sd-moe-bridge.patch` +
  `patches/sdcpp/sdcpp-pipeline/overlays/include/sd_moe_provider.h` +
  `patches/sdcpp/sdcpp-pipeline/overlays/src/core/moe_bridge.h`: C ABI (`sd_moe_provider.h`), per-context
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

1. **Add a thin forward-hook patch under `patches/sdcpp/models/<model>/`**
   - Follow `patches/sdcpp/models/llada2/llada2-moe-te.patch`: keep the model's router and
     `shared_experts` untouched, declare `layer.toml` / `series` under `patches/sdcpp/models/<model>/`,
     and branch only the routed FFN to `moe_bridge` when the layer is externally bound.
   - Refresh only that model layer's `lock.json` via
     `python3 tools/imagegen/prepare-sdcpp --update-lock --layer models/<model>` (root
     `patches/sdcpp/source.lock` and `patches/sdcpp/series.toml` do not need changes), then re-run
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
2. Replay `patches/sdcpp/`, resolve any conflicts, refresh per-layer `lock.json` files
   and root `patches/sdcpp/source.lock` (`sd_commit`/`ggml_commit`/`base_tree`) via
   `python3 tools/imagegen/prepare-sdcpp --update-lock`,
   and pass host CI + Android build + device MOSS regression before registering the model.

## 4. Chat, vision-language and MoE language models

Add a tier to its family in [model/definitions/](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/model/definitions/).
Use `ModelFamily.variant` for a family with multiple tiers or `singleModel` for a
standalone entry. Register a new list in `ModelCatalog.variants` in display order.

- Use `ExternalMoEPackage` for Hexagon bundles. Record the layer count, expert
  directory (`expertsDir`), manifest (defaults to `SHA256SUMS`) and applicable
  hashes. Declare `projector` and `draft` files on the package when present.
- Use `StandardGgufPackage` for standalone weights. If one tier has both a
  Hexagon bundle and a portable GGUF, keep the same variant ID, assign each
  backend to only one package and give each package a distinct storage
  directory. See [Qwen4.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/model/definitions/Qwen4.kt).

Check backend availability and ordering in `CatalogCompatibilityTest.kt`.
Update the `llmIds` assertion in `ModelInfoDualRepoTest.kt` when the visible
language model list changes.
