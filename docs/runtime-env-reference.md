# Runtime Environment Variable Reference & Governance

This document is the canonical, mechanically audited inventory of runtime environment variables read across `src/`, `ggml/src/ggml-hexagon/`, `tools/server/`, `common/`, and `Android-App/MobiInfer-Android/app/src/main/cpp/`.

## Inventory Summary

| Tier | Description | Variable Count |
| --- | --- | ---: |
| **Tier A** | Canonical Public / Supported Parameters | **20** |
| **Tier B** | Internal Debug, Tuning & Test Switches (default OFF/auto) | **341** |
| **Tier C** | Deprecated Aliases, Superseded Legacy Backends & Bring-Up Probes (removal candidates) | **70** |
| **Total** | Unique runtime env vars audited across 5 runtime trees (583 read sites) | **431** |

> **Single-Point Config Architecture**: All 5 runtime trees now parse MobiInfer-owned environment variables through authoritative typed config modules with injectable lookup callbacks and deterministic effective-config summaries (`[hexagon-cfg]`, `[ctx-cfg]`, `[kv-cfg]`, `[moe-cfg]`, `[model-cfg]`, `[android-cfg]`, `[server-cfg]`, `[spec-cfg]`), eliminating scattered `getenv()` / `__system_property_get()` calls from hot paths while preserving untouched upstream `llama.cpp` core lookups.

### Consolidation Progress & Measured Raw Read Sites (Batch #4 Complete)

Exact mechanical counts of active raw `getenv()` and `__system_property_get()` calls across all 5 runtime trees on `dev` (`08a761fd9`, excluding comments and `tests/`):

| Subsystem / Tree | Consolidation Module | Status | Raw `getenv()` | Raw `__system_property_get()` | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `ggml/src/ggml-hexagon/` | `ggml-hexagon-config.{h,cpp}` (#267, #275) | **Complete** | **2** | **0** | Reduced `69 -> 2` (`-97.1%`); 1 in `ggml-hexagon-config.h` + 1 in `htp-bw-controller.h`; emits `[hexagon-cfg]`. |
| `src/llama-context*` | `llama-context-config.h` (#269) | **Complete** | **3** | **0** | 1 single lookup in `llama-context-config.h` + 2 live test hooks in `llama-context.cpp`; emits `[ctx-cfg]`. |
| `src/llama-kv*` / `streamer` / `recurrent` | `llama-kv-config.h` (#276) | **Complete** | **1** | **0** | Single lookup in `llama-kv-config.h`; emits `[kv-cfg]`. |
| `src/llama-moe-*` | `llama-moe-env.{h,cpp}` + `llama-moe-lookahead-config.h` (#266, #281) | **Complete** | **4** | **2** | Reduced `49 -> 4` `getenv()` (`-91.8%`) and `9 -> 2` `__system_property_get()` (`-77.8%`); 1 raw lookup in `llama-moe-env.cpp` + 3 standalone header helpers; emits `[moe-cfg]`. |
| `src/` (models / graph / loader / probes) | `llama-model-config.h` (#283) | **Complete** | **17** | **0** | Total `src/` reduced `47 -> 25` (`-46.8%`); 1 single lookup in `llama-model-config.h` + 5 untouched upstream core lookups (`llama-batch.cpp`, `llama-graph.{h,cpp}`, `llama-model-loader.cpp`) + 1 `llama-thread-affinity.h` helper + 10 opt-in `src/q4-*.h` diagnostic probes; emits `[model-cfg]`. |
| `Android-App/.../cpp/` | `android_env_guard.h` + `android_prop_bridge.h` (#274, #285) | **Complete** | **1** | **1** | Reduced `38 -> 1` `getenv()` (`-97.4%`); single `android_env_get()` + single `android_prop_get()` in `android_env_guard.h` with injectable `EnvLookupFn`; emits `[android-cfg]`. |
| `tools/server/` | `server-runtime-config.h` (#284) | **Complete** | **13** | **0** | Reduced `37 -> 13` `getenv()` (`-64.9%`; MobiInfer `25 -> 1` single lookup); remaining 12 are 10 untouched upstream (`server-http.cpp`, `server-models.cpp`, `server-common.cpp`, `server.cpp`) + 2 `server-android.cpp` startup defaults; emits `[server-cfg]`. |
| `common/` | `common-runtime-config.h` (#287) | **Complete** | **20** | **0** | Reduced `84 -> 20` `getenv()` (`-76.2%`; MobiInfer-owned `65 -> 1` single lookup in `common_runtime_config::raw_env()`); remaining 19 are untouched upstream (`common.cpp`, `arg.cpp`, `hf-cache.cpp`, `llguidance.cpp`, `speculative.cpp:LLAMA_TRACE`); emits `[spec-cfg]`. |
| **Total (5 runtime trees)** | **All 5 trees consolidated** | **Complete** | **61** | **3** | **64** active raw read sites total — down from **583** pre-Phase-2 (**`-89.0%`**). |

Breakdown of the remaining **61** active `getenv()` sites across the 5 runtime trees (`61 + 3 __system_property_get() = 64`):
- **13** single-point config primitives & standalone header helpers (`8` authoritative config modules: `ggml-hexagon-config.h`, `llama-context-config.h`, `llama-kv-config.h`, `llama-moe-env.cpp`, `llama-model-config.h`, `android_env_guard.h`, `server-runtime-config.h`, `common-runtime-config.h`; plus `5` standalone helpers: `htp-bw-controller.h`, `llama-moe-config.h`, `llama-moe-lookahead-config.h`, `llama-moe-prefetch-merge.h`, `llama-thread-affinity.h`).
- **34** untouched upstream `llama.cpp` core lookups (`src/` 5, `tools/server/` 10, `common/` 19) preserved verbatim for clean upstream merges.
- **10** opt-in Qwen4 numeric/dump diagnostic probe headers (`src/q4-fa-numerics.h`, `src/q4-gdn-state-probe.h`, `src/q4-hc-norm-probe.h`, `src/q4-indexer-numerics.h`, `src/q4-rs-dump.h`).
- **4** special-purpose hooks (`2` live test hooks in `src/llama-context.cpp` + `2` Android CLI startup defaults in `tools/server/server-android.cpp`).

## Change Governance: Class 1 vs. Class 2 Refactoring

To keep `dev` and release branches stable while cleaning up configuration sprawl, all runtime and architectural changes follow a two-class governance boundary:

### Class 1 — Boundary-Preserving Changes (Direct to `dev`)
- **Definition**: Refactors, single-point config consolidation, dead-code removal, bug fixes, and kernel/runtime improvements that preserve all external contracts (CLI flags, HTTP APIs, Android JNI signatures, `SharedPreferences` keys, GGUF/manifest on-disk formats, and default runtime behavior).
- **Requirements**:
  1. Zero breaking external contract changes and zero regressions in default behavior.
  2. Zero deleted or weakened unit test assertions; new deterministic unit tests covering defaults, valid overrides, and invalid-input clamping/fallback.
  3. Single owner per environment variable; never add new ad-hoc `getenv()` calls on hot per-op/per-token paths.
  4. Passes host test suite, Android NDK build check, and strict pre-review hygiene checks before landing on `dev`.

### Class 2 — Boundary-Crossing / Paradigm Changes (Design Negotiation First)
- **Definition**: Changes that modify external contracts, on-disk schemas/formats, public JNI/HTTP boundaries, memory-planner invariants, or introduce new architectural paradigms (for example, holistic multi-layer rewrites such as PR #156's unified profile/runtime proposal).
- **Requirements**:
  1. Negotiate and approve the explicit boundary contract (schema, compatibility/migration plan, rollback path, and phased decomposition) *before* implementation.
  2. Decompose into small, independently reviewable, zero-regression Class 1 phases wherever possible, reserving breaking switches for explicit versioned opt-in milestones.
  3. Tier C removal PRs require a deprecation window or explicit verification that zero production callers/tests rely on the retired variable.

## Tier A — Canonical Public / Supported Parameters

Mutability definitions:
- `load_time`: Read once at backend/model/context initialization; changing afterwards has no effect until reload.
- `between_rounds`: Safe to update between inference requests/rounds (or via explicit runtime API).
- `per_step`: Polled periodically during generation without requiring reload.

| Variable | Type | Default | Valid Range | Mutability | Single Owner | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| `GGML_HEXAGON_DEVICES` | string | `HTP0` (1 device) | count `1..16`, `HTP<p>[:<v>]`, or `Name[p0-p1:v]` | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | Selects Hexagon HTP session topology. |
| `GGML_HEXAGON_ARCH` | string | auto-detected | `v73`, `v75`, `v79`, `v81`, `v85` (or numeric) | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | Overrides hardware-probed Hexagon ISA version. |
| `GGML_HEXAGON_LIBHTP_DIR` | path | module dir / `../lib` | existing directory path | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h` (`htp-drv.cpp`) | Directory searched first for `libggml-htp-v*.so` skels. |
| `GGML_HEXAGON_POWER_MODE` | enum | `burst` | `low_power_saver`, `power_saver`, `high_power_saver`, `low_balanced`, `balanced`, `high_performance`, `sustained_high_performance`, `burst`, `default` | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | DCVS/HMX power profile requested at HTP session open. |
| `GGML_HEXAGON_OPPOLL` | int | `0` (App default `1`) | `0` (block), `1` (spin), `2` (auto: decode spin / prefill block) | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | Host completion wait strategy for DSP op batches. |
| `GGML_HEXAGON_DMA64` | bool | `1` (`>v79`), `0` (`<=v79`) | `0` or `1` (ignored on `<=v79`) | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | Enables 64-bit extended DMA addressing on v81+ HTP. |
| `GGML_HEXAGON_MBUF` | CSV sizes | `512M,1024M,0` | `dyn[,static[,total]]` (`K`/`M`/`G`, default MiB) | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | Max dynamic, static, and total Hexagon shared buffer budgets. |
| `GGML_HEXAGON_VMEM` | size | `3200M` (`>=v75`), `3000M` (`v73`) | size with `K`/`M`/`G` suffix (default MiB) | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | 32-bit DSP virtual address window limit for mapped buffers. |
| `GGML_HEXAGON_DMA_PACE_MODE` | int | `0` | `0` (off), `1` (AP-guided), `2` (DSP autonomous), `3` (hybrid) | `between_rounds` | `ggml/src/ggml-hexagon/htp-bw-controller.h` | Adaptive LPDDR bus-master pacing for foreground coexistence. |
| `GGML_HEXAGON_PROFILE` | int/CSV | `0` | `0` (off), `1` (basic), `2` (PMU), `3` (trace), or 8 comma-separated PMU event IDs | `load_time` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp` | Enables per-op DSP profiling / PMU / timeline trace. |
| `LLAMA_MOE_HTP_PACKED_DIR` | path | unset (sibling `experts-htp-tiled/`) | existing packed expert directory | `load_time` | `src/llama-moe-env.cpp` | Explicit directory containing repacked MoE expert shards and manifest. |
| `LLAMA_MOE_DECODE_WINDOW` | int | auto from memory budget | `>= 1` resident expert slots per layer | `load_time` | `src/llama-moe-env.cpp` | Number of resident MoE expert slots per layer in decode cache. |
| `LLAMA_MOE_O_DIRECT` | bool | `0` (App default `1`) | `0` or `1` | `load_time` | `src/llama-moe-env.cpp` | Opens MoE expert shards with `O_DIRECT` to bypass page cache bloat. |
| `LLAMA_MOE_IO_THREADS` | int | auto (`4` on Android) | `1..16` | `load_time` | `src/llama-moe-env.cpp` | Worker thread count for asynchronous MoE expert storage I/O. |
| `LLAMA_MOE_CHUNK_PAGING` | bool | `0` | `0` or `1` | `load_time` | `src/llama-moe-env.cpp` | Enables dynamic chunk-paged MoE expert residency pool. |
| `LLAMA_KV_OFFLOAD_DIR` | path | unset (disabled) | writable directory path | `load_time` | `src/llama-context-config.h` | Storage directory for long-context KV cache streaming offload. |
| `LLAMA_KV_STREAMING` | bool | `0` | `0` or `1` | `load_time` | `src/llama-context-config.h` | Enables streaming KV offload for long-context attention. |
| `LLAMA_THERMAL_GUARD` | bool | `1` | `0` or `1` | `load_time` | `tools/server/server-runtime-config.h` (`server-thermal-guard.h`) | Enables thermal throttling guard on mobile/server decode. |
| `ADSP_LIBRARY_PATH` | path list | system / app native lib dir | `;`-separated search directories | `load_time` | `Android-App/.../android_env_guard.h` (`llama_jni.cpp` FastRPC) | Qualcomm FastRPC search path for signed Hexagon DSP skels. |
| `LLAMA_CACHE` | path | platform cache dir | writable directory path | `load_time` | `common/common.cpp` | Overrides local model/artifact cache root directory. |

## Tier B — Internal Debug, Tuning & Test Switches

All Tier B variables default to `OFF` or `auto` and are intended for engineering tuning, profiling, or automated testing rather than end-user configuration. New switches should be added to an existing subsystem config struct rather than raw `getenv()` calls.

> **Consolidation Note**: Per-variable tables below preserve baseline call-site provenance for auditability. Following Batch #4 consolidation, all MobiInfer-owned variables in these subsystems are read through their respective single-point config owners: `ggml-hexagon-config.h` (#267/#275), `llama-context-config.h` (#269), `llama-kv-config.h` (#276), `llama-moe-env.cpp` (#266/#281), `llama-model-config.h` (#283), `server-runtime-config.h` (#284), `android_env_guard.h` (#274/#285), and `common-runtime-config.h` (#287).

### Hexagon HTP & Graph Allocator Internal Switches (47)

| Variable | Read Sites (Owner) |
| --- | --- |
| `GGML_GALLOCR_FUSION_LAYOUT` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:823` |
| `GGML_GALLOCR_FUSION_SSM_CONV` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:824` |
| `GGML_HEXAGON_4ROW` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:568`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:827` |
| `GGML_HEXAGON_AR_SCATTER` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:622` |
| `GGML_HEXAGON_AR_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:618` |
| `GGML_HEXAGON_COMPILED_BATCH_CACHE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:512` |
| `GGML_HEXAGON_DMA_PACE_AUTO_MAX` | `ggml/src/ggml-hexagon/htp-bw-controller.h:76`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:923` |
| `GGML_HEXAGON_DMA_PACE_AUTO_THRESH` | `ggml/src/ggml-hexagon/htp-bw-controller.h:75`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:924` |
| `GGML_HEXAGON_DMA_PACE_FORCE` | `ggml/src/ggml-hexagon/htp-bw-controller.h:73`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:921` |
| `GGML_HEXAGON_DMA_PACE_HW_L1` | `ggml/src/ggml-hexagon/htp-bw-controller.h:77`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:925` |
| `GGML_HEXAGON_DMA_PACE_HW_L2` | `ggml/src/ggml-hexagon/htp-bw-controller.h:78`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:926` |
| `GGML_HEXAGON_DMA_PACE_L1` | `ggml/src/ggml-hexagon/htp-bw-controller.h:71`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:919` |
| `GGML_HEXAGON_DMA_PACE_L2` | `ggml/src/ggml-hexagon/htp-bw-controller.h:72`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:920` |
| `GGML_HEXAGON_DMA_PACE_SINGLE_FLIGHT` | `ggml/src/ggml-hexagon/htp-bw-controller.h:74`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:922` |
| `GGML_HEXAGON_ETM` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:517` |
| `GGML_HEXAGON_FA_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:602`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:810` |
| `GGML_HEXAGON_FA_SPLIT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:606` |
| `GGML_HEXAGON_FUSE_ATTN_ROPE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:467` |
| `GGML_HEXAGON_FUSE_QSA_EXPAND_ADD` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:471`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:826` |
| `GGML_HEXAGON_FUSE_ROUTER` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:463` |
| `GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h:189` |
| `GGML_HEXAGON_FUSE_WNORM` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:459` |
| `GGML_HEXAGON_GDN_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:614` |
| `GGML_HEXAGON_GRAPH_CACHE_ENTRIES` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:491` |
| `GGML_HEXAGON_HMX_SMALLM_PIPELINE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:562`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:828` |
| `GGML_HEXAGON_HOSTBUF` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:658` |
| `GGML_HEXAGON_LI_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:610` |
| `GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:594`, `ggml/src/ggml-hexagon/ggml-hexagon-config.h:155` |
| `GGML_HEXAGON_MM_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:547` |
| `GGML_HEXAGON_MOE_HMX_PIPELINE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h:162` |
| `GGML_HEXAGON_MOE_HMX_SERIAL` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:557` |
| `GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:581`, `ggml/src/ggml-hexagon/ggml-hexagon-config.h:173` |
| `GGML_HEXAGON_NHMX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:539` |
| `GGML_HEXAGON_NHVX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:535` |
| `GGML_HEXAGON_OPBATCH` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:381` |
| `GGML_HEXAGON_OPBUFSTAT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:485` |
| `GGML_HEXAGON_OPFILTER` | `src/llama-memory-recurrent.cpp:58`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:371` |
| `GGML_HEXAGON_OPFUSION` | `src/llama-memory-recurrent.cpp:38`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:417`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:825` |
| `GGML_HEXAGON_OPQUEUE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:386` |
| `GGML_HEXAGON_OPTRACE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:392` |
| `GGML_HEXAGON_RTT_TRACE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:663` |
| `GGML_HEXAGON_RTT_TRACE_V2` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:667` |
| `GGML_HEXAGON_RT_REPACK` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:480` |
| `GGML_HEXAGON_TRACE_BUF` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:672` |
| `GGML_HEXAGON_VERBOSE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:376` |
| `GGML_HEXAGON_VTCM_PIN` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:434` |
| `GGML_HEXAGON_VTCM_SIZE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:543` |

### MoE Runtime, Prefetch & Chunk-Paging Internal Switches (138)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_MOE_ADVANCE_SPARE` | `src/llama-moe-env.cpp:560` |
| `LLAMA_MOE_AUDIT_SPARE` | `src/llama-moe-env.cpp:561` |
| `LLAMA_MOE_AUTO_CHECK_MS` | `tools/server/server-context.cpp:1171` |
| `LLAMA_MOE_AUTO_COOLDOWN_MS` | `tools/server/server-context.cpp:1170` |
| `LLAMA_MOE_AUTO_HIGH_MB` | `tools/server/server-context.cpp:1168` |
| `LLAMA_MOE_AUTO_LOW_MB` | `tools/server/server-context.cpp:1167` |
| `LLAMA_MOE_AUTO_NEED_MB` | `tools/server/server-context.cpp:1169` |
| `LLAMA_MOE_AUTO_TARGET` | `tools/server/server-context.cpp:1174` |
| `LLAMA_MOE_AUTO_WINDOW` | `tools/server/server-context.cpp:1158` |
| `LLAMA_MOE_BOOT_STEP_CHUNKS` | `src/llama-moe-env.cpp:527`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1923` |
| `LLAMA_MOE_BOOT_WINDOW` | `src/llama-moe-env.cpp:526`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1912` |
| `LLAMA_MOE_CHUNK_BUDGET_CHUNKS` | `src/llama-moe-env.cpp:519`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1950` |
| `LLAMA_MOE_CHUNK_BUDGET_MB` | `src/llama-moe-env.cpp:518`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1949` |
| `LLAMA_MOE_CHUNK_EVICT_WEIGHTS` | `src/llama-moe-env.cpp:566`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1940`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1956` |
| `LLAMA_MOE_CHUNK_GROW_BURST` | `src/llama-moe-env.cpp:528` |
| `LLAMA_MOE_CHUNK_GROW_FLOOR_MB` | `src/llama-moe-env.cpp:530` |
| `LLAMA_MOE_CHUNK_GROW_HEADROOM` | `src/llama-moe-env.cpp:531` |
| `LLAMA_MOE_CHUNK_GROW_HIGH_MB` | `src/llama-moe-env.cpp:532`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1936` |
| `LLAMA_MOE_CHUNK_HOT_AGE` | `src/llama-moe-env.cpp:520` |
| `LLAMA_MOE_CHUNK_INLINE_MAP` | `src/llama-moe-env.cpp:534` |
| `LLAMA_MOE_CHUNK_MAP_RESERVE` | `src/llama-moe-env.cpp:536` |
| `LLAMA_MOE_CHUNK_MAX_MAPS` | `src/llama-moe-env.cpp:523` |
| `LLAMA_MOE_CHUNK_NEAR_PREFETCH` | `src/llama-moe-env.cpp:567` |
| `LLAMA_MOE_CHUNK_ONLINE_REBALANCE` | `src/llama-moe-env.cpp` (`llama_moe_env_config::chunk_online_rebalance`) |
| `LLAMA_MOE_CHUNK_OPS_MAX` | `src/llama-moe-env.cpp:522` |
| `LLAMA_MOE_CHUNK_POOL_CHUNKS` | `src/llama-moe-env.cpp:535` |
| `LLAMA_MOE_CHUNK_POOL_CHURN` | `src/llama-moe-env.cpp:548` |
| `LLAMA_MOE_CHUNK_POOL_DEBUG` | `src/llama-moe-env.cpp:547` |
| `LLAMA_MOE_CHUNK_POOL_FLOOR` | `src/llama-moe-env.cpp:540` |
| `LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_BUDGET` | `src/llama-moe-env.cpp:542` |
| `LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE` | `src/llama-moe-env.cpp:544` |
| `LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_PLAN` | `src/llama-moe-env.cpp:541` |
| `LLAMA_MOE_CHUNK_POOL_SHARE_SLOTS` | `src/llama-moe-env.cpp:552` |
| `LLAMA_MOE_CHUNK_POOL_TRIM` | `src/llama-moe-env.cpp:538`, `src/llama-moe-env.cpp:539` |
| `LLAMA_MOE_CHUNK_POOL_UNMAP_ONLY` | `src/llama-moe-env.cpp:537` |
| `LLAMA_MOE_CHUNK_PREALLOC` | `src/llama-moe-env.cpp:524`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1904` |
| `LLAMA_MOE_CHUNK_SHRINK_LOW_MB` | `src/llama-moe-env.cpp:533`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1933` |
| `LLAMA_MOE_CHUNK_SLOTS` | `src/llama-moe-env.cpp:517`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:768`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1947` |
| `LLAMA_MOE_CHUNK_TEST_NO_TICK_GROW` | `src/llama-moe-env.cpp:246` |
| `LLAMA_MOE_CHUNK_TICK_MS` | `src/llama-moe-env.cpp:529` |
| `LLAMA_MOE_CHUNK_TRACE` | `src/llama-moe-env.cpp:521` |
| `LLAMA_MOE_DEBUG_PARTS` | `src/llama-moe-env.cpp:643` |
| `LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD` | `src/llama-moe-env.cpp:480` |
| `LLAMA_MOE_DECODE_SPLIT_OVERLAP` | `src/llama-moe-env.cpp:445` |
| `LLAMA_MOE_DECODE_SPLIT_PROFILE` | `src/llama-moe-env.cpp:481` |
| `LLAMA_MOE_DEFAULT_LAYER_WINDOWS` | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:2088` |
| `LLAMA_MOE_DROP_CACHED_EXPERT_PAGES` | `src/llama-moe-env.cpp:406` |
| `LLAMA_MOE_DSP_SLOT_FASTPATH` | `src/llama-moe-env.cpp:407` |
| `LLAMA_MOE_DSP_SLOT_MAP_STAGE2` | `src/llama-moe-env.cpp:416`, `src/llama-moe-env.cpp:419` |
| `LLAMA_MOE_DSP_STAGE2_STREAK` | `src/llama-moe-env.cpp:435`, `src/llama-moe-env.cpp:438` |
| `LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE` | `src/llama-moe-env.cpp:442` |
| `LLAMA_MOE_DUMMY_READ` | `src/llama-moe-env.cpp:655` |
| `LLAMA_MOE_DYNAMIC_WINDOW` | `src/llama-model.cpp:2326`, `tools/server/server-context.cpp:1161`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:3624`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:3195` |
| `LLAMA_MOE_EXPERT_ORDER` | `src/llama-moe-env.cpp` (`llama_moe_env_config::expert_order` / `expert_order_enabled()`) |
| `LLAMA_MOE_FADVISE_RANDOM` | `src/llama-moe-env.cpp:405` |
| `LLAMA_MOE_GLOBAL_FLOOR` | `src/llama-moe-env.cpp:551` |
| `LLAMA_MOE_GLOBAL_POOL` | `src/llama-moe-env.cpp:549`, `src/llama-moe-env.cpp:550` |
| `LLAMA_MOE_GLOBAL_PRESSURE` | `src/llama-moe-env.cpp:562` |
| `LLAMA_MOE_GLOBAL_SPARE_SLOTS` | `src/llama-moe-env.cpp:556` |
| `LLAMA_MOE_HANDOFF_TRACE` | `src/llama-moe-env.cpp:645` |
| `LLAMA_MOE_HANDOFF_TRACE_CAPACITY` | `src/llama-moe-env.cpp:646` |
| `LLAMA_MOE_IO_AIO` | `src/llama-moe-env.cpp:337` |
| `LLAMA_MOE_IO_CHUNK_STEAL` | `src/llama-moe-env.cpp:327` |
| `LLAMA_MOE_IO_DEMAND_PRIORITY` | `src/llama-moe-env.cpp:338` |
| `LLAMA_MOE_IO_NICE` | `src/llama-moe-env.cpp:342`, `src/llama-moe-env.cpp:345`, `src/llama-thread-affinity.h:96` |
| `LLAMA_MOE_IO_POOL` | `src/llama-moe-env.cpp:309` |
| `LLAMA_MOE_IO_SUBEXPERT_SPLIT` | `src/llama-moe-env.cpp:324` |
| `LLAMA_MOE_IO_ZEROCOPY_DIRECT` | `src/llama-moe-env.cpp:323` |
| `LLAMA_MOE_L0_LUT_PREFETCH` | `src/llama-moe-lookahead-momentum.h:105` |
| `LLAMA_MOE_LAYER_WINDOWS` | `src/llama-model.cpp:2423`, `src/llama-model.cpp:3643`, `src/llama-moe-env.cpp:301` |
| `LLAMA_MOE_LIVE_UNION` | `src/llama-moe-env.cpp:352` |
| `LLAMA_MOE_LOG_EVERY_STEP` | `src/llama-moe-env.cpp:649` |
| `LLAMA_MOE_LOOKAHEAD_ADAPTIVE` | `src/llama-moe-env.cpp:363` |
| `LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY` | `src/llama-moe-env.cpp:367` |
| `LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW` | `src/llama-moe-env.cpp:365` |
| `LLAMA_MOE_LOOKAHEAD_HORIZON` | `src/llama-moe-env.cpp:362` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM` | `src/llama-moe-lookahead-momentum.h:100` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_FULL` | `src/llama-moe-lookahead-momentum.h:256` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_GDN` | `src/llama-moe-lookahead-momentum.h:255` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY` | `src/llama-moe-lookahead-momentum.h:257` |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` | `src/llama-model.cpp:2452`, `src/llama-moe-env.cpp:356`, `src/llama-moe-env.cpp:357` |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | `src/llama-model.cpp:2455`, `src/llama-moe-env.cpp:358` |
| `LLAMA_MOE_MATMUL_SPLIT` | `src/llama-moe-env.cpp:384` |
| `LLAMA_MOE_MERGE_MAX_EXPERTS` | `src/llama-moe-env.cpp:399` |
| `LLAMA_MOE_MERGE_PREFETCH` | `src/llama-moe-env.cpp` (`llama_moe_env_config::merge_prefetch`), `src/llama-moe-prefetch-merge.h:47` (standalone helper) |
| `LLAMA_MOE_MERGE_READS` | `src/llama-moe-env.cpp:395`, `src/llama-moe-env.cpp:396` |
| `LLAMA_MOE_MERGE_SCRATCH_MB` | `src/llama-moe-env.cpp:401` |
| `LLAMA_MOE_NO_OWN_ALLOC` | `src/llama-model.cpp:1883` |
| `LLAMA_MOE_OWNERSHIP_GROUP` | `src/llama-moe-env.cpp:387`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1901` |
| `LLAMA_MOE_PARK_WINDOW` | `src/llama-moe-env.cpp:390` |
| `LLAMA_MOE_PHASE_REUSE` | `src/llama-model.cpp:2309` |
| `LLAMA_MOE_PIN_NON_PRIME` | `src/llama-moe-env.cpp:341`, `src/llama-moe-env.cpp:344`, `src/llama-thread-affinity.h:84`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:113` |
| `LLAMA_MOE_PREFETCH_CANCEL_STALE` | `src/llama-moe-env.cpp:339` |
| `LLAMA_MOE_PREFETCH_MAX_ROWS` | `src/llama-moe-env.cpp:382` |
| `LLAMA_MOE_PREFETCH_QUEUE` | `src/llama-moe-env.cpp:373` |
| `LLAMA_MOE_PREFETCH_READ` | `src/llama-moe-env.cpp:369` |
| `LLAMA_MOE_PREFETCH_REFRESH` | `src/llama-moe-env.cpp:354`, `src/llama-moe-env.cpp:711` |
| `LLAMA_MOE_PREFETCH_TIMING` | `src/llama-moe-env.cpp:647` |
| `LLAMA_MOE_PREFETCH_TRACE` | `src/llama-moe-env.cpp:648` |
| `LLAMA_MOE_PREFETCH_UNIFIED` | `src/llama-moe-env.cpp:383` |
| `LLAMA_MOE_PREFETCH_WORKERS` | `src/llama-moe-env.cpp:378` |
| `LLAMA_MOE_PREFILL_ADAPTIVE_IO` | `src/llama-moe-env.cpp:482` |
| `LLAMA_MOE_PREFILL_BANKS` | `src/llama-model.cpp:2344` |
| `LLAMA_MOE_PREFILL_DEC_RAM_HIT` | `src/llama-moe-env.cpp:459` |
| `LLAMA_MOE_PREFILL_DELTA_PREALLOC` | `src/llama-moe-env.cpp:483` |
| `LLAMA_MOE_PREFILL_MAX_RUN_EXP` | `src/llama-moe-env.cpp:500` |
| `LLAMA_MOE_PREFILL_MAX_RUN_MB` | `src/llama-moe-env.cpp:501` |
| `LLAMA_MOE_PREFILL_PF_BUDGET` | `src/llama-moe-env.cpp:461` |
| `LLAMA_MOE_PREFILL_PREFETCH` | `src/llama-moe-env.cpp:457` |
| `LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS` | `src/llama-moe-config.h:102`, `src/llama-moe-env.cpp:484` |
| `LLAMA_MOE_PREFILL_PREFETCH_TOPK` | `src/llama-moe-env.cpp:492` |
| `LLAMA_MOE_PREFILL_PROFILE` | `src/llama-moe-env.cpp:479` |
| `LLAMA_MOE_PREFILL_SORT_READS` | `src/llama-moe-env.cpp:478` |
| `LLAMA_MOE_PREFILL_SPLIT` | `src/llama-moe-env.cpp:458` |
| `LLAMA_MOE_PREFILL_WARM_PACE_US` | `src/llama-moe-env.cpp:511` |
| `LLAMA_MOE_PREFILL_WARM_RANK_FIRST` | `src/llama-moe-env.cpp:507` |
| `LLAMA_MOE_PREFILL_WARM_ROWS` | `src/llama-moe-env.cpp:503`, `tools/server/server-context.cpp:3339` |
| `LLAMA_MOE_PREFILL_WARM_THREADS` | `src/llama-moe-env.cpp:508` |
| `LLAMA_MOE_PREFILL_ZERO_COPY` | `src/llama-moe-env.cpp:502` |
| `LLAMA_MOE_PREWARM` | `src/llama-moe-env.cpp:391` |
| `LLAMA_MOE_PREWARM_PIN` | `src/llama-moe-env.cpp:392` |
| `LLAMA_MOE_PROGRESSIVE_BOOT` | `src/llama-moe-env.cpp:525`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1907` |
| `LLAMA_MOE_READ_DELAY_US` | `src/llama-moe-env.cpp:662` |
| `LLAMA_MOE_RESIZE_PROFILE` | `src/llama-moe-env.cpp:190`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:675`, `ggml/src/ggml-hexagon/ggml-hexagon.cpp:84` |
| `LLAMA_MOE_SHARED_DECODE` | `src/llama-model.cpp:1079` |
| `LLAMA_MOE_SHARED_PF_DEC_POOL` | `src/llama-model.cpp:2319`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1247`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1495` |
| `LLAMA_MOE_SHRUNK_DRAFT_NMAX` | `tools/server/server-context.cpp:3587` |
| `LLAMA_MOE_SHRUNK_DRAFT_PMIN` | `tools/server/server-context.cpp:3581` |
| `LLAMA_MOE_SHRUNK_PF_CAP` | `src/llama-moe-env.cpp:393` |
| `LLAMA_MOE_SIGSEGV_BT` | `src/llama-moe-env.cpp:644` |
| `LLAMA_MOE_SKIP_READ` | `src/llama-moe-env.cpp:657` |
| `LLAMA_MOE_SPEC_DEMOTE` | `src/llama-moe-env.cpp:394` |
| `LLAMA_MOE_SWEEP` | `src/llama-moe-env.cpp:650` |
| `LLAMA_MOE_TIMING` | `src/llama-moe-env.cpp:618` |
| `LLAMA_MOE_VERIFY_CRC` | `src/llama-moe-env.cpp:652` |
| `LLAMA_MOE_VERIFY_CRC_ONCE` | `src/llama-moe-env.cpp:653` |
| `LLAMA_MOE_VERIFY_SLOT` | `src/llama-moe-env.cpp:651`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:799` |
| `LLAMA_MOE_WINDOW_MAX_ROWS` | `src/llama-moe-env.cpp:302` |

### MoE Fault-Injection & Deterministic Test Hooks (21)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_MOE_TEST_BUSY` | `src/llama-moe-env.cpp:665` |
| `LLAMA_MOE_TEST_CLASSES` | `src/llama-moe-env.cpp:672` |
| `LLAMA_MOE_TEST_CLOCK_MS` | `src/llama-moe-env.cpp:194` |
| `LLAMA_MOE_TEST_FAIL_ARENA` | `src/llama-moe-env.cpp:221` |
| `LLAMA_MOE_TEST_FAIL_ARENA_RESIZE` | `src/llama-moe-env.cpp:218` |
| `LLAMA_MOE_TEST_FAIL_BIND` | `src/llama-moe-env.cpp:226` |
| `LLAMA_MOE_TEST_FAIL_CHUNK_MAP` | `src/llama-moe-env.cpp:230` |
| `LLAMA_MOE_TEST_FAIL_K8_MAP` | `src/llama-moe-env.cpp:234`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:678`, `ggml/src/ggml-hexagon/ggml-hexagon.cpp:6226` |
| `LLAMA_MOE_TEST_FAIL_POOL_PUBLISH` | `src/llama-moe-env.cpp:667` |
| `LLAMA_MOE_TEST_FAIL_POOL_UNMAP` | `src/llama-moe-env.cpp:238` |
| `LLAMA_MOE_TEST_FORCE_CHUNK_SHORTAGE` | `src/llama-moe-env.cpp:242` |
| `LLAMA_MOE_TEST_LIVE_TRIM` | `src/llama-moe-env.cpp:666` |
| `LLAMA_MOE_TEST_MEMAVAIL_KB` | `src/llama-context.cpp:6848`, `src/llama-moe-env.cpp:208` |
| `LLAMA_MOE_TEST_NOW_MS` | `src/llama-context.cpp:6836` |
| `LLAMA_MOE_TEST_RECLAIM_MODE` | `src/llama-moe-env.cpp:668` |
| `LLAMA_MOE_TEST_UNMAP_FAIL` | `src/llama-moe-env.cpp:259` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_GROUP` | `src/llama-moe-env.cpp:279` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_LEAF` | `src/llama-moe-env.cpp:263` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_PART` | `src/llama-moe-env.cpp:271` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_PERSIST` | `src/llama-moe-env.cpp:287` |
| `LLAMA_MOE_TEST_UNMAP_PASSES` | `src/llama-moe-env.cpp:250` |

### Speculative Decoding, Adaptive Length, N-Gram & DFlash Switches (59 — Consolidated in `common/common-runtime-config.h` #287 / `tools/server/server-runtime-config.h` #284)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_A4_ALLOW_HTP_POOL` | `common/speculative.cpp:1296`, `common/speculative.cpp:1558` |
| `LLAMA_A4_GUARD_LOG` | `common/speculative.cpp:1280` |
| `LLAMA_A4_GUARD_TAU` | `common/speculative.cpp:1288` |
| `LLAMA_A4_POOL_STATIC` | `common/speculative.cpp:2395` |
| `LLAMA_A4_RESYNC_AFTER_REJECT` | `common/speculative.cpp:1272` |
| `LLAMA_A4_RS_SEQ` | `common/common.h:533`, `common/speculative.cpp:1585` |
| `LLAMA_AUX_TOPK_DEV` | `common/speculative.cpp:1606` |
| `LLAMA_AUX_TOPK_HOST` | `common/speculative.cpp:1610` |
| `LLAMA_DFLASH_CAUSAL` | `common/speculative.cpp:1411` |
| `LLAMA_DFLASH_DEFER_PROCESS` | `common/speculative.cpp:1674` |
| `LLAMA_DFLASH_FUSED_INJECT` | `common/speculative.cpp:1672` |
| `LLAMA_DFLASH_SWA_SKIP` | `tools/server/server-context.cpp:4463` |
| `LLAMA_DRAFT_MAX_CTX` | `tools/server/server-context.cpp:1625`, `common/speculative.cpp:263` |
| `LLAMA_DSPARK_A4_DEV_POOL` | `common/speculative.cpp:1535` |
| `LLAMA_DSPARK_MEDIA_FEATURES` | `common/speculative.cpp:1897` |
| `LLAMA_DSPARK_TARGET_POSITIONS` | `common/speculative.cpp:2662` |
| `LLAMA_SPEC_A4_STATS` | `common/speculative.cpp:1569` |
| `LLAMA_SPEC_A4_TIMING` | `common/speculative.cpp:1572` |
| `LLAMA_SPEC_ADAPTIVE` | `common/speculative.cpp:1680`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1583` |
| `LLAMA_SPEC_ADAPTIVE_LEN` | `common/speculative-adaptive.h:339` |
| `LLAMA_SPEC_ADAPTIVE_LEN_BUCKETS` | `common/speculative-adaptive.h:363` |
| `LLAMA_SPEC_ADAPTIVE_LEN_MAX` | `common/speculative-adaptive.h:346` |
| `LLAMA_SPEC_ADAPTIVE_LEN_MIN` | `common/speculative-adaptive.h:343` |
| `LLAMA_SPEC_ADAPTIVE_LEN_P_MIN` | `common/speculative-adaptive.h:350` |
| `LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST` | `common/speculative-adaptive.h:354` |
| `LLAMA_SPEC_ADAPTIVE_LEN_TEMP` | `common/speculative-adaptive.h:358` |
| `LLAMA_SPEC_DDTREE` | `common/speculative-ddtree.h:120` |
| `LLAMA_SPEC_DDTREE_MAX_DEPTH` | `common/speculative-ddtree.h:130` |
| `LLAMA_SPEC_DDTREE_MIN_PROB` | `common/speculative-ddtree.h:137` |
| `LLAMA_SPEC_DDTREE_ROWS` | `common/speculative-ddtree.h:124` |
| `LLAMA_SPEC_DDTREE_TEMP` | `common/speculative-ddtree.h:134` |
| `LLAMA_SPEC_DDTREE_TOPK` | `common/speculative-ddtree.h:127` |
| `LLAMA_SPEC_IO_ADAPTIVE` | `common/speculative-adaptive.h:617` |
| `LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN` | `common/speculative-adaptive.h:627` |
| `LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT` | `common/speculative-adaptive.h:635` |
| `LLAMA_SPEC_IO_ADAPTIVE_HYST` | `common/speculative-adaptive.h:631` |
| `LLAMA_SPEC_IO_ADAPTIVE_MIN` | `common/speculative-adaptive.h:624` |
| `LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP` | `common/speculative-adaptive.h:639` |
| `LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP` | `common/speculative-adaptive.h:620` |
| `LLAMA_SPEC_MARGIN_DBG` | `common/speculative.cpp:2553`, `common/speculative.cpp:2854`, `common/speculative.cpp:2856` |
| `LLAMA_SPEC_NGRAM_AMBIG_MIN` | `common/speculative-ngram.h:151` |
| `LLAMA_SPEC_NGRAM_COOLDOWN` | `common/speculative-ngram.h:164` |
| `LLAMA_SPEC_NGRAM_INFLATED_MAX_DRAFT` | `common/speculative-ngram.h:182` |
| `LLAMA_SPEC_NGRAM_K0_FALLBACK` | `common/speculative-ngram.h:185` |
| `LLAMA_SPEC_NGRAM_LONG_CTX_AMBIG_MIN` | `common/speculative-ngram.h:179` |
| `LLAMA_SPEC_NGRAM_LONG_CTX_KV` | `common/speculative-ngram.h:173` |
| `LLAMA_SPEC_NGRAM_LONG_CTX_MIN` | `common/speculative-ngram.h:176` |
| `LLAMA_SPEC_NGRAM_MAX_COOLDOWN` | `common/speculative-ngram.h:167` |
| `LLAMA_SPEC_NGRAM_MAX_DRAFT` | `common/speculative-ngram.h:157` |
| `LLAMA_SPEC_NGRAM_MAX_GRAM` | `common/speculative-ngram.h:148` |
| `LLAMA_SPEC_NGRAM_MIN` | `common/speculative-ngram.h:145` |
| `LLAMA_SPEC_NGRAM_MIN_DRAFT` | `common/speculative-ngram.h:154` |
| `LLAMA_SPEC_NGRAM_NEURAL_HI_AMBIG_MIN` | `common/speculative-ngram.h:196` |
| `LLAMA_SPEC_NGRAM_NEURAL_HI_MIN` | `common/speculative-ngram.h:193` |
| `LLAMA_SPEC_NGRAM_NEURAL_HI_PGEO` | `common/speculative-ngram.h:189` |
| `LLAMA_SPEC_NGRAM_PREMATCH` | `common/speculative-ngram.h:141` |
| `LLAMA_SPEC_NGRAM_UNIQUE` | `common/speculative-ngram.h:170` |
| `LLAMA_SPEC_NGRAM_WINDOW` | `common/speculative-ngram.h:160` |
| `LLAMA_SPEC_PROBE` | `tools/server/server-context.cpp:68` |

### KV Cache, QSA Indexing & Snapshot Switches (19)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_KVSNAP_DIR` | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:349` |
| `LLAMA_KV_CACHE_DEBUG` | `src/llama-kv-cache.cpp:541` |
| `LLAMA_KV_FIRST_PRESSURE` | `src/llama-context.cpp:7374` |
| `LLAMA_KV_OFFLOAD_ALL_ARCH` | `src/llama-context.cpp:6938`, `src/llama-context.cpp:7506` |
| `LLAMA_KV_OFFLOAD_BLOCK_TOKENS` | `src/llama-kv-cache.cpp:4875` |
| `LLAMA_KV_OFFLOAD_CHUNK_KB` | `src/llama-qwen4-kv-streamer.cpp:1528` |
| `LLAMA_KV_OFFLOAD_FORCE_MODE` | `src/llama-context.cpp:7481`, `src/llama-context.cpp:7515` |
| `LLAMA_KV_OFFLOAD_IDLE_COMPACT` | `src/llama-context.cpp:7126` |
| `LLAMA_KV_OFFLOAD_IO_THREADS` | `src/llama-qwen4-kv-streamer.cpp:1509` |
| `LLAMA_KV_OFFLOAD_MIN_BYTES` | `src/llama-context.cpp:7529` |
| `LLAMA_KV_OFFLOAD_MIN_MB` | `src/llama-context.cpp:7532` |
| `LLAMA_KV_OFFLOAD_MIN_TOKENS` | `src/llama-context.cpp:7537` |
| `LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS` | `src/llama-context.cpp:2859` |
| `LLAMA_KV_PAGED` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:1625`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1523` |
| `LLAMA_KV_PAGED_BLOCK_SIZE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:1626`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1524` |
| `LLAMA_KV_PAGED_INIT_PAGES` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:1627`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1525` |
| `LLAMA_QSA_BLK_CACHE` | `src/llama-memory-hybrid-idx.cpp:437` |
| `LLAMA_QSA_BLK_CACHE_TYPE` | `src/llama-memory-hybrid-idx.cpp:443` |
| `LLAMA_QSA_BLOCK_TOPK` | `src/models/qwen4exp.cpp:819` |

### Core Runtime, Qwen4 Execution & Graph Diagnostics (28 — Consolidated in `src/llama-model-config.h` #283 / `llama-context-config.h` #269 / `llama-kv-config.h` #276)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_ATTN_ROT_DISABLE` | `src/llama-kv-cache.cpp:492` |
| `LLAMA_BATCH_DEBUG` | `src/llama-batch.cpp:13` |
| `LLAMA_ELASTIC_COMPUTE_UBATCH` | `src/llama-context.cpp:611` |
| `LLAMA_GDN_DEFERRED_COMMIT` | `src/llama-memory-recurrent.cpp:87`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1855` |
| `LLAMA_GRAPH_CACHE_SIZE` | `src/llama-context.cpp:348` |
| `LLAMA_GRAPH_INPUT_DEBUG` | `src/llama-graph.h:92` |
| `LLAMA_GRAPH_RESULT_DEBUG` | `src/llama-graph.cpp:951` |
| `LLAMA_GRAPH_REUSE_DISABLE` | `src/llama-context.cpp:341` |
| `LLAMA_LONG_CTX_UBATCH_CAP` | `src/llama-context.cpp:627` |
| `LLAMA_Q4_CKPT_TRACE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:769` |
| `LLAMA_Q4_DFLASH_SEL_CPU` | `src/llama-context.cpp:2624`, `src/llama-model.cpp:1859`, `src/models/dflash.cpp:934`, `src/models/dflash.cpp:1202` |
| `LLAMA_Q4_DFLASH_SLICE_OPT` | `src/models/dflash.cpp:1440` |
| `LLAMA_Q4_DFLASH_SYNC_SCOPE` | `src/llama-context.cpp:159`, `src/models/dflash.cpp:489`, `src/models/dflash.cpp:945`, `src/models/dflash.cpp:1186`, `src/models/dflash.cpp:1536`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:798` |
| `LLAMA_Q4_FUSED_RS_VERIFY` | `src/llama-memory-recurrent.cpp:124`, `src/models/delta-net-base.cpp:969`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:782` |
| `LLAMA_Q4_GDN_DIRECT_SLOT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h:195` |
| `LLAMA_Q4_GDN_FP16_SNAP` | `src/llama-memory-recurrent.cpp:112` |
| `LLAMA_Q4_HC_FUSED` | `src/models/qwen4exp.cpp:322`, `src/models/qwen4exp.cpp:398` |
| `LLAMA_Q4_HC_GROUP_NORM` | `src/q4-hc-norm-probe.h:55`, `src/models/qwen4exp.cpp:324`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:783` |
| `LLAMA_Q4_PIN_KV_WIDTH` | `src/llama-kv-cache.cpp:2227` |
| `LLAMA_Q4_RS_HOST_BUFFER` | `src/llama-memory-recurrent.cpp:231`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:802` |
| `LLAMA_Q4_RS_ROWS` | `src/llama-kv-cache.cpp:2236`, `tools/server/server-context.cpp:5031`, `common/sampling.cpp:299`, `common/speculative.cpp:1670`, `common/speculative.cpp:2089` |
| `LLAMA_Q4_TARGET_SYNC_SCOPE` | `src/llama-context.cpp:2705`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:784` |
| `LLAMA_QWEN4_KV_QSA_CACHE_MB` | `src/llama-kv-cache.cpp:4886`, `src/llama-qwen4-kv-streamer.cpp:1494` |
| `LLAMA_QWEN4_PLE_HOIST` | `src/llama-context.cpp:2709`, `src/models/qwen4exp.cpp:432`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:822` |
| `LLAMA_QWEN4_PLE_PREFETCH` | `src/models/qwen4exp.cpp:2560`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:821` |
| `LLAMA_QWEN4_RS` | `src/llama-context.cpp:102`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:766` |
| `LLAMA_STATE_IO_DROP_CACHE` | `src/llama-context.cpp:6060` |
| `LLAMA_STATE_IO_THREADS` | `src/llama-context.cpp:5338` |

### Server, Android JNI & Multimodal Runtime Switches (19 — Consolidated in `tools/server/server-runtime-config.h` #284 / `Android-App/.../android_env_guard.h` #285)

| Variable | Read Sites (Owner) |
| --- | --- |
| `AIP_HEALTH_ROUTE` | `tools/server/server-http.cpp:69` |
| `AIP_HTTP_PORT` | `tools/server/server-http.cpp:71` |
| `AIP_MODE` | `tools/server/server-http.cpp:68` |
| `AIP_PREDICT_ROUTE` | `tools/server/server-http.cpp:70` |
| `IMAGEGEN_VAE_TILING` | `Android-App/MobiInfer-Android/app/src/main/cpp/image_jni.cpp:295` |
| `KMP_BLOCKTIME` | `tools/server/server-android.cpp:50` |
| `LLAMA_APP_CMD` | `tools/server/server-models.cpp:166` |
| `LLAMA_MEDIA_MARKER` | `tools/server/server-common.cpp:90` |
| `LLAMA_PROFILE_TARGET` | `tools/server/server-context.cpp:4537` |
| `LLAMA_SERVER_DECODE_CHECKPOINT_STEP` | `tools/server/server-context.cpp:3493` |
| `LLAMA_SERVER_ROUTER_PORT` | `tools/server/server-models.cpp:1059` |
| `LLAMA_SERVER_SLOTS_DEBUG` | `tools/server/server-context.cpp:1851`, `tools/server/server.cpp:2565` |
| `LLAMA_THERMAL_GUARD_MIN_TOKENS` | `tools/server/server-thermal-guard.h:50` |
| `LLAMA_THERMAL_GUARD_POLL_MS` | `tools/server/server-thermal-guard.h:57` |
| `LLAMA_TRACE` | `src/llama-model-loader.cpp:549`, `src/llama-model-loader.cpp:550`, `tools/server/server-context.cpp:1842`, `common/speculative.cpp:4056` |
| `MB_MEDIA_EMBD_BATCH` | `tools/server/server-context.cpp:3200` |
| `MOBIINFER_HTP_SESSIONS` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:145` |
| `MOBIINFER_LOW_VMEM` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:364` |
| `MOBIINFER_TIGHT_VMEM` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:348` |

### Upstream / Standard Platform Environment Variables (10)

| Variable | Read Sites (Owner) |
| --- | --- |
| `HF_ENDPOINT` | `common/common.cpp:1440` |
| `HOME` | `common/common.cpp:998`, `common/common.cpp:999`, `common/common.cpp:1014` |
| `LLGUIDANCE_LOG_LEVEL` | `common/llguidance.cpp:21` |
| `LOCALAPPDATA` | `common/common.cpp:1016` |
| `MODEL_ENDPOINT` | `common/common.cpp:1438` |
| `NO_COLOR` | `common/common.cpp:1085` |
| `Q4_IO_APK_SHA` | `src/llama-moe-env.cpp:640` |
| `TERM` | `common/common.cpp:1092` |
| `TMPDIR` | `src/llama-context.cpp:6906` |
| `XDG_CACHE_HOME` | `common/common.cpp:996`, `common/common.cpp:997` |

## Tier C — Deprecated / Legacy Dead Candidates (Phase-3 Removal Inventory)

These variables are either superseded aliases, tied to retired MoE memory-management experiments (`has_legacy_paging_blocker()` / `reject_inert_slot_manager_env()`), or one-off bring-up bisection probes. Exact `file:line` read sites are recorded below to enable safe, auditable removal in subsequent cleanup phases.

### Deprecated Aliases (2)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `GGML_HEXAGON_NDEV` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:709` | Replaced by `GGML_HEXAGON_DEVICES` (emits deprecation warning at init). |
| `GGML_HEXAGON_Q2K_4ROW` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:569` | Replaced by `GGML_HEXAGON_4ROW` (emits deprecation warning when used alone). |

### Superseded Legacy MoE Slab / FixedVA / K8 / Baseless Backends (26)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `LLAMA_MOE_BASELESS_DIRECT` | `src/llama-moe-env.cpp:614` | Legacy baseless direct-read toggle. |
| `LLAMA_MOE_BASELESS_POOL` | `src/llama-model.cpp:2364`, `src/llama-model.cpp:3370`, `src/llama-moe-env.cpp:612`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1317` | Legacy baseless pool experiment; superseded by chunk pager. |
| `LLAMA_MOE_BASELESS_PREFETCH` | `src/llama-moe-env.cpp:615` | Legacy baseless prefetch toggle. |
| `LLAMA_MOE_BASELESS_RESERVE` | `src/llama-moe-env.cpp:613` | Legacy baseless slot reserve. |
| `LLAMA_MOE_FIXEDVA_LAYERS` | `src/llama-moe-env.cpp:580` | Legacy fixed-VA pinning layer list; superseded by elastic/chunk mappings. |
| `LLAMA_MOE_FIXEDVA_STRICT` | `src/llama-moe-env.cpp:581` | Legacy fixed-VA strict mode. |
| `LLAMA_MOE_K8_BACKINGS` | `src/llama-moe-env.cpp:570`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:769`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1948` | Legacy K8 multi-backing VA scheme; superseded by chunk pager. |
| `LLAMA_MOE_K8_EXTENDED_BACKINGS` | `src/llama-moe-env.cpp:571` | Legacy K8 extended backing count. |
| `LLAMA_MOE_K8_LAYER` | `src/llama-moe-env.cpp:579` | Legacy K8 single-layer selector. |
| `LLAMA_MOE_K8_LAYERS` | `src/llama-moe-env.cpp:577` | Legacy K8 layer list. |
| `LLAMA_MOE_K8_PREMAP` | `src/llama-moe-env.cpp:572`, `src/llama-moe-env.cpp:699` | Legacy K8 pre-mapping switch. |
| `LLAMA_MOE_K8_RECLAIM` | `src/llama-moe-env.cpp:573`, `src/llama-moe-env.cpp:574` | Legacy K8 reclaim (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_K8_SPLIT_LAYERS` | `src/llama-moe-env.cpp:578` | Legacy K8 split-layer selector. |
| `LLAMA_MOE_K8_VIEW` | `src/llama-moe-env.cpp:575`, `src/llama-moe-env.cpp:576` | Legacy K8 view mode (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_EXPERIMENT` | `src/llama-moe-env.cpp:582`, `src/llama-moe-env.cpp:583`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1271` | Legacy slab backend (`has_legacy_paging_blocker()` in `llama-moe-env.cpp`). |
| `LLAMA_MOE_SLAB_FALLBACK_W` | `src/llama-moe-env.cpp:584` | Legacy slab fallback window; superseded by chunk pager / unified MoE pool. |
| `LLAMA_MOE_SLAB_POOL` | `src/llama-moe-env.cpp:587`, `src/llama-moe-env.cpp:588` | Legacy slab pool switch (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_POOL_BUDGET_MB` | `src/llama-moe-env.cpp:610`, `src/llama-moe-env.cpp:611` | Legacy slab pool budget (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_POOL_PREALLOC` | `src/llama-moe-env.cpp:607`, `src/llama-moe-env.cpp:606` | Legacy slab prealloc (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_POOL_PRELOW_MB` | `src/llama-moe-env.cpp:591` | Legacy slab low-watermark threshold. |
| `LLAMA_MOE_SLAB_POOL_TRIM_MB` | `src/llama-moe-env.cpp:603` | Legacy slab trim step. |
| `LLAMA_MOE_SLAB_PROFILE` | `src/llama-moe-env.cpp:589`, `src/llama-moe-env.cpp:590` | Legacy slab profiler (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_RESTORE_DELAY_MS` | `src/llama-moe-env.cpp:600` | Legacy slab restore delay. |
| `LLAMA_MOE_SLAB_RESTORE_GAP_MS` | `src/llama-moe-env.cpp:597` | Legacy slab restore gap. |
| `LLAMA_MOE_SLAB_RESTORE_STEP_MB` | `src/llama-moe-env.cpp:594` | Legacy slab restore step. |
| `LLAMA_MOE_VERIFY_SLAB_RELEASE` | `src/llama-moe-env.cpp:654` | Legacy slab release verifier. |

### Inert / Rejected Legacy Slot-Manager Controls (6)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `LLAMA_MOE_EVICT` | `src/llama-moe-env.cpp:349`, `src/llama-moe-env.cpp:953` | Legacy eviction policy override rejected under shared decode. |
| `LLAMA_MOE_EVICT_LAYERS` | `src/llama-moe-env.cpp:350`, `src/llama-moe-env.cpp:957` | Legacy per-layer eviction override rejected under shared decode. |
| `LLAMA_MOE_EXPERT_IO_BUDGET` | `src/llama-moe-env.cpp:355`, `src/llama-moe-env.cpp:961` | Legacy per-step IO budget rejected under shared decode. |
| `LLAMA_MOE_EXPERT_READY` | `src/llama-moe-env.cpp:347`, `src/llama-moe-env.cpp:949` | Rejected under `LLAMA_MOE_SHARED_DECODE=1` (`reject_inert_slot_manager_env()`). |
| `LLAMA_MOE_PF_PROBATION` | `src/llama-moe-env.cpp:351`, `src/llama-moe-env.cpp:703`, `src/llama-moe-env.cpp:965`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1926` | Legacy prefetch probation toggle rejected under shared decode. |
| `LLAMA_MOE_PREFETCH_H1_FRONT` | `src/llama-moe-env.cpp:353`, `src/llama-moe-env.cpp:707`, `src/llama-moe-env.cpp:968` | Legacy H1 front-queue toggle rejected under shared decode. |

### One-Off Bring-Up / Numerical Bisection Probes (Retirement Candidates) (36)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `LLAMA_A4_FAKEGATHER` | `src/models/dflash.cpp:1420` | One-off DFlash fake-gather bisection toggle. |
| `LLAMA_A4_FORCE_POOL_CYCLE` | `common/speculative.cpp:2279` | Fault-injection / cycle forcing for A4 pool bring-up. |
| `LLAMA_A4_FORCE_REJECT_CYCLE` | `common/speculative.cpp:2899` | Fault-injection / reject forcing for A4 bring-up. |
| `LLAMA_A4_GDN_DBG` | `src/llama-memory-recurrent.cpp:24` | One-off GDN debug print toggle. |
| `LLAMA_A4_STATE_HASH` | `common/speculative.cpp:2438`, `common/speculative.cpp:2557` | One-off speculative state-hash verification probe. |
| `LLAMA_FW_PROBE` | `src/llama-context.cpp:2434` | One-off forward-pass probe. |
| `LLAMA_FW_PROBE_SYNC` | `src/llama-context.cpp:2438` | One-off forward-pass sync probe. |
| `LLAMA_Q4_A4_FORCE` | `common/q4-diag.h:116` | One-off Qwen4 A4 rollback investigation toggle. |
| `LLAMA_Q4_APK_SHA256` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:834` | Probe metadata tag bridged from Android debug property. |
| `LLAMA_Q4_BOUNDARY_OP_MASK` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:447`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:801` | Diagnostic DFlash DSP boundary op bitmask probe. |
| `LLAMA_Q4_DSP_BOUNDARY` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:439`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:800` | Diagnostic DFlash DSP boundary probe mode. |
| `LLAMA_Q4_DSP_PROFILE_PATH` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:681` | Raw per-op TSV dump path for Qwen4 DSP investigation. |
| `LLAMA_Q4_FA_FIXED_BC` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:689`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:791` | Single-shape (`Qcur-*`, DK=256) FlashAttention Bc=128 bisection probe. |
| `LLAMA_Q4_FA_NUMERICS` | `src/q4-fa-numerics.h:13`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:685`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:792` | Single-shape (`Qcur-3`) FlashAttention numerical capture probe. |
| `LLAMA_Q4_FA_NUMERICS_DIR` | `src/q4-fa-numerics.h:27` | Output directory for `LLAMA_Q4_FA_NUMERICS`. |
| `LLAMA_Q4_FORCE_CKPT` | `common/q4-diag.h:108` | One-off checkpoint-vs-ring bisection probe. |
| `LLAMA_Q4_GDN_STATE_DIR` | `src/q4-gdn-state-probe.h:48` | Output directory for GDN state dump probe. |
| `LLAMA_Q4_GDN_STATE_DUMP` | `src/q4-gdn-state-probe.h:17`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:807` | One-off GDN state dump probe. |
| `LLAMA_Q4_HC_NORM_DIR` | `src/q4-hc-norm-probe.h:23` | Output directory for hyper-connection norm dump probe. |
| `LLAMA_Q4_HC_NORM_DUMP` | `src/q4-hc-norm-probe.h:12`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:795` | One-off hyper-connection norm dump probe. |
| `LLAMA_Q4_INDEXER_NUMERICS` | `src/q4-indexer-numerics.h:14`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:693`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:803` | Single-shape (`indexer_k-3`) lightning-indexer numerical probe. |
| `LLAMA_Q4_INDEXER_NUMERICS_DIR` | `src/q4-indexer-numerics.h:30` | Output directory for `LLAMA_Q4_INDEXER_NUMERICS`. |
| `LLAMA_Q4_IO_TIMING` | `src/llama-moe-env.cpp:627`, `src/llama-moe-env.cpp:630`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:811` | One-off Qwen4 IO timing trace switch. |
| `LLAMA_Q4_MODEL_SHA256` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:835` | Probe metadata tag bridged from Android debug property. |
| `LLAMA_Q4_PROBE` | `tools/server/q4-rs-probe.cpp:286`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:830` | Server-side Qwen4 RS probe runner switch. |
| `LLAMA_Q4_PROBE_CASES` | `tools/server/q4-rs-probe.cpp:292`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:831` | Case filter for Qwen4 RS probe runner. |
| `LLAMA_Q4_PROBE_MAX_CASES` | `tools/server/q4-rs-probe.cpp:362` | Case cap for Qwen4 RS probe runner. |
| `LLAMA_Q4_PROBE_REFS` | `tools/server/q4-rs-probe.cpp:270`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:832` | Reference file for Qwen4 RS probe runner. |
| `LLAMA_Q4_PROBE_REPEAT` | `tools/server/q4-rs-probe.cpp:368`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:833` | Repeat count for Qwen4 RS probe runner. |
| `LLAMA_Q4_RS_DUMP` | `src/q4-rs-dump.h:41` | One-off recurrent-state dump switch. |
| `LLAMA_Q4_RS_REPLACEMENT_STEP` | `tools/server/server-context.cpp:5135`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:829` | One-off recurrent-state replacement-step bisection probe. |
| `LLAMA_Q4_RS_SYNC` | `common/q4-diag.h:112` | One-off recurrent-state sync probe. |
| `LLAMA_Q4_TARGET_SYNC_DIR` | `src/llama-context.cpp:2724` | Output directory for target-sync probe dumps. |
| `LLAMA_Q4_TRACE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:774`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:2132` | One-off Qwen4 trace toggle. |
| `MB_DUMP_INP_EMBD` | `src/llama-context.cpp:3751`, `src/llama-graph.cpp:2354` | One-off multimodal input-embedding dump toggle. |
| `MB_TOKEN_EMBD_DEBUG` | `src/llama-model.cpp:2851`, `src/llama-model.cpp:2873` | One-off token-embedding debug log toggle. |
