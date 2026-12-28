# Runtime Environment Variable Reference & Governance

This document is the canonical, mechanically audited inventory of runtime environment variables read across `src/`, `ggml/src/ggml-hexagon/`, `tools/server/`, `common/`, and `Android-App/MobiInfer-Android/app/src/main/cpp/`.

## Inventory Summary

| Tier | Description | Variable Count |
| --- | --- | ---: |
| **Tier A** | Canonical Public / Supported Parameters | **20** |
| **Tier B** | Internal Debug, Tuning & Test Switches (default OFF/auto) | **340** |
| **Tier C** | Deprecated Aliases, Superseded Legacy Backends & Bring-Up Probes (removal candidates) | **70** |
| **Total** | Unique runtime env vars across 5 runtime trees | **430** |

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
| `LLAMA_MOE_IO_THREADS` | int | auto (`4` on Android) | `1..64` | `load_time` | `src/llama-moe-env.cpp` | Worker thread count for asynchronous MoE expert storage I/O. |
| `LLAMA_MOE_CHUNK_PAGING` | bool | `0` | `0` or `1` | `load_time` | `src/llama-moe-env.cpp` | Enables dynamic chunk-paged MoE expert residency pool. |
| `LLAMA_KV_OFFLOAD_DIR` | path | unset (disabled) | writable directory path | `load_time` | `src/llama-context-config.h` | Storage directory for long-context KV cache streaming offload. |
| `LLAMA_KV_STREAMING` | bool | `0` | `0` or `1` | `load_time` | `src/llama-context-config.h` | Enables streaming KV offload for long-context attention. |
| `LLAMA_THERMAL_GUARD` | bool | `1` | `0` or `1` | `load_time` | `tools/server/server-runtime-config.h` (`server-thermal-guard.h`) | Enables thermal throttling guard on mobile/server decode. |
| `ADSP_LIBRARY_PATH` | path list | system / app native lib dir | `;`-separated search directories | `load_time` | `Android-App/.../android_env_guard.h` (`llama_jni.cpp` FastRPC) | Qualcomm FastRPC search path for signed Hexagon DSP skels. |
| `LLAMA_CACHE` | path | platform cache dir | writable directory path | `load_time` | `common/common.cpp` | Overrides local model/artifact cache root directory. |

## Tier B — Internal Debug, Tuning & Test Switches

All Tier B variables default to `OFF` or `auto` and are intended for engineering tuning, profiling, or automated testing rather than end-user configuration. New switches should be added to an existing subsystem config struct rather than raw `getenv()` calls.

> **Consolidation Note**: Per-variable tables below record current verified `file:line` read sites (mechanically refreshed against `dev` `56e9adf6a`). Following Batch #4 consolidation, all MobiInfer-owned variables in these subsystems are read through their respective single-point config owners: `ggml-hexagon-config.h` (#267/#275), `llama-context-config.h` (#269), `llama-kv-config.h` (#276), `llama-moe-env.cpp` (#266/#281), `llama-model-config.h` (#283), `server-runtime-config.h` (#284), `android_env_guard.h` (#274/#285), and `common-runtime-config.h` (#287).

### Hexagon HTP & Graph Allocator Internal Switches (50)

| Variable | Read Sites (Owner) |
| --- | --- |
| `GGML_GALLOCR_FUSION_LAYOUT` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:36` |
| `GGML_GALLOCR_FUSION_SSM_CONV` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:37` |
| `GGML_HEXAGON_4ROW` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:665`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:116` |
| `GGML_HEXAGON_AR_SCATTER` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:719` |
| `GGML_HEXAGON_AR_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:715` |
| `GGML_HEXAGON_COMPILED_BATCH_CACHE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:565` |
| `GGML_HEXAGON_DMA_PACE_AUTO_MAX` | `ggml/src/ggml-hexagon/htp-bw-controller.h:77`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:150` |
| `GGML_HEXAGON_DMA_PACE_AUTO_THRESH` | `ggml/src/ggml-hexagon/htp-bw-controller.h:76`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:151` |
| `GGML_HEXAGON_DMA_PACE_FORCE` | `ggml/src/ggml-hexagon/htp-bw-controller.h:74`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:148`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:801` |
| `GGML_HEXAGON_DMA_PACE_HW_L1` | `ggml/src/ggml-hexagon/htp-bw-controller.h:78`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:152` |
| `GGML_HEXAGON_DMA_PACE_HW_L2` | `ggml/src/ggml-hexagon/htp-bw-controller.h:79`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:153` |
| `GGML_HEXAGON_DMA_PACE_L1` | `ggml/src/ggml-hexagon/htp-bw-controller.h:72`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:146` |
| `GGML_HEXAGON_DMA_PACE_L2` | `ggml/src/ggml-hexagon/htp-bw-controller.h:73`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:147` |
| `GGML_HEXAGON_DMA_PACE_SINGLE_FLIGHT` | `ggml/src/ggml-hexagon/htp-bw-controller.h:75`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:149` |
| `GGML_HEXAGON_ETM` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:570` |
| `GGML_HEXAGON_FA_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:699`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:108` |
| `GGML_HEXAGON_FA_SPLIT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:703` |
| `GGML_HEXAGON_FUSE_ATTN_ROPE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:521` |
| `GGML_HEXAGON_FUSE_QSA_EXPAND_ADD` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:525`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:115` |
| `GGML_HEXAGON_FUSE_ROUTER` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:517` |
| `GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h:248` |
| `GGML_HEXAGON_FUSE_WNORM` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:513` |
| `GGML_HEXAGON_GDN_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:711` |
| `GGML_HEXAGON_GRAPH_CACHE_ENTRIES` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:544` |
| `GGML_HEXAGON_HMX_SMALLM_PIPELINE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:659`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:117` |
| `GGML_HEXAGON_HOSTBUF` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:755` |
| `GGML_HEXAGON_INT_HMX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:611`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:118` |
| `GGML_HEXAGON_INT_HMX_FWHT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:639`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:120` |
| `GGML_HEXAGON_INT_HMX_MOE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:628`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:119` |
| `GGML_HEXAGON_LI_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:707` |
| `GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:691`, `ggml/src/ggml-hexagon/ggml-hexagon-config.h:194` |
| `GGML_HEXAGON_MM_SELECT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:600` |
| `GGML_HEXAGON_MOE_HMX_PIPELINE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h:201` |
| `GGML_HEXAGON_MOE_HMX_SERIAL` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:654` |
| `GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:678`, `ggml/src/ggml-hexagon/ggml-hexagon-config.h:212` |
| `GGML_HEXAGON_NHMX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:592` |
| `GGML_HEXAGON_NHVX` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:588` |
| `GGML_HEXAGON_OPBATCH` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:418` |
| `GGML_HEXAGON_OPBUFSTAT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:538` |
| `GGML_HEXAGON_OPFILTER` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:408`, `src/llama-kv-config.h:230` |
| `GGML_HEXAGON_OPFUSION` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:471`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_registry.h:114`, `src/llama-kv-config.h:228` |
| `GGML_HEXAGON_OPQUEUE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:429` |
| `GGML_HEXAGON_OPTRACE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:442` |
| `GGML_HEXAGON_RTT_TRACE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:760` |
| `GGML_HEXAGON_RTT_TRACE_V2` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:764` |
| `GGML_HEXAGON_RT_REPACK` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:533` |
| `GGML_HEXAGON_TRACE_BUF` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:769` |
| `GGML_HEXAGON_VERBOSE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:413` |
| `GGML_HEXAGON_VTCM_PIN` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:488` |
| `GGML_HEXAGON_VTCM_SIZE` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:596` |

### MoE Runtime, Prefetch & Chunk-Paging Internal Switches (136)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_MOE_ADVANCE_SPARE` | `src/llama-moe-env.cpp:602` |
| `LLAMA_MOE_AUDIT_SPARE` | `src/llama-moe-env.cpp:603` |
| `LLAMA_MOE_AUTO_CHECK_MS` | `tools/server/server-runtime-config.h:147` |
| `LLAMA_MOE_AUTO_COOLDOWN_MS` | `tools/server/server-runtime-config.h:145` |
| `LLAMA_MOE_AUTO_HIGH_MB` | `tools/server/server-runtime-config.h:142` |
| `LLAMA_MOE_AUTO_LOW_MB` | `tools/server/server-runtime-config.h:141` |
| `LLAMA_MOE_AUTO_NEED_MB` | `tools/server/server-runtime-config.h:143` |
| `LLAMA_MOE_AUTO_TARGET` | `tools/server/server-runtime-config.h:148` |
| `LLAMA_MOE_AUTO_WINDOW` | `tools/server/server-runtime-config.h:139` |
| `LLAMA_MOE_BOOT_STEP_CHUNKS` | `src/llama-moe-env.cpp:573`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1628` |
| `LLAMA_MOE_BOOT_WINDOW` | `src/llama-moe-env.cpp:572`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1623` |
| `LLAMA_MOE_CHUNK_BUDGET_CHUNKS` | `src/llama-moe-env.cpp:565`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1667` |
| `LLAMA_MOE_CHUNK_BUDGET_MB` | `src/llama-moe-env.cpp:564`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1648` |
| `LLAMA_MOE_CHUNK_EVICT_WEIGHTS` | `src/llama-moe-env.cpp:608`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1650` |
| `LLAMA_MOE_CHUNK_GROW_BURST` | `src/llama-moe-env.cpp:574` |
| `LLAMA_MOE_CHUNK_GROW_FLOOR_MB` | `src/llama-moe-env.cpp:576` |
| `LLAMA_MOE_CHUNK_GROW_HEADROOM` | `src/llama-moe-env.cpp:577` |
| `LLAMA_MOE_CHUNK_GROW_HIGH_MB` | `src/llama-moe-env.cpp:578`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1734` |
| `LLAMA_MOE_CHUNK_HOT_AGE` | `src/llama-moe-env.cpp:566` |
| `LLAMA_MOE_CHUNK_INLINE_MAP` | `src/llama-moe-env.cpp:580` |
| `LLAMA_MOE_CHUNK_MAP_RESERVE` | `src/llama-moe-env.cpp:582` |
| `LLAMA_MOE_CHUNK_MAX_MAPS` | `src/llama-moe-env.cpp:569` |
| `LLAMA_MOE_CHUNK_NEAR_PREFETCH` | `src/llama-moe-env.cpp:609` |
| `LLAMA_MOE_CHUNK_ONLINE_REBALANCE` | `src/llama-moe-env.cpp` (`llama_moe_env_config::chunk_online_rebalance`) |
| `LLAMA_MOE_CHUNK_OPS_MAX` | `src/llama-moe-env.cpp:568` |
| `LLAMA_MOE_CHUNK_POOL_CHUNKS` | `src/llama-moe-env.cpp:581` |
| `LLAMA_MOE_CHUNK_POOL_CHURN` | `src/llama-moe-env.cpp:590` |
| `LLAMA_MOE_CHUNK_POOL_DEBUG` | `src/llama-moe-env.cpp:589` |
| `LLAMA_MOE_CHUNK_POOL_FLOOR` | `src/llama-moe-env.cpp:586` |
| `LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE` | `src/llama-moe-env.cpp:588` |
| `LLAMA_MOE_CHUNK_POOL_SHARE_SLOTS` | `src/llama-moe-env.cpp:594` |
| `LLAMA_MOE_CHUNK_POOL_TRIM` | `src/llama-moe-env.cpp:584` |
| `LLAMA_MOE_CHUNK_POOL_UNMAP_ONLY` | `src/llama-moe-env.cpp:583` |
| `LLAMA_MOE_CHUNK_PREALLOC` | `src/llama-moe-env.cpp:570`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1607` |
| `LLAMA_MOE_CHUNK_SHRINK_LOW_MB` | `src/llama-moe-env.cpp:579`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1733` |
| `LLAMA_MOE_CHUNK_SLOTS` | `src/llama-moe-env.cpp:563`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:445`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1691` |
| `LLAMA_MOE_CHUNK_TEST_NO_TICK_GROW` | `src/llama-moe-env.cpp:276` |
| `LLAMA_MOE_CHUNK_TICK_MS` | `src/llama-moe-env.cpp:575` |
| `LLAMA_MOE_CHUNK_TRACE` | `src/llama-moe-env.cpp:567` |
| `LLAMA_MOE_DEBUG_PARTS` | `src/llama-moe-env.cpp:674` |
| `LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD` | `src/llama-moe-env.cpp:522` |
| `LLAMA_MOE_DECODE_SPLIT_OVERLAP` | `src/llama-moe-env.cpp:494` |
| `LLAMA_MOE_DECODE_SPLIT_PROFILE` | `src/llama-moe-env.cpp:523` |
| `LLAMA_MOE_DEFAULT_LAYER_WINDOWS` | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1751` (Android-layer debug override) |
| `LLAMA_MOE_DROP_CACHED_EXPERT_PAGES` | `src/llama-moe-env.cpp:484` |
| `LLAMA_MOE_DSP_SLOT_FASTPATH` | `src/llama-moe-env.cpp:485` |
| `LLAMA_MOE_DSP_SLOT_MAP_STAGE2` | `src/llama-moe-env.cpp:487` |
| `LLAMA_MOE_DSP_STAGE2_STREAK` | `src/llama-moe-env.cpp:489` |
| `LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE` | `src/llama-moe-env.cpp:491` |
| `LLAMA_MOE_DUMMY_READ` | `src/llama-moe-env.cpp:686` |
| `LLAMA_MOE_DYNAMIC_WINDOW` | `src/llama-model.cpp:2489`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1819`, `tools/server/server-runtime-config.h:140` |
| `LLAMA_MOE_EXPERT_ORDER` | `src/llama-moe-env.cpp` (`llama_moe_env_config::expert_order` / `expert_order_enabled()`) |
| `LLAMA_MOE_FADVISE_RANDOM` | `src/llama-moe-env.cpp:483` |
| `LLAMA_MOE_GLOBAL_FLOOR` | `src/llama-moe-env.cpp:593` |
| `LLAMA_MOE_GLOBAL_POOL` | `src/llama-moe-env.cpp:591` |
| `LLAMA_MOE_GLOBAL_PRESSURE` | `src/llama-moe-env.cpp:604` |
| `LLAMA_MOE_GLOBAL_SPARE_SLOTS` | `src/llama-moe-env.cpp:598` |
| `LLAMA_MOE_HANDOFF_TRACE` | `src/llama-moe-env.cpp:676` |
| `LLAMA_MOE_HANDOFF_TRACE_CAPACITY` | `src/llama-moe-env.cpp:677` |
| `LLAMA_MOE_IO_AIO` | `src/llama-moe-env.cpp:405` |
| `LLAMA_MOE_IO_CHUNK_STEAL` | `src/llama-moe-env.cpp:402` |
| `LLAMA_MOE_IO_DEMAND_PRIORITY` | `src/llama-moe-env.cpp:406` |
| `LLAMA_MOE_IO_NICE` | `src/llama-moe-env.cpp:410`, `src/llama-thread-affinity.h:100` |
| `LLAMA_MOE_IO_POOL` | `src/llama-moe-env.cpp:383` |
| `LLAMA_MOE_IO_SUBEXPERT_SPLIT` | `src/llama-moe-env.cpp:399` |
| `LLAMA_MOE_IO_ZEROCOPY_DIRECT` | `src/llama-moe-env.cpp:397` |
| `LLAMA_MOE_L0_LUT_PREFETCH` | `src/llama-moe-lookahead-config.h:93` |
| `LLAMA_MOE_LAYER_WINDOWS` | `src/llama-model.cpp:2608`, `src/llama-model.cpp:3952`, `src/llama-moe-env.cpp:375` |
| `LLAMA_MOE_LIVE_UNION` | `src/llama-moe-env.cpp:420` |
| `LLAMA_MOE_LOG_EVERY_STEP` | `src/llama-moe-env.cpp:680` |
| `LLAMA_MOE_LOOKAHEAD_ADAPTIVE` | `src/llama-moe-env.cpp:435` |
| `LLAMA_MOE_LOOKAHEAD_ADAPTIVE_MIN_RESIDENCY` | `src/llama-moe-env.cpp:439` |
| `LLAMA_MOE_LOOKAHEAD_ADAPTIVE_WINDOW` | `src/llama-moe-env.cpp:437` |
| `LLAMA_MOE_LOOKAHEAD_HORIZON` | `src/llama-moe-env.cpp:433` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM` | `src/llama-moe-lookahead-config.h:112` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_FULL` | `src/llama-moe-lookahead-config.h:117` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_GDN` | `src/llama-moe-lookahead-config.h:115` |
| `LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY` | `src/llama-moe-lookahead-config.h:119` |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` | `src/llama-model.cpp:2637`, `src/llama-moe-env.cpp:424` |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | `src/llama-model.cpp:2640`, `src/llama-moe-env.cpp:428` |
| `LLAMA_MOE_MATMUL_SPLIT` | `src/llama-moe-env.cpp:458` |
| `LLAMA_MOE_MERGE_MAX_EXPERTS` | `src/llama-moe-env.cpp:478` |
| `LLAMA_MOE_MERGE_PREFETCH` | `src/llama-moe-env.cpp:476` |
| `LLAMA_MOE_MERGE_READS` | `src/llama-moe-env.cpp:474` |
| `LLAMA_MOE_MERGE_SCRATCH_MB` | `src/llama-moe-env.cpp:480` |
| `LLAMA_MOE_NO_OWN_ALLOC` | `src/llama-model.cpp:2032` |
| `LLAMA_MOE_OWNERSHIP_GROUP` | `src/llama-moe-env.cpp:464`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1604` |
| `LLAMA_MOE_PARK_WINDOW` | `src/llama-moe-env.cpp:469` |
| `LLAMA_MOE_PHASE_REUSE` | `src/llama-model.cpp:2472` |
| `LLAMA_MOE_PIN_NON_PRIME` | `src/llama-moe-env.cpp:409`, `src/llama-thread-affinity.h:88`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:243` |
| `LLAMA_MOE_PREFETCH_CANCEL_STALE` | `src/llama-moe-env.cpp:407` |
| `LLAMA_MOE_PREFETCH_MAX_ROWS` | `src/llama-moe-env.cpp:454` |
| `LLAMA_MOE_PREFETCH_QUEUE` | `src/llama-moe-env.cpp:448` |
| `LLAMA_MOE_PREFETCH_READ` | `src/llama-moe-env.cpp:442` |
| `LLAMA_MOE_PREFETCH_REFRESH` | `src/llama-moe-env.cpp:422`, `src/llama-moe-env.cpp:884` |
| `LLAMA_MOE_PREFETCH_TIMING` | `src/llama-moe-env.cpp:678` |
| `LLAMA_MOE_PREFETCH_TRACE` | `src/llama-moe-env.cpp:679` |
| `LLAMA_MOE_PREFETCH_UNIFIED` | `src/llama-moe-env.cpp:455` |
| `LLAMA_MOE_PREFETCH_WORKERS` | `src/llama-moe-env.cpp:452` |
| `LLAMA_MOE_PREFILL_ADAPTIVE_IO` | `src/llama-moe-env.cpp:524` |
| `LLAMA_MOE_PREFILL_BANKS` | `src/llama-model.cpp:2529` |
| `LLAMA_MOE_PREFILL_DEC_RAM_HIT` | `src/llama-moe-env.cpp:501` |
| `LLAMA_MOE_PREFILL_DELTA_PREALLOC` | `src/llama-moe-env.cpp:525` |
| `LLAMA_MOE_PREFILL_MAX_RUN_EXP` | `src/llama-moe-env.cpp:542` |
| `LLAMA_MOE_PREFILL_MAX_RUN_MB` | `src/llama-moe-env.cpp:543` |
| `LLAMA_MOE_PREFILL_PF_BUDGET` | `src/llama-moe-env.cpp:503` |
| `LLAMA_MOE_PREFILL_PREFETCH` | `src/llama-moe-env.cpp:499` |
| `LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS` | `src/llama-moe-config.h:166`, `src/llama-moe-env.cpp:526` |
| `LLAMA_MOE_PREFILL_PREFETCH_TOPK` | `src/llama-moe-env.cpp:534` |
| `LLAMA_MOE_PREFILL_PROFILE` | `src/llama-moe-env.cpp:521` |
| `LLAMA_MOE_PREFILL_SORT_READS` | `src/llama-moe-env.cpp:520` |
| `LLAMA_MOE_PREFILL_SPLIT` | `src/llama-moe-env.cpp:500` |
| `LLAMA_MOE_PREFILL_WARM_PACE_US` | `src/llama-moe-env.cpp:559` |
| `LLAMA_MOE_PREFILL_WARM_RANK_FIRST` | `src/llama-moe-env.cpp:552` |
| `LLAMA_MOE_PREFILL_WARM_ROWS` | `src/llama-moe-env.cpp:547`, `tools/server/server-runtime-config.h:120` |
| `LLAMA_MOE_PREFILL_WARM_THREADS` | `src/llama-moe-env.cpp:555` |
| `LLAMA_MOE_PREFILL_ZERO_COPY` | `src/llama-moe-env.cpp:544` |
| `LLAMA_MOE_PREWARM` | `src/llama-moe-env.cpp:470` |
| `LLAMA_MOE_PREWARM_PIN` | `src/llama-moe-env.cpp:471` |
| `LLAMA_MOE_PROGRESSIVE_BOOT` | `src/llama-moe-env.cpp:571`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1611` |
| `LLAMA_MOE_READ_DELAY_US` | `src/llama-moe-env.cpp:695` |
| `LLAMA_MOE_RESIZE_PROFILE` | `src/llama-moe-env.cpp:220`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:728`, `ggml/src/ggml-hexagon/ggml-hexagon.cpp:87` |
| `LLAMA_MOE_SHARED_DECODE` | `src/llama-model.cpp:1094` |
| `LLAMA_MOE_SHARED_PF_DEC_POOL` | `src/llama-model.cpp:2482`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1143`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1744` |
| `LLAMA_MOE_SHRUNK_DRAFT_NMAX` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:89`, `tools/server/server-runtime-config.h:133` |
| `LLAMA_MOE_SHRUNK_DRAFT_PMIN` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:88`, `tools/server/server-runtime-config.h:127` |
| `LLAMA_MOE_SHRUNK_PF_CAP` | `src/llama-moe-env.cpp:472` |
| `LLAMA_MOE_SIGSEGV_BT` | `src/llama-moe-env.cpp:675` |
| `LLAMA_MOE_SKIP_READ` | `src/llama-moe-env.cpp:688` |
| `LLAMA_MOE_SPEC_DEMOTE` | `src/llama-moe-env.cpp:473` |
| `LLAMA_MOE_SWEEP` | `src/llama-moe-env.cpp:681` |
| `LLAMA_MOE_TIMING` | `src/llama-moe-env.cpp:657` |
| `LLAMA_MOE_VERIFY_CRC` | `src/llama-moe-env.cpp:683` |
| `LLAMA_MOE_VERIFY_CRC_ONCE` | `src/llama-moe-env.cpp:684` |
| `LLAMA_MOE_VERIFY_SLOT` | `src/llama-moe-env.cpp:682`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:28` |
| `LLAMA_MOE_WINDOW_MAX_ROWS` | `src/llama-moe-env.cpp:376` |

### MoE Fault-Injection & Deterministic Test Hooks (19)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_MOE_TEST_BUSY` | `src/llama-moe-env.cpp:699` |
| `LLAMA_MOE_TEST_CLOCK_MS` | `src/llama-moe-env.cpp:224` |
| `LLAMA_MOE_TEST_FAIL_ARENA` | `src/llama-moe-env.cpp:252` |
| `LLAMA_MOE_TEST_FAIL_ARENA_RESIZE` | `src/llama-moe-env.cpp:252` |
| `LLAMA_MOE_TEST_FAIL_BIND` | `src/llama-moe-env.cpp:256` |
| `LLAMA_MOE_TEST_FAIL_CHUNK_MAP` | `src/llama-moe-env.cpp:260` |
| `LLAMA_MOE_TEST_FAIL_K8_MAP` | `src/llama-moe-env.cpp:264`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:731`, `ggml/src/ggml-hexagon/ggml-hexagon.cpp:6729` |
| `LLAMA_MOE_TEST_FAIL_POOL_PUBLISH` | `src/llama-moe-env.cpp:701` |
| `LLAMA_MOE_TEST_FAIL_POOL_UNMAP` | `src/llama-moe-env.cpp:268` |
| `LLAMA_MOE_TEST_FORCE_CHUNK_SHORTAGE` | `src/llama-moe-env.cpp:272` |
| `LLAMA_MOE_TEST_LIVE_TRIM` | `src/llama-moe-env.cpp:700` |
| `LLAMA_MOE_TEST_MEMAVAIL_KB` | `src/llama-context.cpp:7033`, `src/llama-moe-env.cpp:238` |
| `LLAMA_MOE_TEST_NOW_MS` | `src/llama-context.cpp:7023` |
| `LLAMA_MOE_TEST_UNMAP_FAIL` | `src/llama-moe-env.cpp:284` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_GROUP` | `src/llama-moe-env.cpp:304` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_LEAF` | `src/llama-moe-env.cpp:288` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_PART` | `src/llama-moe-env.cpp:296` |
| `LLAMA_MOE_TEST_UNMAP_FAIL_PERSIST` | `src/llama-moe-env.cpp:312` |
| `LLAMA_MOE_TEST_UNMAP_PASSES` | `src/llama-moe-env.cpp:280` |

### Speculative Decoding, Adaptive Length, N-Gram & DFlash Switches (59 — Consolidated in `common/common-runtime-config.h` #287 / `tools/server/server-runtime-config.h` #284)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_A4_ALLOW_HTP_POOL` | `common/common-runtime-config.h:309` |
| `LLAMA_A4_GUARD_LOG` | `common/common-runtime-config.h:307` |
| `LLAMA_A4_GUARD_TAU` | `common/common-runtime-config.h:308` |
| `LLAMA_A4_POOL_STATIC` | `common/common-runtime-config.h:322` |
| `LLAMA_A4_RESYNC_AFTER_REJECT` | `common/common-runtime-config.h:306` |
| `LLAMA_A4_RS_SEQ` | `common/common.h:538`, `common/common-runtime-config.h:316` |
| `LLAMA_AUX_TOPK_DEV` | `common/common-runtime-config.h:320` |
| `LLAMA_AUX_TOPK_HOST` | `common/common-runtime-config.h:321` |
| `LLAMA_DFLASH_CAUSAL` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:90`, `common/common-runtime-config.h:297` |
| `LLAMA_DFLASH_DEFER_PROCESS` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:108`, `common/common-runtime-config.h:301` |
| `LLAMA_DFLASH_FUSED_INJECT` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:107`, `common/common-runtime-config.h:300` |
| `LLAMA_DFLASH_SWA_SKIP` | `tools/server/server-runtime-config.h:136` |
| `LLAMA_DRAFT_MAX_CTX` | `common/common-runtime-config.h:187`, `tools/server/server-runtime-config.h:114` |
| `LLAMA_DSPARK_A4_DEV_POOL` | `common/common-runtime-config.h:313` |
| `LLAMA_DSPARK_MEDIA_FEATURES` | `common/common-runtime-config.h:303` |
| `LLAMA_DSPARK_TARGET_POSITIONS` | `common/common-runtime-config.h:304` |
| `LLAMA_SPEC_A4_STATS` | `common/common-runtime-config.h:314` |
| `LLAMA_SPEC_A4_TIMING` | `common/common-runtime-config.h:315` |
| `LLAMA_SPEC_ADAPTIVE` | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1236`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:96`, `common/common-runtime-config.h:302` |
| `LLAMA_SPEC_ADAPTIVE_LEN` | `common/speculative-adaptive.h:296` |
| `LLAMA_SPEC_ADAPTIVE_LEN_BUCKETS` | `common/speculative-adaptive.h:320` |
| `LLAMA_SPEC_ADAPTIVE_LEN_MAX` | `common/speculative-adaptive.h:303` |
| `LLAMA_SPEC_ADAPTIVE_LEN_MIN` | `common/speculative-adaptive.h:300` |
| `LLAMA_SPEC_ADAPTIVE_LEN_P_MIN` | `common/speculative-adaptive.h:307` |
| `LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST` | `common/speculative-adaptive.h:311` |
| `LLAMA_SPEC_ADAPTIVE_LEN_TEMP` | `common/speculative-adaptive.h:315` |
| `LLAMA_SPEC_DDTREE` | `common/speculative-ddtree.h:88` |
| `LLAMA_SPEC_DDTREE_MAX_DEPTH` | `common/speculative-ddtree.h:98` |
| `LLAMA_SPEC_DDTREE_MIN_PROB` | `common/speculative-ddtree.h:105` |
| `LLAMA_SPEC_DDTREE_ROWS` | `common/speculative-ddtree.h:92` |
| `LLAMA_SPEC_DDTREE_TEMP` | `common/speculative-ddtree.h:102` |
| `LLAMA_SPEC_DDTREE_TOPK` | `common/speculative-ddtree.h:95` |
| `LLAMA_SPEC_IO_ADAPTIVE` | `common/speculative-adaptive.h:584` |
| `LLAMA_SPEC_IO_ADAPTIVE_COOLDOWN` | `common/speculative-adaptive.h:594` |
| `LLAMA_SPEC_IO_ADAPTIVE_HIGH_HIT` | `common/speculative-adaptive.h:602` |
| `LLAMA_SPEC_IO_ADAPTIVE_HYST` | `common/speculative-adaptive.h:598` |
| `LLAMA_SPEC_IO_ADAPTIVE_MIN` | `common/speculative-adaptive.h:591` |
| `LLAMA_SPEC_IO_ADAPTIVE_MISS_EXP` | `common/speculative-adaptive.h:606` |
| `LLAMA_SPEC_IO_ADAPTIVE_WIN_CAP` | `common/speculative-adaptive.h:587` |
| `LLAMA_SPEC_MARGIN_DBG` | `common/common-runtime-config.h:324` |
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
| `LLAMA_SPEC_PROBE` | `tools/server/server-runtime-config.h:108` |

### KV Cache, QSA Indexing & Snapshot Switches (19)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_KVSNAP_DIR` | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_pressure_controller.cpp:98` |
| `LLAMA_KV_CACHE_DEBUG` | `src/llama-kv-config.h:184` |
| `LLAMA_KV_FIRST_PRESSURE` | `src/llama-context-config.h:303` |
| `LLAMA_KV_OFFLOAD_ALL_ARCH` | `src/llama-context-config.h:301` |
| `LLAMA_KV_OFFLOAD_BLOCK_TOKENS` | `src/llama-kv-config.h:188` |
| `LLAMA_KV_OFFLOAD_CHUNK_KB` | `src/llama-kv-config.h:210` |
| `LLAMA_KV_OFFLOAD_FORCE_MODE` | `src/llama-context-config.h:305` |
| `LLAMA_KV_OFFLOAD_IDLE_COMPACT` | `src/llama-context-config.h:302` |
| `LLAMA_KV_OFFLOAD_IO_THREADS` | `src/llama-kv-config.h:204` |
| `LLAMA_KV_OFFLOAD_MIN_BYTES` | `src/llama-context-config.h:313` |
| `LLAMA_KV_OFFLOAD_MIN_MB` | `src/llama-context-config.h:318` |
| `LLAMA_KV_OFFLOAD_MIN_TOKENS` | `src/llama-context-config.h:329` |
| `LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS` | `src/llama-context-config.h:337` |
| `LLAMA_KV_PAGED` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:293`, `src/llama-kv-config.h:156` |
| `LLAMA_KV_PAGED_BLOCK_SIZE` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:294`, `src/llama-kv-config.h:167` |
| `LLAMA_KV_PAGED_INIT_PAGES` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:295`, `src/llama-kv-config.h:174` |
| `LLAMA_QSA_BLK_CACHE` | `src/llama-model-config.h:187` |
| `LLAMA_QSA_BLK_CACHE_TYPE` | `src/llama-model-config.h:190` |
| `LLAMA_QSA_BLOCK_TOPK` | `src/llama-model-config.h:96` |

> **KV Reuse & Snapshot Diagnostics**: Android-side system properties controlling prompt/snapshot caching (`debug.mobiinfer.cache_ram_mib`, `debug.mobiinfer.kvsnap`, `debug.mobiinfer.kvsnap_max_entries`, `debug.mobiinfer.kvsnap_max_mb`, `debug.mobiinfer.kvsnap_dir`) and per-request `[request]` / `[kv-snapshot]` diagnostics are documented in [Prefill & KV Reuse Diagnostics Reference](prefill-kv-reuse-diagnostics.md).

### Core Runtime, Qwen4 Execution & Graph Diagnostics (28 — Consolidated in `src/llama-model-config.h` #283 / `llama-context-config.h` #269 / `llama-kv-config.h` #276)

| Variable | Read Sites (Owner) |
| --- | --- |
| `LLAMA_ATTN_ROT_DISABLE` | `src/llama-kv-config.h:182` |
| `LLAMA_BATCH_DEBUG` | `src/llama-batch.cpp:13` |
| `LLAMA_ELASTIC_COMPUTE_UBATCH` | `src/llama-context-config.h:275` |
| `LLAMA_GDN_DEFERRED_COMMIT` | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1571`, `src/llama-kv-config.h:223` |
| `LLAMA_GRAPH_CACHE_SIZE` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:111`, `src/llama-context-config.h:267` |
| `LLAMA_GRAPH_INPUT_DEBUG` | `src/llama-graph.h:93` |
| `LLAMA_GRAPH_RESULT_DEBUG` | `src/llama-graph.cpp:953` |
| `LLAMA_GRAPH_REUSE_DISABLE` | `src/llama-context-config.h:264` |
| `LLAMA_LONG_CTX_UBATCH_CAP` | `src/llama-context-config.h:276` |
| `LLAMA_Q4_CKPT_TRACE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:935` |
| `LLAMA_Q4_DFLASH_SEL_CPU` | `src/llama-context-config.h:238`, `src/llama-model-config.h:92` |
| `LLAMA_Q4_DFLASH_SLICE_OPT` | `src/llama-model-config.h:138` |
| `LLAMA_Q4_DFLASH_SYNC_SCOPE` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:109`, `src/llama-context-config.h:233`, `src/llama-model-config.h:133` |
| `LLAMA_Q4_FUSED_RS_VERIFY` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:25`, `src/llama-kv-config.h:226`, `src/llama-model-config.h:100` |
| `LLAMA_Q4_GDN_DIRECT_SLOT` | `ggml/src/ggml-hexagon/ggml-hexagon-config.h:192` |
| `LLAMA_Q4_GDN_FP16_SNAP` | `src/llama-kv-config.h:224` |
| `LLAMA_Q4_HC_FUSED` | `src/llama-model-config.h:160` |
| `LLAMA_Q4_HC_GROUP_NORM` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:26`, `src/llama-model-config.h:163` |
| `LLAMA_Q4_PIN_KV_WIDTH` | `src/llama-kv-config.h:185` |
| `LLAMA_Q4_RS_HOST_BUFFER` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:31`, `src/llama-kv-config.h:227` |
| `LLAMA_Q4_RS_ROWS` | `common/common-runtime-config.h:191`, `src/llama-kv-config.h:186`, `tools/server/server-runtime-config.h:110` |
| `LLAMA_Q4_TARGET_SYNC_SCOPE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:950`, `src/llama-context-config.h:241` |
| `LLAMA_QWEN4_KV_QSA_CACHE_MB` | `src/llama-kv-config.h:196` |
| `LLAMA_QWEN4_PLE_HOIST` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:35`, `src/llama-context-config.h:254`, `src/llama-model-config.h:174` |
| `LLAMA_QWEN4_PLE_PREFETCH` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:34`, `src/llama-model-config.h:183` |
| `LLAMA_QWEN4_RS` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:932`, `src/llama-context-config.h:225` |
| `LLAMA_STATE_IO_DROP_CACHE` | `src/llama-context-config.h:291` |
| `LLAMA_STATE_IO_THREADS` | `src/llama-context-config.h:284` |

### Server, Android JNI & Multimodal Runtime Switches (19 — Consolidated in `tools/server/server-runtime-config.h` #284 / `Android-App/.../android_env_guard.h` #285)

| Variable | Read Sites (Owner) |
| --- | --- |
| `AIP_HEALTH_ROUTE` | `tools/server/server-http.cpp:180` |
| `AIP_HTTP_PORT` | `tools/server/server-http.cpp:182` |
| `AIP_MODE` | `tools/server/server-http.cpp:179` |
| `AIP_PREDICT_ROUTE` | `tools/server/server-http.cpp:181` |
| `IMAGEGEN_VAE_TILING` | `Android-App/MobiInfer-Android/app/src/main/cpp/image_jni.cpp:707` |
| `KMP_BLOCKTIME` | `tools/server/server-android.cpp:57` |
| `LLAMA_APP_CMD` | `tools/server/server-models.cpp:166` |
| `LLAMA_MEDIA_MARKER` | `tools/server/server-common.cpp:104` |
| `LLAMA_PROFILE_TARGET` | `tools/server/server-runtime-config.h:109` |
| `LLAMA_SERVER_DECODE_CHECKPOINT_STEP` | `tools/server/server-runtime-config.h:124` |
| `LLAMA_SERVER_ROUTER_PORT` | `tools/server/server-models.cpp:1059` |
| `LLAMA_SERVER_SLOTS_DEBUG` | `tools/server/server.cpp:2565`, `tools/server/server-runtime-config.h:107` |
| `LLAMA_THERMAL_GUARD_MIN_TOKENS` | `tools/server/server-runtime-config.h:153` |
| `LLAMA_THERMAL_GUARD_POLL_MS` | `tools/server/server-runtime-config.h:160` |
| `LLAMA_TRACE` | `src/llama-model-loader.cpp:554`, `common/speculative.cpp:4735`, `tools/server/server-runtime-config.h:106` |
| `MB_MEDIA_EMBD_BATCH` | `tools/server/server-runtime-config.h:118` |
| `MOBIINFER_HTP_SESSIONS` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:66` (Android JNI A/B override) |
| `MOBIINFER_LOW_VMEM` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:181` (Android JNI A/B override) |
| `MOBIINFER_TIGHT_VMEM` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:165` (Android JNI A/B override) |

### Upstream / Standard Platform Environment Variables (10)

| Variable | Read Sites (Owner) |
| --- | --- |
| `HF_ENDPOINT` | `common/common.cpp:1441` |
| `HOME` | `common/common.cpp:999`, `common/common.cpp:1015` |
| `LLGUIDANCE_LOG_LEVEL` | `common/llguidance.cpp:21` |
| `LOCALAPPDATA` | `common/common.cpp:1017` |
| `MODEL_ENDPOINT` | `common/common.cpp:1439` |
| `NO_COLOR` | `common/common.cpp:1086` |
| `Q4_IO_APK_SHA` | `src/llama-moe-env.cpp:671` |
| `TERM` | `common/common.cpp:1093` |
| `TMPDIR` | `src/llama-context-config.h:297` |
| `XDG_CACHE_HOME` | `common/common.cpp:997` |

## Tier C — Deprecated / Legacy Dead Candidates (Phase-3 Removal Inventory)

These variables are either superseded aliases, tied to retired MoE memory-management experiments (`has_legacy_paging_blocker()` / `reject_inert_slot_manager_env()`), or one-off bring-up bisection probes. Exact `file:line` read sites are recorded below to enable safe, auditable removal in subsequent cleanup phases.

### Deprecated Aliases (2)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `GGML_HEXAGON_NDEV` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:805` | Replaced by `GGML_HEXAGON_DEVICES` (emits deprecation warning at init). |
| `GGML_HEXAGON_Q2K_4ROW` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:666` | Replaced by `GGML_HEXAGON_4ROW` (emits deprecation warning when used alone). |

### Superseded Legacy MoE Slab / FixedVA / K8 / Baseless Backends (26)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `LLAMA_MOE_BASELESS_DIRECT` | `src/llama-moe-env.cpp:653` | Legacy baseless direct-read toggle. |
| `LLAMA_MOE_BASELESS_POOL` | `src/llama-model.cpp:2549`, `src/llama-model.cpp:3667`, `src/llama-moe-env.cpp:651`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:936` | Legacy baseless pool experiment; superseded by chunk pager. |
| `LLAMA_MOE_BASELESS_PREFETCH` | `src/llama-moe-env.cpp:654` | Legacy baseless prefetch toggle. |
| `LLAMA_MOE_BASELESS_RESERVE` | `src/llama-moe-env.cpp:652` | Legacy baseless slot reserve. |
| `LLAMA_MOE_FIXEDVA_LAYERS` | `src/llama-moe-env.cpp:623` | Legacy fixed-VA pinning layer list; superseded by elastic/chunk mappings. |
| `LLAMA_MOE_FIXEDVA_STRICT` | `src/llama-moe-env.cpp:624` | Legacy fixed-VA strict mode. |
| `LLAMA_MOE_K8_BACKINGS` | `src/llama-moe-env.cpp:613`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:448`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1698` | Legacy K8 multi-backing VA scheme; superseded by chunk pager. |
| `LLAMA_MOE_K8_EXTENDED_BACKINGS` | `src/llama-moe-env.cpp:614` | Legacy K8 extended backing count. |
| `LLAMA_MOE_K8_LAYER` | `src/llama-moe-env.cpp:622` | Legacy K8 single-layer selector. |
| `LLAMA_MOE_K8_LAYERS` | `src/llama-moe-env.cpp:620` | Legacy K8 layer list. |
| `LLAMA_MOE_K8_PREMAP` | `src/llama-moe-env.cpp:615` | Legacy K8 pre-mapping switch. |
| `LLAMA_MOE_K8_RECLAIM` | `src/llama-moe-env.cpp:616` | Legacy K8 reclaim (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_K8_SPLIT_LAYERS` | `src/llama-moe-env.cpp:621` | Legacy K8 split-layer selector. |
| `LLAMA_MOE_K8_VIEW` | `src/llama-moe-env.cpp:618` | Legacy K8 view mode (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_EXPERIMENT` | `src/llama-moe-env.cpp:625`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1091` | Legacy slab backend (`has_legacy_paging_blocker()` in `llama-moe-env.cpp`). |
| `LLAMA_MOE_SLAB_FALLBACK_W` | `src/llama-moe-env.cpp:629` | Legacy slab fallback window; superseded by chunk pager / unified MoE pool. |
| `LLAMA_MOE_SLAB_POOL` | `src/llama-moe-env.cpp:633` | Legacy slab pool switch (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_POOL_BUDGET_MB` | `src/llama-moe-env.cpp:649` | Legacy slab pool budget (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_POOL_PREALLOC` | `src/llama-moe-env.cpp:642` | Legacy slab prealloc (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_POOL_PRELOW_MB` | `src/llama-moe-env.cpp:637` | Legacy slab low-watermark threshold. |
| `LLAMA_MOE_SLAB_POOL_TRIM_MB` | `src/llama-moe-env.cpp:641` | Legacy slab trim step. |
| `LLAMA_MOE_SLAB_PROFILE` | `src/llama-moe-env.cpp:635` | Legacy slab profiler (`has_legacy_paging_blocker()`). |
| `LLAMA_MOE_SLAB_RESTORE_DELAY_MS` | `src/llama-moe-env.cpp:640` | Legacy slab restore delay. |
| `LLAMA_MOE_SLAB_RESTORE_GAP_MS` | `src/llama-moe-env.cpp:639` | Legacy slab restore gap. |
| `LLAMA_MOE_SLAB_RESTORE_STEP_MB` | `src/llama-moe-env.cpp:638` | Legacy slab restore step. |
| `LLAMA_MOE_VERIFY_SLAB_RELEASE` | `src/llama-moe-env.cpp:685` | Legacy slab release verifier. |

### Inert / Rejected Legacy Slot-Manager Controls (6)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `LLAMA_MOE_EVICT` | `src/llama-moe-env.cpp:417`, `src/llama-moe-env.cpp:1133` | Legacy eviction policy override rejected under shared decode. |
| `LLAMA_MOE_EVICT_LAYERS` | `src/llama-moe-env.cpp:418`, `src/llama-moe-env.cpp:1138` | Legacy per-layer eviction override rejected under shared decode. |
| `LLAMA_MOE_EXPERT_IO_BUDGET` | `src/llama-moe-env.cpp:423`, `src/llama-moe-env.cpp:1142` | Legacy per-step IO budget rejected under shared decode. |
| `LLAMA_MOE_EXPERT_READY` | `src/llama-moe-env.cpp:415`, `src/llama-moe-env.cpp:1130` | Rejected under `LLAMA_MOE_SHARED_DECODE=1` (`reject_inert_slot_manager_env()`). |
| `LLAMA_MOE_PF_PROBATION` | `src/llama-moe-env.cpp:419`, `src/llama-moe-env.cpp:876`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1634` | Legacy prefetch probation toggle rejected under shared decode. |
| `LLAMA_MOE_PREFETCH_H1_FRONT` | `src/llama-moe-env.cpp:421`, `src/llama-moe-env.cpp:880` | Legacy H1 front-queue toggle rejected under shared decode. |

### One-Off Bring-Up / Numerical Bisection Probes (Retirement Candidates) (36)

| Variable | Read Sites | Disposition / Reason |
| --- | --- | --- |
| `LLAMA_A4_FAKEGATHER` | `src/llama-model-config.h:141` | One-off DFlash fake-gather bisection toggle. |
| `LLAMA_A4_FORCE_POOL_CYCLE` | `common/common-runtime-config.h:325` | Fault-injection / cycle forcing for A4 pool bring-up. |
| `LLAMA_A4_FORCE_REJECT_CYCLE` | `common/common-runtime-config.h:326` | Fault-injection / reject forcing for A4 bring-up. |
| `LLAMA_A4_GDN_DBG` | `src/llama-kv-config.h:222` | One-off GDN debug print toggle. |
| `LLAMA_A4_STATE_HASH` | `common/common-runtime-config.h:323` | One-off speculative state-hash verification probe. |
| `LLAMA_FW_PROBE` | `src/llama-context-config.h:279` | One-off forward-pass probe. |
| `LLAMA_FW_PROBE_SYNC` | `src/llama-context-config.h:280` | One-off forward-pass sync probe. |
| `LLAMA_Q4_A4_FORCE` | `common/q4-diag.h:118` | One-off Qwen4 A4 rollback investigation toggle. |
| `LLAMA_Q4_APK_SHA256` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:974` | Probe metadata tag bridged from Android debug property. |
| `LLAMA_Q4_BOUNDARY_OP_MASK` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:501`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:30` | Diagnostic DFlash DSP boundary op bitmask probe. |
| `LLAMA_Q4_DSP_BOUNDARY` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:493`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:29` | Diagnostic DFlash DSP boundary probe mode. |
| `LLAMA_Q4_DSP_PROFILE_PATH` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:734` | Raw per-op TSV dump path for Qwen4 DSP investigation. |
| `LLAMA_Q4_FA_FIXED_BC` | `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:742`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:27` | Single-shape (`Qcur-*`, DK=256) FlashAttention Bc=128 bisection probe. |
| `LLAMA_Q4_FA_NUMERICS` | `src/q4-fa-numerics.h:13`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:738`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:955` | Single-shape (`Qcur-3`) FlashAttention numerical capture probe. |
| `LLAMA_Q4_FA_NUMERICS_DIR` | `src/q4-fa-numerics.h:27` | Output directory for `LLAMA_Q4_FA_NUMERICS`. |
| `LLAMA_Q4_FORCE_CKPT` | `common/q4-diag.h:110` | One-off checkpoint-vs-ring bisection probe. |
| `LLAMA_Q4_GDN_STATE_DIR` | `src/q4-gdn-state-probe.h:48` | Output directory for GDN state dump probe. |
| `LLAMA_Q4_GDN_STATE_DUMP` | `src/q4-gdn-state-probe.h:17`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:961` | One-off GDN state dump probe. |
| `LLAMA_Q4_HC_NORM_DIR` | `src/q4-hc-norm-probe.h:24` | Output directory for hyper-connection norm dump probe. |
| `LLAMA_Q4_HC_NORM_DUMP` | `src/q4-hc-norm-probe.h:13`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:957` | One-off hyper-connection norm dump probe. |
| `LLAMA_Q4_INDEXER_NUMERICS` | `src/q4-indexer-numerics.h:14`, `ggml/src/ggml-hexagon/ggml-hexagon-config.cpp:746`, `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:959` | Single-shape (`indexer_k-3`) lightning-indexer numerical probe. |
| `LLAMA_Q4_INDEXER_NUMERICS_DIR` | `src/q4-indexer-numerics.h:30` | Output directory for `LLAMA_Q4_INDEXER_NUMERICS`. |
| `LLAMA_Q4_IO_TIMING` | `src/llama-moe-env.cpp:663`, `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:33` | One-off Qwen4 IO timing trace switch. |
| `LLAMA_Q4_MODEL_SHA256` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:975` | Probe metadata tag bridged from Android debug property. |
| `LLAMA_Q4_PROBE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:970`, `tools/server/server-runtime-config.h:168` | Server-side Qwen4 RS probe runner switch. |
| `LLAMA_Q4_PROBE_CASES` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:971`, `tools/server/server-runtime-config.h:169` | Case filter for Qwen4 RS probe runner. |
| `LLAMA_Q4_PROBE_MAX_CASES` | `tools/server/server-runtime-config.h:175` | Case cap for Qwen4 RS probe runner. |
| `LLAMA_Q4_PROBE_REFS` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:972`, `tools/server/server-runtime-config.h:172` | Reference file for Qwen4 RS probe runner. |
| `LLAMA_Q4_PROBE_REPEAT` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:973`, `tools/server/server-runtime-config.h:178` | Repeat count for Qwen4 RS probe runner. |
| `LLAMA_Q4_RS_DUMP` | `src/q4-rs-dump.h:41` | One-off recurrent-state dump switch. |
| `LLAMA_Q4_RS_REPLACEMENT_STEP` | `Android-App/MobiInfer-Android/app/src/main/cpp/android_prop_bridge.h:42`, `tools/server/server-runtime-config.h:111` | One-off recurrent-state replacement-step bisection probe. |
| `LLAMA_Q4_RS_SYNC` | `common/q4-diag.h:114` | One-off recurrent-state sync probe. |
| `LLAMA_Q4_TARGET_SYNC_DIR` | `src/llama-context-config.h:259` | Output directory for target-sync probe dumps. |
| `LLAMA_Q4_TRACE` | `Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp:940`, `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp:1869` | One-off Qwen4 trace toggle. |
| `MB_DUMP_INP_EMBD` | `src/llama-context-config.h:281`, `src/llama-model-config.h:199` | One-off multimodal input-embedding dump toggle. |
| `MB_TOKEN_EMBD_DEBUG` | `src/llama-model-config.h:198` | One-off token-embedding debug log toggle. |
