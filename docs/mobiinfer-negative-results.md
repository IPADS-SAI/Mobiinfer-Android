# MobiInfer Negative Results & Architectural/Hardware Invariants

This engineering reference consolidates **empirically falsified hypotheses, verified dead ends, and non-negotiable architectural and hardware invariants** established across MobiInfer's Hexagon HTP, MoE UFS 4.0 paging, speculative decoding (`DFlash2` / `DFlashSpine` / `DDTree`), and long-context (`32K–1M`) engineering work.

> **Before starting a new performance, quantization, scheduling, or speculative-decoding change**, check the relevant section below so you do not repeat closed loops or violate hard silicon constraints. Target hardware names refer to Qualcomm **Snapdragon 8 Elite (`SM8750` / HTP `v79`)**, **Snapdragon 8 Elite Gen 5 (`SM8850` / HTP `v81`)**, and **Snapdragon 8 Elite Gen 6 (`SM8975` / HTP `v85`)**.

---

## 1. Non-Negotiable Engineering Principles

### 1.1 Hard Mandates & Benchmarking Discipline

| Principle | Mandate / Rule | Why / Measured Distortion if Violated |
|---|---|---|
| **100%-Lossless MoE Systems-Only Mandate** | **Strictly forbid** accuracy-lossy MoE shortcuts (**no tail-miss pruning**, **no hot-cold tiered expert quantization**). | All MoE runtime optimizations must preserve 100% lossless expert outputs at the model's chosen uniform precision (see §3 for the 3-wall NO-GO on hot-cold tiered quantization). |
| **True Physical RAM Accounting (`ΔMemAvailable`)** | Measure device memory using system-wide **`ΔMemAvailable`** (`ION/DMA-BUF + AnonRSS`) and `/sys/kernel/dmabuf`, never `VmRSS` or `dumpsys meminfo` `PSS` alone. | Hexagon FastRPC `rpcmem` allocations live in kernel ION/DMA-BUF and are invisible to `VmRSS`/`PSS`. |
| **`O_DIRECT=1` Mandatory for Cold-Disk MoE** | Always benchmark cold-disk / zero-resident (`W=0`) MoE configs with `LLAMA_MOE_O_DIRECT=1`. | Benchmarking `W=0` with `O_DIRECT=0` silently pulls `+7.93 GiB` of OS Page Cache into RAM, creating a false **`2.23×`** speedup mirage. |
| **Thermal & Screen-Awake Discipline** | Keep the device screen awake (`mWakefulness=Awake`), match thermal state (`AB/BA` interleaving), and validate `debug.mobiinfer.*` props before benchmarking. | OEM Android screen-off power policies (`mWakefulness=Asleep`) throttle CPU/DSP clocks by **`1.75×`** starting ~15 s after screen-off; residual `debug.mobiinfer.*` properties silently override `runtime.json`. |
| **Single-Variable A/B Control (`VERBOSE=1` Confounder)** | Never run A/B comparisons with diagnostic logging (`GGML_HEXAGON_VERBOSE=1`) enabled on only one arm. | Asymmetric `VERBOSE=1` logging caused an apparent `26%–66%` slowdown for `n_hvx=8` on `SM8975` (`v85`), whereas clean controlled sweeps proved `n_hvx=8` is `+13.3%–20.6%` faster than `n_hvx=6`. |
| **Deterministic Equivalence First** | Fix model, tokenizer, chat template, seed, and greedy config (`--temp 0`); verify token sequences and output SHA-256 parity alongside speedups. | Throughput gains caused by numerical drift, silent fallback, or dropped work are rejected. |

### 1.2 Core Runtime, JNI, and Build Invariants

- **Hexagon 64 B Cache Line + `syncht`**: Across `v68..v85`, `libqurt.a` cache ops (`Q6_dccleaninva_A`, `dcinva`, `dccleana`) step by **64 B (`HEX_DCACHE_LINE_SIZE = 64`)**, not `HEX_L2_LINE_SIZE = 128`, and require **`syncht`** after loops. Stepping by 128 B skips odd 64 B lines and causes `TLBMISS RW` CDSP subsystem restarts (`0x8000040d`) under multi-token speculative verify (`B=3..4`). Align `htp-dcache` buffers to 64 B and clean/invalidate dirty lines overlapping op `dsts` before `execute_op()`.
- **Async DSP Lifetime & Readback Sync**: Call `sync_cb()` / `ggml_backend_sched_synchronize()` before mutating or freeing KV or `rpcmem` buffers, and `sess->flush_sync()` before `get_tensor()`. Inside `process_ubatch()` or mid-`decode()`, use `sync_backends_no_perf()` rather than `synchronize()`.
- **Single-HTP `mdev.count == 0` Check**: On single-HTP phones, `mdev_group_init()` zeroes `ctx->mdev` and `HTP_OP_MDEV_GROUP` is sent only when `mdev.count > 1`. Always check `mdev.count <= 1` / `mdev.count > 1`, never `mdev.count == 1`.
- **Single-Point Config Snapshots & Thread Affinity**: Do not add bare `std::getenv` in `src/llama-moe-slot*.cpp` (use `src/llama-moe-env.{h,cpp}`) or bare `setenv`/`unsetenv`/`__system_property_get` in `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp` (use `android_env_guard.h` RAII `ScopedEnvGuard`). All background pools (`kv-pref`, `kv-io-*`, `ple-madv-*`, `moe-pf-*`, `moe-io-*`) must use `src/llama-thread-affinity.h` to exclude Prime big cores and set `nice(+4)`.
- **Android JNI, Bionic ABI, and FastRPC Packaging**:
  - Never mark JNI-invoked Kotlin methods `internal` (name mangling breaks `GetMethodID`); preserve the `LlamaEngine.kt` native contract (`40` `external fun` + `@Keep private fun onPrefillProgressFromNative`).
  - Capture `val selfJob = coroutineContext[Job]` **before** entering `withContext(...)` (`coroutineContext[Job]` inside `withContext` is the child `Job`).
  - Guard API>=26 Bionic symbols (such as `mallopt(M_PURGE, 0)`) with `__ANDROID_API__ >= 26` or `dlsym`: CLI builds targeting API 34 compile them, while APKs with `minSdk=24` fail to link.
  - Verify every `dlsym(...)` symbol with `readelf -Ws` (e.g., `AThermal_*`, not `AThermalManager_*`).
  - Keep `useLegacyPackaging = true` and 16 KiB ELF `LOAD` alignment (`0x4000`) for Qualcomm FastRPC compatibility.
  - Use `ExpandedRecyclerView` (`MeasureSpec.AT_MOST(Int.MAX_VALUE shr 2)`, `canScrollVertically() = false`) inside Android `ScrollView` containers to avoid viewport clipping.
- **Test & Hygiene Guards**: Guard `<200 us` wall-clock assertions in `tests/**` with `#if !defined(__SANITIZE_ADDRESS__)`; bracket process-grep patterns (`pgrep -f '[l]lama-server'`) to avoid self-matching `sh -c`; normalize backend strings via `normalize_dense_backend_code()` in `Android-App/**`; and guard desktop UI targets (`add_subdirectory(ui)` / `ui-assets.cmake`) with `if (NOT ANDROID)`.

---

## 2. Hexagon HTP Kernels, HVX/HMX Dispatch & Quantization Dead Ends

### 2.1 Falsified Kernels, Dispatch Thresholds & Quantization Experiments

| Falsified Hypothesis / Config | Measured Regression / Failure | Verified Root Cause & Required Invariant |
|---|---|---|
| **Force dense `Q4_0`/`Q4_K`/`Q6_K` `m=5,6` onto HVX instead of HMX** | **`+16.82 ms/step`** slower (HMX beats HVX **`1.38×–4.26×`** at `m=5,6`; `HMX_SMALLM_PIPELINE=1` beats `SEQ` `1.35×–2.19×`). | `htp-mm-dispatch.h` thresholds (`v81/v85: m>=4`, `v79: m>=5`) are already optimal; `m=5,6` dense matmuls are HVX-dequant-bound inside HMX, not HMX-setup-bound. |
| **Pure-HVX `M=6` `Q2_K` (`hc_down`/`hc_up`/`shexp`) on `v85`** | **`+1.15 ms/step`** slower than `v85` HMX. | `v85` HMX pipeline dominates `M=6` narrow-M dense `Q2_K` matmuls over HVX dequant+dot. |
| **Force HVX over HMX (`DENSE_HVX_MAX_ROWS=8`) on `DFlashSpine` (`M=7`, `IQ2_NL` FFN)** | DSP OPBATCH regressed **`+3.44 ms`** (`6,822 → 10,266 us`; `IQ2_NL` FFN `2.1–2.35×` slower on HVX). | Even for `IQ2_NL` weights at `M=7`, HMX decisively beats HVX; `DFlashSpine` latency is 73.2% DDR weight-BW (solved via `FastQuant` weight compression, not HVX dispatch). |
| **Raise `v79` `dense_hvx_max_rows` `4→6` (or bucket `k=3..4` to `B=4` HVX) for `IQ2_NL`/`IQ3_NL` `DFlashSpine`** | Regressed **`+3.14 ms`** (`9.18 → 12.32 ms`) at `2112 MHz` and **`+5.89 ms`** (`14.04 → 19.93 ms`) at `1248 MHz`; `32x4` HVX `m=3..4` regressed `+0.23/+1.04 ms`. | On `SM8750` (`v79`) HMX Turbo, 2-pass HVX at `m=6` and `32x4` HVX at `m=3..4` both trail single-tile HMX; keep `buckets = {1, 2, 6, n_prop}`. |
| **Restrict `SM8975` (`v85`) `MUL_MAT_ID` / `lm_head` to `n_hvx=6`** | Clean controlled sweep proved `n_hvx=8` is **`+13.3%–20.6%` faster** than `n_hvx=6` across `m=7` decode and `m=256` prefill. | Earlier `n_hvx=8` slowdown was a `GGML_HEXAGON_VERBOSE=1` confounder on one side of the A/B run. Keep `n_hvx=8` on `v85`. |
| **Small-`N` `n_chunk` sub-chunking (`target_chunks=4/8/16, max_nc=384`) in `htp-kparams.cpp`** | **`+25% .. +39%`** slower on `2048×512` and `512×2048` dense matmuls. | Per-chunk `work_queue` dispatch + DMA barrier overhead far exceeds prologue/epilogue savings at small `N`. |
| **`hmx_mm_2d_hc_pre_f32` `sp_chunk_cols 2048→1024` at `M<=8`** | **`+0.065 ms/step`** slower. | Extra chunk dispatch and DMA setup overhead outweighs finer VTCM tiling at `M<=8`. |
| **`_Pragma("unroll(4)")` on `<v81` HVX output loops** | **Silicon-level NaN** via `.cur -> .qf32` HVX register spill. | Unrolling HVX loops on `<v81` spills `.cur` accumulators into `.qf32`, corrupting silicon outputs. Use `2×` unroll + scalar tail; enforced by `<v81` `0 cur_qf32` ELF gate. |
| **Four HTP micro-opts (C3a, C3b LUT-less, 2-way `qf32`, C6)** | **C3a `+2.4%`**, **C3b no-LUT `+12.9%`**, **2-way `qf32` `+19%..+37%`**, **C6 no gain**. | Register pressure (`2-way qf32`), LUT removal recomputation penalty (`+12.9%`), and pure DRAM bandwidth ceiling (C6) regress or yield zero gain. |
| **Additional falsified HTP micro-experiments** | `dma_out_spad=512` (`+140.7 ms`), 3-stage scatter on `n_weights==1` (`+132.5 ms`), `vrmpy(Vub, Rb)` `Q3_K 32x4` on `v85` (`+65%`), 2-row `Vqf32` GDN decode (`1.35×–1.67×` slower), `unroll(disable)` on `ceil/log/sqrt_f16` (`1.13×–1.91×` slower). | Also do not retry: 2-bit radix `TOP_K`, `Q2_K vlut16`, `Q6_Vhf_vmpyacc_VhfVhfVhf`, compact 36B `Q8_0 vrmpyacc`, unconditional atomic stealing on symmetric `Gate+Up`, `HC_PRE sp4`, or 2D-DMA FP32 store on dense GEMMs. |
| **Enable `HTP_OP_MOE_MAP_SLOTS` (Stage-2 DSP slot mapping) default-ON on `v81`** | **SHA drift + `+1.6..12 ms`** sync flush overhead. | Introduces numerical SHA drift and synchronous flush stalls on `v81`; keep OFF by default. |
| **Pure low-bit `DFlash2` draft quant (`Q3_K` / `Q2_K` / `Q2_0`)** | Net negative **`-0.49% .. -27.3%`** across all pure low-bit configs. | HTP-tiled `Q3_K` expands to `4.0 bpw` and `Q4_K` to `5.0 bpw`, erasing bandwidth savings while hurting acceptance; use `Q4_0` selector (`selQ4_0`) for `DFlash2`, or `DFlashSpine-FastQuant`. |
| **Sub-4-bit `FastQuant` / `IQ4_NL` double-quant on `DFlash2 R4` (`Q4_0`)** | `DFlash2 IQ4_NL QAT` **`2.9936` (`-1.8%`)**; `DFlash2 FastQuant Gold QAT` (`164.1M`, `3.63 ms`) **`2.8674` (`-6.0% ALL27`)** vs `DFlash2 R4 Q4_0` (`3.0495`). | Without a BF16 checkpoint, `Q4_0 → IQ4_NL` incurs double-quant grid error; under sub-4-bit `FastQuant`, `DFlash2` drops `-6.0% ALL27` (far outweighing `-1.23 ms`), whereas `DFlashSpine-FastQuant` loses only `-0.8%` (`3.4451`). |
| **Dense / PLE weights `< 4-bit` or `Q5_0` PLE** | `Fast-LES-v6` dense/PLE degrades `WT2` PPL **`12.74` vs `9.09` (`Q4_0`)**; `Q2_K` `HumanEval` drops **`81.10% → 68.29%`** (`67/164` repetition cliff); `Q5_0` PLE is non-HTP. | Dense trunk & `shexp`/`hc_*` must stay `>= Q4_0` (`IQ5_NL_G16 + IQ4_NL` dense outperforms `Q4_0`), and never ship `per_layer_token_embd.weight` as `Q5_0` or non-HTP `Q5_K`. |
| **Using `Q3_K` Compact as a speed/memory tier over `Q2_K` on `v85`** | At `~10.1 GiB` ceiling (`W=192` vs `W=144`), `Q2_K` (`57.10 t/s`) beats `Q3_K` (`37.10 t/s`) by **`1.54×`** (`2.52×` vs `Q4_K` `22.64 t/s`); `Pure-NPU IQ2_NL_G16` (`21.83 GiB`, `84.85%`) and `IQ3_NL_G16` (`89.34%`) further dominate `Q2_K`/`Q3_K`. | `Q2_K` (`~40.6 MiB/slot`) vs `Q3_K` (`~51.8 MiB/slot`, `+27.6%`) strictly Pareto-dominates on throughput across all RAM budgets; for Pure-NPU HTP models, prefer `IQ2_NL_G16` / `Mix23` / `IQ3_NL_G16` / `IQ4_NL`. |

### 2.2 Hexagon LLVM 21 HVX / HMX / DMA Hard Invariants

1. **Triple ELF Hard Gate**: Every HTP build must pass all three `objdump` invariants across `v73..v85`:
   - `<v81`: **`0` `cur_qf32`** spills.
   - `v73..v85`: **`0` new `HVX-PRED-SPILL`** (`allocframe >= 0xf80`).
   - `v79/v81/v85`: **`0` `XQF32` hazards** (always forward `-flto` + `-mllvm -enable-xqf-gen=true` on `v79+` to `PIC_SHARED_LD_FLAGS` (`eld`), and convert **`Vqf32 -> Vsf` (`Q6_Vsf_equals_Vqf32`) BEFORE any byte permutation** such as `vror`/`vshuff`/`vdeal`/`vmem` on `v81+`).
2. **Noinline Hot HVX Helpers & `__fp16` PLT Avoidance**: Inlining HVX dequant into `flash_attn_ext_f16_thread` blows the HVX register budget and regresses `F16` by **`2.66×`**. Mark helpers `static __attribute__((noinline))` (`fa_hvx_v_acc_block`) and benchmark **both** `Q8_0` and `F16`. Never call `hvx_vec_splat_f16(float)` inside hot HVX loops (emits `__truncsfhf2@plt` and spills 15–19 HVX regs); pre-extract `uint16_t` f16 bits via `memcpy` + `Q6_Vh_vsplat_R` and outline cold `tanh` softcap helpers as `noinline`.
3. **HVX Numerics & Accumulator Rules**:
   - Keep `32x4` loop accumulators in IEEE `Vsf` (`v_sum_float_c*`), never `v_sum_qf_c*`; compile HVX sims at `-O3` with `static volatile` fn-ptrs, runtime `K`, and explicit `isnan`/`isinf`.
   - Never splat raw `qf16` `0x5082` into `Q6_Vqf16_vmpy_Vqf16Vqf16` (use IEEE FP16 `0x0909` + `Vqf16Vhf`).
   - Mask dynamic `Q6_R_vextract_VR` mod 128 and avoid `>= 2` extracts on the same vector.
   - Clamp `exp(x)` at `0x42B17217` (never `0x42B17218` `sNaN`).
   - Do not alias `HVX_Vector * restrict tmp` via typed `int32_t * restrict` pointers in VTCM — use `HVX_VectorAlias *` (`hvx-types.h`) so Clang `-O3` TBAA cannot hoist stale reads.
4. **Sim `--bench`, Fusion & `kparams` Guards**:
   - Never set `use_hw_vtcm=false` in `test-*-sim.c` `--bench` paths.
   - Never submit Hexagon HW 2D-DMA with `src_stride == 0 && nrows > 1`.
   - Multi-slab coalesced 1D DMA must gate on `vtcm_tile_bytes == tile_bytes` (not `k_tiles == 1`).
   - MoE fusion passes in `htp-fusion.cpp` must cover `HTP_OP_MUL_MAT_ID_CHUNKS` alongside `SLAB_N` (production `CHUNK_PAGING=1` routes to `CHUNKS`), and guard view elision with `ggml_hexagon_tensor_is_fuseable()`.
   - Never leave an unconditional `if (kparams-><field> != 0) return HTP_STATUS_NO_SUPPORT;` before code that uses `kparams-><field>` later in an HTP `*.c` kernel.
   - Use precondition-free `std::min(hi, std::max(lo, val))` instead of `std::clamp` when `hi < lo` is possible.

---

## 3. MoE Scheduling, Eviction & Android UFS 4.0 I/O Dead Ends

### 3.1 Falsified MoE Runtime, Cache & UFS I/O Hypotheses

| Falsified Hypothesis / Config | Measured Regression / Failure | Verified Root Cause & Required Invariant |
|---|---|---|
| **Tail-miss pruning or hot-cold tiered expert quantization (`W→256` NO-GO)** | **REJECTED (Mandate + 3-Wall NO-GO)**: all-256 `Q2_0` needs `8.44 GiB > 6.77 GiB`; 1-bit `Q1_0`/`IQ1_S`/`IQ1_M` PPL rises **`+20%..+63%`** (OOS **`+126.9%`**). | `zh`/`en` cross-domain expert Spearman correlation is `rho = -0.0452`; Oracle Cold-140 experts still carry `21.5%–30.9%` of traffic. *(Bonus bug noted: `quantize_row_q2_0_ref` in `ggml-quants.c:74` had a `3.80×` MSE bug.)* |
| **Linux `io_uring` (`io_uring_setup()`) for Android MoE UFS async I/O** | **`EACCES` hard failure** on Android 16 (both `adb shell` and App across `SM8750` and `SM8850`). | Android seccomp/SELinux policy blocks `io_uring_setup()` for both shell and unprivileged App contexts. Never call `io_uring_setup()` on Android. |
| **`O_DIRECT` directly into ION/DMA-BUF (`rpcmem` & `/dev/dma_heap/system`)** | **`-EFAULT` hard failure** across both `SM8750` and `SM8850`. | ION/DMA-BUF user mappings carry `VM_PFNMAP`, blocking kernel `FOLL_PIN` required by `O_DIRECT`. Must bounce via a page-aligned host/anon buffer (`mt_pread_bounce_to_ion`) or `libaio` pipe. |
| **Single-thread `libaio_pipe_to_ion` at `QD>=4` on `SM8850`** | Collapses to **`1,890 MB/s`** vs `mt_pread` **`3,717 MB/s`** (`rand_1875k QD=4/8`). | Single-thread `libaio`+pipe serializes splice/ION copies at `QD>=4` on `SM8850`. Use **2–4 parallel workers with total `QD=4..8`**. |
| **`mt_pread` at `QD=16/32` on UFS 4.0 (`SM8750`)** | Degrades **`3,580 → 3,050 MB/s`** (`rand_1m` `mt_pread_bounce_to_ion` `QD=4→32`). | Thread contention and syscall overhead throttle the UFS queue at high QD; use `libaio` / `QD=4` (`3.91 GB/s` ceiling, `+29.7%` at `QD=2`). |
| **Blanket sub-expert split on UFS 4.0** | Loses **`-16.9%` (`SM8750`) / `-31.5%` (`SM8850`)** vs contiguous expert reads. | Contiguous reads dominate when multiple experts miss; apply sub-expert split (`s=3..4`) **only** for `1–2` misses/layer (`!bg_prefetch_active`). |
| **Demand-only `LLAMA_MOE_MERGE_READS=2` on `SM8975` (`v85`)** | SLC thrashing regression (`v85`); **`+1%–4%` higher `pread_ms`** at low `W` (`prefetch_depth=0`). | Merging demand-only reads serializes/delays parallel `io_pool` completions and thrashes SLC on `SM8975`; keep **`LLAMA_MOE_MERGE_READS=0`** default. |
| **Disable MoE lookahead prefetch (`prefetch=0`)** | **`-17.1%`** throughput (`43.1 → 35.75 t/s`, `127.89 ms/step`), on-demand misses jump `15–19 → 42–64`, `install 120 → 318 ms`. | Background lookahead continuously populates `pfcached`; disabling it exposes raw UFS tail latency on every step. |
| **Stricter `0/1` near/far lookahead precision gate** | **`-2 t/s` over-pruning regression** on `zh_qa`. | Dropping `rank=2..3` near candidates starves helpful lookahead prefetches on prose/QA; use the **`1/3` near/far consensus gate** (`k>=2: votes>=2\|\|rank<=1`, `k==1: votes>=2\|\|rank<=3`). |
| **2-hit ghost admission + streaming miss bank / `S3-FIFO` at low `W`** | Ghost/Streaming **`-0.85%..+4.62%`** vs LRU; `S3-FIFO` at `W=96` causes **`+8.96%` miss regression**. | Qwen4 routed experts exhibit **1–5 token burst locality**; requiring 2 misses to admit misses bursts, and cold-start `S3-FIFO` evicts active working sets. Use **`Log2-LRFU (H=24) + Rank`** (`-5.1%..-7.9%` misses at `W<=128`). |
| **Manual static `chunk_budget_chunks=141/160` override on 16 GB devices** | **`-12.0%`** (`37.9 t/s` at `bc=141`, `40.8 t/s` at `bc=160` vs `43.1–45+ t/s` auto-planned). | Manual static chunk budgets under-allocate or upset resident-window vs prefill-bank balance managed by `moe_plan_memory()`. |
| **Intra-layer `decode_split_overlap` on narrow `n_rows=1..3` steps** | **`+16–18 ms/step`** slower on `n_rows=1..3`. | Splitting a tiny DSP batch across Phase A + Phase B adds FastRPC round-trip overhead exceeding miss-I/O overlap savings; keep **`kAutoMinRows=4`** (or calibrated low-row gate) rather than unconditional split. |
| **Direct embedding-matmul `L0` prefetch (`RMSNorm(embd) @ W_L0`) & 1-step lag `E_true(t-1)`** | Only **`24.5%–33.2% P@4`** (direct embd) and **`15.6%–17.5% P@4`** (`E_true(t-1)`). | `L0` GDN cosine shift (`cos = 0.25`) breaks linear embedding proxies and 1-step lag misses transitions; use an online **`48 KiB` `L0` Token-ID LUT** (`89.0%` hit `P@4`). |
| **Cross-chunk `L0` prefetch (`L=38 → next L=0`) on 40-layer Qwen4** | Hard Bank-0 parity collision (`38 % 2 == 0` and `0 % 2 == 0`). | Would require a 3rd prefill bank (`+128–330 MiB`), while aligned 2-bank prefill already drives warm `l0_wait` to `0.1 ms` (`0.00%`). |
| **`LLAMA_MOE_PREFILL_MAX_RUN_EXP=16` on UFS 4.0 prefill** | Collapses UFS BW **`4.25 → 2.43 GB/s`** (`559.5 → 428.7 t/s`). | `16 MiB` scratch cache thrashing + tail imbalance degrades `O_DIRECT` span throughput; keep **`8` / `8 MiB`** and `IO_THREADS=8`. |

### 3.2 Mandatory MoE Pool & Paging Invariants

- **SM8975 (`v85`) ION Panic Guard**: Never run `DECODE_WINDOW > 0` without `LLAMA_MOE_CHUNK_PAGING=1` (contiguous 5–10 GiB ION allocations trigger kernel panics/reboots).
- **`SM8750` (`v79`) Non-Paged `dma64=0` Coupling**: When `ggml_backend_hexagon_has_dma64` is false, force **both** `LLAMA_MOE_CHUNK_PAGING=0` and `LLAMA_MOE_SHARED_PF_DEC_POOL=0` cleanly (`W=96` dynamic window), and set `LLAMA_MOE_DYNAMIC_WINDOW=1 LLAMA_MOE_OWNERSHIP_GROUP=1` on `v79` CLI runs to avoid `fit_vmem` thrashing.
- **Worker Exception & Atomic State Guards**: `moe_io_pool::ensure_threads()` runs worker lambdas without `try/catch` — wrap every `io_pool.run(...)` lambda body in `try/catch` + RAII state guards so exceptions never `std::terminate()` or livelock CAS flags. In 3-state `O_DIRECT` fallback probes (`g_o_direct_target_state`), handle `1->2` via `exchange(2)`/CAS loop, and store `g_io_demand_priority` **before** spawning `io_pool` threads.
- **Lookahead Step-Down Denominator & Drain Ordering**: Gate lookahead step-down (`16->4` & `4->0`) on **saved-miss share** `pf_used / (pf_used + demand_misses)` (not `pf_used / unique_experts`) and enforce `severe_waste_min_hit = 100 - up_to_high_miss_pct + 4` unconditionally to prevent `16<->4` oscillation. Drain background prefill/delta-prealloc threads before `trim_chunk_pool_one` / `pressure_step` (never inside `restore_chunk_pool_one` to avoid lock inversion).
- **Fastpath & Dekker `seq_cst`**: Bump `dsp_fastpath_gen` via `invalidate_dsp_fastpath_layer` / `invalidate_all_dsp_fastpath` on every slot-table clear/reset. Both consumer (`sleeping=1`→load `seqn`) and producer (`seqn++`→load `sleeping`) sides of DSP futex sleep elision must use `memory_order_seq_cst`.

---

## 4. Speculative Decoding (`DFlash2` / `DFlashSpine` / `DDTree`) & Alignment Dead Ends

### 4.1 Falsified Depth, Tree, Alignment & Serving Hypotheses

| Falsified Hypothesis / Config | Measured Regression / Failure | Verified Root Cause & Required Invariant |
|---|---|---|
| **Increase Qwen4 verify depth to `n_max=6` (7-row verify)** | **`+21 ms/step`** (`102 → 123.66 ms/step`), throughput drops **`44.8 → 39.06 t/s`** despite `AL 4.57 → 4.83`. | Expanding verify rows `6 → 7` widens MoE expert union (more UFS misses) and crosses the HTP 6-row kernel/GDN snapshot cliff. |
| **Increase Qwen4 verify depth to `n_max=7` (8-row verify)** | **`159.61 ms/step`**, throughput collapses to **`30.84 t/s`** (**`-31%`** vs `n_max=5`); triggers `+9.5–9.9 ms` `t_base` cliff (`26.49` vs `29.44 t/s`) even with `DFlashSpine`. | Severe MoE expert-union explosion + HTP 8-row verify latency cliff (applies equally to naive `m=8` `DDTree-7` — target `m=6` `DDTree-5`). |
| **Unbounded `n_max=5` speculative depth at `W=32..40`** | **`-56% .. -58%`** throughput collapse (`1.4 GiB/step` UFS traffic). | When verify rows `m = n_max + 1 > window_max_rows = floor(usable/8)`, every step falls out of the decode window into cold bank mode (`0%` window reuse). Enforce `k <= max(0, window_max_rows - 1)`. |
| **Hard-cap `k <= 3` globally on `Q4_0 W<=96`** | **Regressed 4-prompt mean `-3.68%`** (`19.79 → 19.07 t/s`) and **`4k_en_code_edit -13.98%`** (`25.84 → 22.23 t/s`) in thermal-balanced ABBA on `SM8850`. | With `decode-split=auto`, `Log2-LRFU`, and `live_union`, high-acceptance `4K` code (`p_geo=0.96`) keeps `83%` hit rate at `avg_k=5.15–5.74`, while low-acceptance `8K` QA already settles near `avg_k ~ 3.1` under `io_adapt`. Do not hard-cap `k<=3` globally; reserve `K=3` capping for specific LRU-cliff regimes (`Q4_0 W=88` long-context). |
| **Empirical per-`k` `obs_io_ms_ema[k]` + lowered `prior_row_compute_frac` on `Q4_0 W=88`** | Regressed `Q4_0` **`8K -3.1%`**, **`16K -1.4%`**, 6-prompt mean `-0.18%` across `28` `SM8850` runs. | At `Q4_0 W=88`, widening verify rows to `k>=4` crosses a sharp **`+21–28 ms` LRU window-thrashing cliff** (`mr` jumps `2.5–4.5×`); optimistic per-`k` EMA chases `k=4..6` into the cliff. |
| **Static Speculative Trees (`Static-5 [d4+b2]`, `Static-7 [5+2]`, `Static-7 [top3]`)** | **`-1.4% .. -12.1%` AL** vs same-budget Chain (`Static-7 [top3] -12.1%` on Qwen3.5; `Static-5 -1.6%` on Qwen4). | Fixed wide branches waste verify slots on low-entropy code/math/agent tokens. **Must use Conditional Best-First Dynamic `DDTree` (`T ≈ 1.2–1.3`)** (`+6.3%..+11.4%` AL). |
| **Global default-ON `DDTree=1` across all drafts (`Stock Q4_0` / `llama-server`)** | Regresses Stock `Q4_0` / `llama-server` `zh_fib` by **`-4.8% .. -14.6%`** and alters greedy `temp=0` hashes. | Tree verify overhead outweighs acceptance gains on low-entropy/code chains (`zh_fib`); keep `DDTree` **opt-in (default OFF)**. |
| **Porting target `aux_head` dynamic pooling directly to Qwen4 `DFlash2`** | **`+3.73 ms`** full-vocab head penalty + majority non-full-accept rollback at `n=5`. | Full-vocab head latency outweighs pooling savings when `n=5` falls back on >50% of steps without full acceptance. |
| **Train `DFlash2` with `80% causal` mask or `B=4,6`-only block sizes for HTP `n_max=6`** | `SL80K_FT` **`AL 4.741 → 3.657` (`-22.9%`)**; `Fast-LES-Q4_0 W=192` dropped `61.62 → 43.08 t/s`. | HTP runs `DFlash2` **`100% non-causal` (`causal_attn=0`) at `n_max=6 (B=7)`**; training with `80% causal` and `B=4,6` causes severe train-serve mismatch. Always train with `noncausal_prob=1.00` and include `B=7` (`6,7`). |
| **`pack_seqs=4` in `dump_dflash_data` or 2-GPU DDP at `eff_batch=4`** | `pack_seqs=4` **corrupts `qwen4exp` GDN/PLE parity (`max_dh=9.11`)**; 2-GPU DDP `eff_batch=4` takes `24.7 s` vs `24.4 s` 1-GPU `micro_batch=4`. | Packed multi-sequence batches leak/corrupt GDN/PLE state — keep **`pack=1`** (3-worker/GPU sharding). Small-batch DDP comm cancels scaling — run 1 arm per GPU. |
| **Joint-head fine-tuning on ~1.4K-seq `DFlash2` drift alignment** | Overfits (`W=192 zh_fib 41.72` / `AL 3.413`, `zh_qa 28.37 t/s`) vs frozen shortlist head (`51.10` / `AL 4.339`, `30.34 t/s`). | Updating the 81,920-row shortlist `output.weight` on ~1.4K sequences overfits rare-token logits; freeze the shortlist head (`+22.5%` `zh_fib`, `+6.9%` `zh_qa` on `SM8850`). |
| **Freeze `bf16` shortlist head instead of exact `fake_q4_0_triton` head for quantized alignment** | Loses to `fake_q4_0_triton` frozen head across all 3 target tiers (`Fast-LES-Q4_0`, `Q3_K`, `Q4_0`). | Unquantized `bf16` shortlist head leaves train-time activations mismatched against the deployed `Q4_0` shortlist `output.weight`. |
| **Naive 50/50 souping of independent `DSpine` runs or Hybrid `MiniTail-GRU` selector** | Naive 50/50 soup degraded Live-27 AL **`4.095 → 3.746`**; `MiniTail-GRU` trailed Pure `MarkovR256Q8` on GSM8K (`3.794` vs `4.128`) and added CPU GRU latency. | Independent `DSpine` runs learn unaligned trilinear Markov selector bases (unlike shared-base `DFlash2` fine-tunes). Use Pure `MarkovR256Q8` (`0.00 ms` HTP0 overhead) + sharper early-slot `--gamma 0.22`. |
| **Drop `DFlashSpine` from `2-GDN` to `1-GDN` (`203M`)** | **Regressed `-7.61%` vs `DFlash2 R4`** (`38.60` vs `41.78 t/s`) and **`-12.7%` vs `2-GDN FastQuant A2Pareto`** (`44.20 t/s`) despite `t_dft=6.11 ms` (`-0.25 ms`). | Dropping the 2nd GDN layer saves only `0.25 ms` on silicon while collapsing `AL` (`4.582 → 4.214`) and losing `-5.36 t/s` (`zh_fib`) / `-9.46 t/s` (`en_code`). Keep `2-GDN`. |
| **Pass `-ot per_layer_token_embd\.weight=CUDA0` on `IQ4_NL` / `IQ5_NL_G16` PLE GGUFs** | **`12×` CUDA slowdown** (`4.5 tok/s` vs `~95 tok/s` rollout; eval stalls). | `ggml/src/ggml-cuda/ggml-cuda.cu` lacks `GGML_TYPE_IQ4_NL` in `GGML_OP_GET_ROWS`, forcing an `11 GiB` GPU→CPU PCIe copy on every token. Pass `-ot 'per_layer_token_embd\.weight=CPU'` when PLE is `IQ4_NL`/`IQ5_NL_G16`. |

### 4.2 Speculative Serving & Zero-KV Invariants

- **Draft KV Precision**: Keep `DFlash` draft KV as **`F16`** when the target model uses `Q8_0` KV >8K (`graph<true>` skips KV rotation).
- **Zero-KV `DFlashSpine` Reuse Guards**: Any zero-KV draft sharing `tgt_kv` / `tgt_recr` raw pointers must check `tgt_kv->get_storage_gen()`, `tgt_recr->buffer_generation()`, and `tgt_kv->get_kv_alloc_size()` in `allow_reuse()` / `can_reuse()` (bucketed `qsa_n_kv = 2048` masks page growth past 2048). Similarly, `llama_io_write_device` must check `org0->buffer == src1->buffer && org0->data == (char*)src1->data + org1->view_offs`.
- **Resident Plain-CPU Selector Tables**: Keep `DFlashSpine` Markov selector (`selector_prev`/`selector_next`) and shortlist tables in resident plain `CPU` heap (`select_plain_cpu_buft()`, `load_mode=none` on non-mmap HTP) — file-backed `CPU_Mapped` + `MADV_RANDOM` allows `kswapd` to evict clean pages under 16 GiB mobile pressure, causing 30–80 serial 4 KiB UFS major faults/step (`sel-walk 3.86 → 0.017 ms`).
- **Adaptive Controller & Metadata Detection**: Never bypass `window_max_rows - 1` or `predict_tps(k)` with hardcoded constants; clear mutually exclusive draft flags in `common_speculative_init`; detect `dspine` by `general.architecture == "dspine"` (and check `"dflashspine"`/`"dspine"` before `"dflash"` in Android `BenchmarkRunner.kt` `classifySpeculativeLabel()`); use `avg_layer_bytes` (not `layer0_bytes`) so heterogeneous `Mix23` models do not split-brain.
- **CUDA Dynamic-Tree & Non-HTP Serving Traps**: Bypass CUDA Graph capture for dynamic-tree `SSM_CONV` / `GATED_DELTA_NET` (`tree_parent` staleness flips CUDA DDTree AL negative `-3%..-13.4%`), disable `LLAMA_Q4_HC_FUSED` (`q4_hc_fused=false`) on non-HTP GPUs (default `true` emits 323 CPU splits = `326` graph splits and `2.0×–4.9×` slowdown), and avoid `LLAMA_QWEN4_RS > 0` on batched CUDA serving (`[TAG_RECURRENT_ROLLBACK_SPLITS]` in `src/llama-memory-hybrid-idx.cpp:86` incurs a `2.81×–3.32×` `split_seq` penalty at `B=8..16`).

---

## 5. Long-Context (`32K–1M`) & KV Offload Dead Ends

### 5.1 Falsified Long-Context & Streaming KV Configs

| Falsified Hypothesis / Config | Measured Regression / Failure | Verified Root Cause & Required Invariant |
|---|---|---|
| **`ubatch=1536` on `SM8850` (`v81`) or `SM8975` (`v85`)** | VTCM overflow on 8 MiB `SM8850` (`v81`); decode collapse / R2 hang on `SM8975` (`v85`). | Hard SoC VTCM ceiling: keep **`u1024`** maximum (`HMX_QUEUE_POLL_COUNT=64000` also regresses `+0.15 ms` via SMT worker contention). |
| **Global `effective_ubatch_for_n_kv` shrink (`1024→128`) for 1M prefill** | Collapses 1M prefill **`6.4×` (`262 → 41.1 t/s`)**. | Shrinking global `ubatch` forces `8×` redundant 40-layer MoE UFS sweeps instead of bounding only QSA/FA intermediate tensors. |
| **Unaligned streaming KV `::fdatasync` + QSA LRU=0 at `32K–1M`** | **`5.77 t/s`** decode (`200–340 MiB/step` cold UFS reads) + **`10×/chunk` and per-step `fdatasync` stalls**; `v_cells`+`std::set` adds `~1.9 KiB/tok` (`~1.9 GiB` at 1M). | Non-64-aligned chat prefix (`13 tok`) forces `::fdatasync(fd_)` on every chunk and decode step; QSA LRU=0 re-reads cold UFS blocks every step. |
| **Enable QSA Part C (`HTP_GET_ROWS_KERNEL_EXPAND_ADD`) default-ON with scalar gather** | **`16K` Prefill `-29%`** (`505.5 → 359.0 t/s`, `+12.4 s`), **`8K` Decode `+4.42 ms/step`** (`656` vs `214 us/L`) on `SM8975` (`v85`). | Scalar `get_rows_expand_add_range()` (`get-rows-ops.c`) executed scalar per-row `gath_buf[k] = score_vtcm[idxs[k]]` (`1024×7936` in prefill). Only enable default-ON with vectorized HVX `Q6_vgather_ARMVw` (`3.06×` prefill / `13.76×` decode). |
| **Short system-prompt split (`server-context.cpp`), `PREFILL_BANKS=1` 2-wave split, or mid-PF `shrink_elastic_compute` (`<=256` tail)** | `~400–500 ms` wasted UFS sweep per chat; `~1,200 ms` `wait_pf` stall capping `1K–10K` prefill at `303–337 t/s`. | Splitting a short 29-tok system prompt or `L=128..512` chunks triggers extra full-layer UFS sweeps and barriers; keep `PREFILL_BANKS=2` under `SHARED_PF_DEC_POOL=1`, `LLAMA_DFLASH_SWA_SKIP=1`, single-pass prompt prefill, and avoid mid-prefill `shrink_elastic_compute` (`llama-context.cpp`). |

### 5.2 Mandatory Long-Context, KV Offload & Server Invariants

- **KV `prepare()` SWA Purity & `IDLE_EVICT` Server Restoration**: Enforce `allow_reclaim = false` / `in_prepare` inside `llama_kv_cache::prepare()` so speculative planning never mutates or frees SWA KV buffers. Because `server_context_impl::update_slots()` calls `llama_memory_seq_pos_min()` before `llama_decode()`, auto-restore `IDLE_EVICT` at the server entry boundary to prevent `SIGABRT`, and validate every KV/Server/Spec change with `test-server-e2e-smoke` and `test-server-paged-kv`.
- **1M Split Streaming KV & Double-OOM Reset**: Under `1 GiB` `opt_mbuf_static`, split 1M `Q8_0` Full-Attn staging (`1,088 MiB`) into `stream_buf_k` (`544 MiB`) + `stream_buf_v` (`544 MiB`) with host staging `<= 34 MiB` (`16384` tokens) and `unlink_on_open = true` (zero flash leak on `SIGKILL`/LMKD). In `llama_kv_cache::resize_storage()`, if rollback also fails under double-OOM, reset `n_pages_alloc = 0, kv_size_alloc = 0, ++storage_gen, ++buf_gen` (and `stream_saved_bytes = 0`) so `graph_cache` never UAFs freed staging pointers.
- **All-SWA Checkpoints & Partial VTCM Gather**: All-SWA DFlash prefix skip `keep_from` must reserve full `create_checkpoint()` margin whenever `n_ctx_checkpoints > 0`; partial VTCM `act_f16_cache` (`cache_tokens < n_tokens`) requires `direct_src_aligned` before DDR gather.
- **DSP `mmap_hash` Unmap State Machine (`main.c`)**: Serialize `ctx->mmap_hash`, `ctx->mmap[]`, and `ctx->mmap_stats` under `mmap_slot_lock(ctx)` while keeping blocking `htp_mmap()`/`htp_munmap()` outside the spinlock. Keep `fd` indexed with `HTP_BUF_RESERVED` across unlocked `htp_munmap()`, wait/retry on `HTP_BUF_RESERVED` hits, and remove `fd` from `mmap_hash` **only after `htp_munmap()` succeeds**.
