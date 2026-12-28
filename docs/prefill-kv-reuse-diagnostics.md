# Prefill & KV Reuse Diagnostics Reference

This document is the canonical reference for per-request prefill, prefix-cache, and KV-snapshot diagnostics in MobiInfer-Android (`server_context`, Android `LlamaEngine`, and the embedded `/v1/chat/completions` Local API).

## 1. Where Diagnostics Appear

Each completed, cancelled, overflowed, or failed chat request emits two privacy-safe structured log lines (no user prompt text, assistant replies, or local file paths):

- `[request]` — token accounting (`prompt_tokens`, `cached_tokens`, `eval_tokens`), prefill/restore/eval/TTFT/decode/total timings, KV cache usage/capacity/overflow/mode, prefix cache source, and inter-request lifecycle deltas (`model_reloaded`, `ctx_reset`, `session_recreated`, `pressure_evicted`, `slot_reset`).
- `[kv-snapshot]` — disk snapshot store state (`enabled`, `propagated`, `store`, `min_tokens`), per-request restore/save/invalidation outcomes, cumulative store counters (`stats=h/m/s/e/c`), and (for Legacy MoE JNI only) `sysprompt=...`.

They are delivered simultaneously to:

1. **In-app Runtime Logs** (`RuntimeLogBuffer`) and exported **Diagnostic Report** (`## Recent Request Diagnostics` section, last 32 lines).
2. **Android `logcat`** (tag `LlamaEngine`, level `INFO`, plus native `[kv-snapshot]` lifecycle/HIT/SAVED/FAILED lines under `LlamaJNI` / `MoeRuntime`).
3. **Embedded HTTP `/v1/chat/completions`** (opt-in, backward-compatible): when the client sets `mobi_progress: true` (used by the Android app), `return_progress: true`, or `stream_options.include_usage: true`, the final completion payload includes:
   - `mobi_diagnostics`: structured JSON object with the exact server-side token, timing, KV ledger, slot reset, and KV snapshot fields.
   - `timings.prompt_restore_ms`: emitted inside `timings` when a disk KV snapshot restore occurred (`> 0`).
   - *(On the Legacy MoE JNI and Dense Direct-JNI paths, `LlamaEngine` reads the same JSON schema via `nativeReadLastRequestDiagnostics()`.)*

---

## 2. Quick Triage: Why a Repeated Prompt Did Not Speed Up

Inspect the `[request]` and `[kv-snapshot]` lines for Run 1 and Run 2 side by side:

| Observation on Run 2 | Root Cause | Key Fields to Confirm |
| --- | --- | --- |
| `cached_tokens = prompt_tokens - 1`, `eval_tokens = 1`, `prefill_ms` dropped sharply, yet UI `Prefill tok/s` looks **lower** | **Measurement-formula artifact** (`1 / prefill_ms` on 100% prefix hit); cache *did* hit | `prefix_src=ram_slot` (or `disk_snapshot`), `eval_tokens=1`, `ttft_ms` / `prefill_ms` much smaller than Run 1 |
| `cached_tokens > 0`, `prefill_ms` small, but `total_ms` stayed high or slower | **Decode or thermal throttling**, not prefill miss | `decode_tps` dropped vs Run 1, or `gen_tokens` differed |
| `cached_tokens > 0`, `prefix_src=disk_snapshot`, `restore_ms` large | **Disk snapshot hit**, offset by UFS restore I/O | `restore=hit`, `restore_ms` dominates `prefill_ms` |
| `cached_tokens = 0`, `ctx_reset=1` or `session_recreated=1` or `model_reloaded=1` | **Context reset / new chat / reload** cleared live slot KV before Run 2 | `lifecycle_reason=...`, `slot_reset=1(...)` or `slot_reset=0(prefix_mismatch)` |
| `cached_tokens = 0`, `restore=skip_below_min_tokens` | Prompt is shorter than `min_tokens` (`4096`) after a slot clear/new chat, so disk snapshot never saved or restored | `prompt_tokens < 4096`, `save=skip_below_min_tokens` on Run 1 |
| `cached_tokens = 0`, `restore=skip_strict_prefix` | Hybrid/recurrent model (`n_swa == 0`, non-part `seq_rm`) requires prompt length strictly greater than saved snapshot length (`prompt_len > saved_tokens`) | `restore=skip_strict_prefix` on exact-length repeat after reset |
| `cached_tokens = 0`, `pressure_evicted=1` or `slot_reset=1(kv_evicted_no_snapshot)` | **OS memory pressure** evicted KV between turns | `pressure_evicted=1`, `slot_reset=1(kv_evicted_no_snapshot)` |
| `cached_tokens = 0`, `restore=skip_swa` / `skip_media` / `skip_spec_mismatch` / `skip_draft_mismatch` | Model architecture, media input, or runtime/draft config mismatch prevented disk snapshot reuse | See §5 skip & invalidation table |

---

## 3. `Prefill tok/s` Formula & Measurement Scope

Both `server_slot::get_timings()` (`tools/server/server-context.cpp`) and the Android chat bubble speed badge (`ServerFirstChatBridge.toPerformanceMetrics()`) compute:

```text
eval_tokens = prompt_n                       # newly evaluated (non-cached) prompt tokens
prefill_ms  = prompt_ms                      # wall-clock from SLOT_STATE_STARTED to 1st sampled token
Prefill tok/s = eval_tokens * 1000 / prefill_ms
```

### What `prefill_ms` includes

`prefill_ms` is the full prompt-processing wall-clock interval on the server slot:

```text
prefill_ms ≈ snapshot_restore_ms + vision_encode_ms + prompt_eval_ms
```

- `snapshot_restore_ms` (`restore_ms`): disk I/O + state load time when restoring a session KV snapshot from storage (`0` on RAM hit or cold miss).
- `vision_encode_ms` (`vision_ms`): multimodal projector encoding time when images/audio are attached (`0` for text-only turns).
- `prompt_eval_ms` (`eval_ms`): actual forward-pass compute time for `eval_tokens`.

### Why a 100% repeated prompt can display a *lower* `Prefill tok/s`

When a repeated prompt matches 100% of the cached prefix, `server_context` (`[TAG_PROMPT_LOGITS]`) intentionally decrements the cached prefix by 1 token (`n_past--`) so the model evaluates `eval_tokens = 1` token to produce logits for sampling the first output token:

- Cold Run 1 (example): `prompt_tokens=2048`, `cached_tokens=0`, `eval_tokens=2048`, `prefill_ms=4000 ms` → **`Prefill tok/s = 512.0`**.
- Warm Run 2 (100% RAM hit): `prompt_tokens=2048`, `cached_tokens=2047`, `eval_tokens=1`, `prefill_ms=220 ms` → **`Prefill tok/s = 4.5`** — even though prefill wall-clock latency dropped **18×** (`4000 ms -> 220 ms`)!
- Warm Run 2 (disk snapshot hit): `eval_tokens` is small while `prefill_ms` includes `restore_ms`, so `eval_tokens * 1000 / prefill_ms` appears even lower despite major wall-clock savings.

Because the UI badge keeps `eval_tokens * 1000 / prefill_ms` for backward compatibility, always evaluate prompt-reuse speedups using `cached_tokens`, `eval_tokens`, `prefill_ms`, `eval_ms`, `restore_ms`, and `ttft_ms` in `[request]`.

---

## 4. `reopened`, `propagated`, `attached`, and the Two Snapshot Stores

### Meaning of `[kv-snapshot] configured:` at startup

At app startup, `LlamaEngine` calls `nativeConfigureKvSnapshots(...)` (`Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp`), which logs:

```text
[kv-snapshot] configured: enabled=1 max_mib=2560 reopened=1 propagated=0 min_tokens=4096 store_open=1
```

| Field | Exact Meaning & Trigger Condition |
| --- | --- |
| `enabled` | User preference (`1` = disk KV snapshots enabled, `0` = disabled). |
| `max_mib` | Configured disk budget in MiB (default `2560` MiB = 2.5 GiB, max `8` LRU entries). |
| `reopened` | `1` when the native `llama_kv_snapshot_store` instance was created or recreated (first init, snapshot directory changed, or `max_mib` changed); `0` when an existing open store was reused with only a toggle update. |
| `propagated` | `1` **only** if `reopened=1` happened while an embedded `MoeRuntime` was **already loaded**, immediately pushing the new store handle into the live server. **`propagated=0` at app startup is normal and expected**: no model is loaded yet when `LlamaEngine` initializes. |
| `min_tokens` | Minimum prompt token length required before saving/restoring a disk snapshot (`4096`). |
| `store_open` | `1` if the snapshot directory opened cleanly on disk; `0` if directory creation/manifest open failed. |

When a model later loads into `MoeRuntime`, the runtime attaches the store to `server_context` and logs:

```text
[kv-snapshot] attached: enabled=1 store_open=1 attached_live=1 min_tokens=4096 max_mib=2560 entries=0
```

Look for `propagated=1` in per-request `[kv-snapshot]` lines (or `attached_live=1` at model load) to confirm the active `server_context` has the disk snapshot store wired up.

### Expected speedup & limits (two distinct stores)

MobiInfer-Android maintains **two separate disk KV snapshot mechanisms** plus **live slot RAM**:

1. **Live Slot RAM (`prefix_src=ram_slot`)** — zero disk I/O.
   - Reuses whatever prefix currently resides in slot 0 when `cache_prompt=1` and no reload, context clear, conversation switch, or memory-pressure eviction occurred.
   - Note: Android sets `cache_ram_mib=0` by default (to avoid reserving up to 8 GiB of extra RAM prompt cache; overridable via model `runtime.json` `"cache_ram_mib"` or `debug.mobiinfer.cache_ram_mib`). Therefore, **only the active slot 0** remains in RAM between requests unless disk snapshots are used.
2. **Session Disk KV Snapshot Store (`llama_kv_snapshot_store`, `store=session_disk`)** — `<appFilesDir>/kv_snapshots/`, default `2560 MiB`, `max_entries=8`, `min_tokens=4096`, `resave_delta=2048`.
   - Active on all models served by `server_context` (all MoE models and Dense models with `dense_server_first` enabled). Not mounted on Dense Direct-JNI (`store=none`, `propagated=0`).
   - Designed to accelerate **long prompts (`>= 4096` tokens)** across conversation switches, reopened chats (`cache_prompt=false`), or app restarts.
   - Prompts shorter than `4096` tokens rely purely on live slot RAM (`prefix_src=ram_slot`) and will not create or load disk snapshots.
3. **System-Prompt `.kvsnap` Store (`mobiinfer::KvSnapStore`, `store=sysprompt_kvsnap`)** — `<appCacheDir>/kvsnap/` (or `LLAMA_KVSNAP_DIR` / `debug.mobiinfer.kvsnap*`), default `256 MiB`, `max_entries=3`.
   - Active **only** on the Legacy MoE JNI path (`MoeRuntime::setSystemPrompt()` / `submit()`), not on Server-First HTTP requests (`sysprompt` omitted when `not_applicable`).

---

## 5. Snapshot Skip, Failure, Invalidation & Reset Conditions

### `kv_snapshot.restore_status` (`restore=` in `[kv-snapshot]`)

| Value | Meaning |
| --- | --- |
| `hit` | Disk snapshot matched and restored into slot 0 (`restored_tokens > 0`, `restore_ms` recorded). |
| `miss` | Store had eligible entries, but no entry's token-prefix key matched this prompt. |
| `not_attempted` | Request did not reach disk snapshot lookup (e.g. Dense Direct-JNI or early error). |
| `skip_disabled` | Disk KV snapshots are disabled in settings (`enabled=0`). |
| `skip_unattached` | No open `llama_kv_snapshot_store` is attached to the active `server_context`. |
| `skip_non_completion` | Non-completion server task (e.g. embeddings/rerank). |
| `skip_media` | Prompt contains image/audio media tokens (`has_media=true`). Note: pure-text turns on a VLM still save and hit normally. |
| `skip_swa` | Model uses Sliding-Window Attention (`n_swa > 0`); disk KV snapshots are currently disabled for SWA models. |
| `skip_below_min_tokens` | Prompt has fewer than `min_tokens` (`4096`) tokens. |
| `skip_ram_covered` | Live RAM slot already covers the prompt (or at least as much as every eligible disk snapshot), avoiding redundant disk reads. |
| `skip_no_entries` | Snapshot store is open and attached, but currently contains `0` entries. |
| `skip_spec_mismatch` | Stored snapshots were created for a different model, `n_ctx`, KV quantization (`type_k`/`type_v`), or context spec hash. |
| `skip_strict_prefix` | On hybrid/recurrent models without partial-tail `seq_rm`, a snapshot of length `N` can only restore prompts of length `> N` (at least 1 suffix token must remain to evaluate logits). |
| `skip_draft_mismatch` | Active feature-conditioned speculative draft (`DFlash`/`DSpark`/`Eagle3`/`MTP`) requires a matching `.dft.bin` sidecar; stored entry lacks one or was built with a different draft model/spec. |
| `failed_evicted` | KV cache was evicted under memory pressure and could not be made resident for restore. |
| `failed_invalidated` | Snapshot file failed validation/load (corrupt/truncated/incompatible); entry was deleted and slot cleared for clean cold prefill. |

### `kv_snapshot.save_status` (`save=` in `[kv-snapshot]`)

| Value | Meaning |
| --- | --- |
| `saved` | Prompt KV state saved to disk after prefill (`saved_tokens`, `save_ms` recorded). |
| `saved_prefix` | Long pre-user prefix checkpoint saved mid-prefill (`n_before_user >= min_tokens`). |
| `already_present` | Identical prefix key (and required draft sidecar) already exists in the store. |
| `skip_resave_delta` | Slot already saved a snapshot in this conversation and grew by fewer than `2048` tokens since last save. |
| `skip_below_min_tokens` | Prompt length is below `min_tokens` (`4096`). |
| `skip_disabled` / `skip_unattached` / `skip_media` / `skip_swa` | Same gate conditions as restore above. |
| `skip_draft_not_ready` | Feature-conditioned draft context did not finish building valid state to pair with target KV. |
| `failed` | Disk write failed (e.g. I/O error or entry larger than `max_bytes`). |

### `kv_snapshot.invalidation` (`invalidation=` in `[kv-snapshot]`)

| Value | Meaning |
| --- | --- |
| `none` | No invalidation occurred during this request. |
| `restore_corrupt_cleared` | Corrupt or unreadable snapshot file was detected during load and purged (`store_corrupt` incremented). |
| `restore_failed_cleared` | Restore failed validation/state load and slot KV was reset cleanly. |

### `sysprompt_kvsnap.status` (`sysprompt=` in `[kv-snapshot]`, Legacy MoE JNI only)

Emitted only when `sysprompt` is not `not_applicable` (Legacy MoE JNI fresh conversations using `mobiinfer::KvSnapStore`):

| Value | Meaning |
| --- | --- |
| `hit_preloaded` | System-prompt `.kvsnap` was already preloaded in `setSystemPrompt()` and reused directly on `submit()`. |
| `hit_on_submit` | System-prompt `.kvsnap` matched on disk and restored synchronously inside `submit()` (`(<tokens>tok/<load_ms>ms)` appended). |
| `saved` | Cold system prompt was prefilled and saved as a new `.kvsnap` entry before continuing the turn. |
| `miss` | Eligible fresh system-prompt conversation had no matching `.kvsnap` and did not save one. |
| `failed_invalidated` | On-disk `.kvsnap` restore failed; corrupt entry was invalidated and turn fell back to cold prefill. |
| `skip_prefix_mismatch` | Chat template dynamically rewrote the system prefix so preloaded slot state could not be reused. |
| `skip_ineligible` | Conversation was ineligible for system-prompt `.kvsnap` (e.g. vision loaded, media attached, or non-fresh turn); preloaded state discarded. |
| `not_applicable` | Server-First HTTP, Dense Direct-JNI, or follow-up turn (`sysprompt=` field omitted from `[kv-snapshot]` line). |

### Inter-request Lifecycle & Slot Reset Signals (`[request]`)

| Field | Meaning |
| --- | --- |
| `model_reloaded=1` | Model was reloaded or switched between the previous request and this request (`lifecycle_reason=load_model` / `unload_model`). |
| `ctx_reset=1` | Conversation KV context was explicitly cleared (`lifecycle_reason=clear_context`, `reset_with_system_prompt`, or `reset_and_restore`). |
| `session_recreated=1` | Chat session/server bridge was recreated (`lifecycle_reason=restore_conversation` or `vision_reload`). |
| `pressure_evicted=1` | Android memory-pressure step actually evicted KV into `LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT` with newly offloaded bytes `> 0` since the previous request (`lifecycle_reason=pressure_kv_evict`). Lossless `STREAMING` KV offload and MoE-only expert-pool resizing do **not** set `pressure_evicted=1`. |
| `slot_reset=1(<reason>)` | The server cleared the slot before prefill. Reasons include `cache_prompt_false`, `kv_evicted_no_snapshot`, `restore_failed` (disk snapshot), `ram_ckpt_failed` (an in-memory checkpoint failed to load and the server replayed the full prompt), and `no_usable_checkpoint`. |
| `slot_reset=0(<reason>)` | No forced slot reset: `none` (normal prefix hit or empty slot) or `prefix_mismatch` (normal prompt divergence on a previously non-empty slot). |
| `kv_overflow=<state>` | `none`, `context_shifted` (rolling context shift), `context_limit_truncated` (hit `n_ctx` during generation), or `exceed_context_error` (prompt exceeded `n_ctx`). |

---

## 6. Field Reference (`[request]` & `[kv-snapshot]`)

Example log lines for a 100% repeated prompt hitting live RAM slot KV:

```text
[request] seq=2 path=server_first outcome=ok model=minicpm5-15b-a2.5b-q3k-compact backend=hexagon_npu_v73 prompt_tokens=2048 cached_tokens=2047 eval_tokens=1 prefill_ms=225.0 eval_ms=225.0 restore_ms=0.0 ttft_ms=228.4 prefill_tps=4.4 gen_tokens=128 decode_ms=28444.4 decode_tps=4.5 total_ms=28672.8 kv_used=2176 kv_cap=16384 kv_overflow=none kv_mode=resident prefix_src=ram_slot cache_prompt=1 model_reloaded=0 ctx_reset=0 session_recreated=0 pressure_evicted=0 slot_reset=0(none)
[kv-snapshot] seq=2 enabled=1 propagated=1 store=session_disk min_tokens=4096 restore=skip_below_min_tokens restored_tokens=0 restore_ms=0.0 save=skip_below_min_tokens saved_tokens=0 save_ms=0.0 invalidation=none stats=h0/m0/s0/e0/c0
```

- `path`: `server_first` (loopback HTTP `/v1/chat/completions`), `legacy_moe_jni` (`MoeRuntime::submit`), or `dense_jni` (`llama_jni.cpp` direct context).
- `outcome`: `ok`, `cancelled`, `context_overflow`, `error`.
- `prefix_src`: `ram_slot`, `ram_prompt_cache`, `disk_snapshot`, `none`.
- `kv_mode`: `resident` (in-RAM / paged KV resident), `streaming` (long-context streaming KV offload), `idle_evict` (KV evicted while idle).
- `stats=h/m/s/e/c`: cumulative `llama_kv_snapshot_store` counters — **h**its / **m**isses / **s**aves / **e**victions / **c**orrupt removed.
