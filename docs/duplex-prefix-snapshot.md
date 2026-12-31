# Persistent duplex text prefixes

Set `OMNI_PREFIX_SNAPSHOT_DIR` to an app-private writable directory before
starting the engine to reuse the MiniCPM-o 5.5 duplex text system prefix across
process restarts. The default (unset or empty) leaves persistence disabled.

On Android, run `adb shell setprop debug.mobiinfer.omni_prefix_snapshot 1`
before initializing the engine. If `OMNI_PREFIX_SNAPSHOT_DIR` is not already
set, this selects `<cache_dir>/omni-prefix-snapshot` (falling back to the
engine's model base directory when `cache_dir` is empty). The override is
restored on engine teardown; cached files survive process restarts. An explicit
environment value, including an empty value, takes precedence. The property
must be exactly `1`; unset or other values leave this override disabled.
Use `adb shell setprop debug.mobiinfer.omni_prefix_snapshot 0` before the next
engine initialization to disable the property override. If no base directory
is available or the environment override fails, normal prefill remains active.

The cache uses `omni-prefix-v1` beneath that directory. A successful first
prefill captures attention and recurrent state, plus the synchronized draft
state when present. An asynchronous writer saves immutable captures through
the atomic KV snapshot store; it never accesses live inference contexts.
Captures larger than 128 MiB are not queued. The store retains at most four
entries within a 256 MiB budget. Engine destruction waits for its writer.

A matching entry restores both contexts before user input. Missing,
incompatible, truncated or unreadable entries fall back to normal prefill.
A required draft sidecar that cannot be restored also triggers full prefill.
The normal begin path still initializes workers and sliding-window bookkeeping.
Look for `omni: prefix snapshot hit ... restore_ms=...`, `miss`, and
`save=ok` / `save=failed` in native logs.

Keys include rendered token IDs and their prefill boundary, target/draft model
identities, expert-bundle identities, runtime build and state-format versions,
and context/KV configuration. File identities use canonical paths, sizes and
modification timestamps. Replace model files normally; preserving both size
and timestamp while changing weights is not supported. Model files must remain
unchanged while their engine is loaded. Delete the cache when making such
changes. A runtime build-identity change also invalidates old entries.

Only text-only, position-zero, single-sequence duplex slot prefixes below the
prefill rollover threshold are eligible.
Reference-audio prefixes, split GGUFs, LoRA/control-vector/residual-projection
configurations, or unavailable model identities retain normal prefill. POSIX
advisory locking permits one engine to own the directory at a time; another
owner falls back to prefill. Windows currently retains normal prefill.
This feature does not persist Token2Wav's separate prompt cache or sampling
logits; duplex user-input prefill produces fresh logits before sampling.

Set `OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE=1` before begin to additionally reuse
validated disk payloads as the in-memory rollover/reconnect captures. This
option defaults off and requires persistence to be enabled. On a hit it
restores target and draft from the retained bytes, avoiding state serialization
on the begin path. Logs report `reuse_capture=1` when used. Failure retries the
ordinary disk restore/capture path, then normal prefill if needed. Other values
leave the ordinary path active. This option currently requires a process
environment variable; the Android persistence property alone does not enable it.
