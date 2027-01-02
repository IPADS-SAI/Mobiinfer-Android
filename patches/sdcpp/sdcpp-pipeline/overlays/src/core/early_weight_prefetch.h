#ifndef __SD_CORE_EARLY_WEIGHT_PREFETCH_H__
#define __SD_CORE_EARLY_WEIGHT_PREFETCH_H__

#include <functional>
#include <string>

class ModelLoader;

namespace sd {
    // Best-effort, throttled page-cache read-ahead of mapped model weights.
    //
    // Intended for phases where a heavy component (the text encoder) is busy
    // and the next component's (the diffusion model's) file-backed weights are
    // still cold. The caller passes a tensor-name filter; model-level tensors
    // (embeddings, modulation/head, text branch) come first, then the repeated
    // numbered blocks in natural name order, up to a byte budget. Their mapped
    // file ranges are read ahead on a helper thread in file-offset order and
    // paced below the requested bandwidth. WILLNEED only pulls one device
    // read-ahead window per call, so merged ranges are split into sequential
    // chunks sized from read_ahead_kb (128 KiB fallback, 4 KiB..4 MiB).
    // The caller's stop signal bounds the issue window to the encoding phase.
    // Only kernel page-cache hints are issued: loaded bytes, arithmetic and
    // precision are unchanged.
    //
    // With SD_PREFETCH_DIT_AFTER_TE enabled (default), the worker waits for the
    // text-encoder prefetch to finish issuing before requesting any pages, so
    // the two do not compete during the encoder's demand reads; if that worker
    // finishes early, hints still run at the configured rate while the encoder
    // is loading, hence the conservative default budget/rate and idle I/O
    // priority. The text-encoder and
    // diffusion prefetches share one session byte cap (SD_PREFETCH_TOTAL_MB,
    // default 0 = per-prefetch budgets only) and one issue-rate window
    // (SD_PREFETCH_SHARED_RATE_MBPS, default 800 MiB/s) when both are active.
    //
    // Environment controls:
    //   SD_MMAP_DIT_PREFETCH=0                 disable (default enabled)
    //   SD_MMAP_DIT_PREFETCH_MB=<MiB>          byte budget (default 512, 0 = off)
    //   SD_MMAP_DIT_PREFETCH_RATE_MBPS=<MiB/s> pacing limit (default 800,
    //                                          0 = unlimited)
    //   SD_MMAP_DIT_PREFETCH_CHUNK_KB=<KiB>    override WILLNEED chunk size
    //   SD_DIT_PREFETCH_IDLE_IOPRIO=0          keep default I/O priority (default idle)
    //   SD_PREFETCH_MEM_RESERVE_MB=<M>         MemAvailable reserve (default 1024)
    //   SD_PREFETCH_RESIDENCY_GATE=0           disable cached-range skip (default on)
    //   SD_PREFETCH_SKIP_RESIDENT_PCT=<P>      skip above cached fraction (default 50)
    //                                          (0 = auto from read_ahead_kb)
    //   SD_PREFETCH_DIT_AFTER_TE=0             issue concurrently with TE instead
    //   SD_PREFETCH_DIT_AFTER_DROP=1           start only after conditioning /
    //                                          encoder release (default 0: start
    //                                          while conditioning runs)
    bool early_weight_prefetch_enabled();

    // True when the diffusion prefetch should be launched after conditioning
    // and encoder release instead of before the encoder runs.
    bool early_weight_prefetch_after_drop();

    // Starts (or replaces) the background prefetch; returns immediately.
    void start_early_weight_prefetch(const ModelLoader& loader,
                                     const std::function<bool(const std::string&)>& tensor_filter);

    // Signals any in-flight background prefetch to stop after the current
    // small chunk. Does not block the caller.
    void stop_early_weight_prefetch();
}  // namespace sd

#endif  // __SD_CORE_EARLY_WEIGHT_PREFETCH_H__
