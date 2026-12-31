#ifndef __SD_CORE_TE_WEIGHT_PREFETCH_H__
#define __SD_CORE_TE_WEIGHT_PREFETCH_H__

class ModelLoader;

namespace sd {
    // Best-effort page-cache warm-up for text-encoder weights during model
    // initialization.
    //
    // The text encoder loads its weights lazily on the first conditioning pass
    // while model initialization still has an idle storage window. This helper
    // starts one background thread as soon as the model headers are catalogued
    // and issues posix_fadvise(POSIX_FADV_WILLNEED) hints over the text-encoder
    // tensor byte ranges in file-offset order. Only kernel page-cache hints are
    // issued: mapped bytes, tensor layouts, arithmetic and precision are
    // unchanged.
    //
    // WILLNEED prefetches at most the backing device's read-ahead window per
    // call, so ranges are issued in small chunks sized from read_ahead_kb (with
    // a 128 KiB fallback). Output-projection / vision / tokenizer payloads that
    // conditioning does not consume are skipped so the budget covers tensors
    // that will be loaded.
    //
    // The text-encoder and diffusion prefetches share one session-wide byte
    // cap (SD_PREFETCH_TOTAL_MB, default 0 = per-prefetch budgets only) and one
    // issue-rate window (SD_PREFETCH_SHARED_RATE_MBPS, default 800 MiB/s) when
    // both are active. The diffusion prefetch waits for this worker to finish
    // issuing by default (SD_PREFETCH_DIT_AFTER_TE), so it does not compete
    // with the encoder's own demand reads or pace this worker.
    //
    // Environment controls:
    //   SD_MMAP_TE_PREFETCH=0            disable (default enabled)
    //   SD_TE_PREFETCH_MB=<MiB>          byte budget (default 2048, 0 = off)
    //   SD_TE_PREFETCH_RATE_MBPS=<MiB/s> pacing limit (default 0 = unlimited)
    //   SD_TE_PREFETCH_CHUNK_KB=<KiB>    override WILLNEED chunk size (0 = auto)
    //   SD_TE_PREFETCH_IDLE_IOPRIO=0     keep default I/O priority (default idle)
    //   SD_PREFETCH_MEM_RESERVE_MB=<M>   MemAvailable reserve (default 1024)
    //   SD_PREFETCH_RESIDENCY_GATE=0     disable cached-range skip (default on)
    //   SD_PREFETCH_SKIP_RESIDENT_PCT=<P> skip above cached fraction (default 50)
    void start_te_weight_prefetch(const ModelLoader& loader);

    // Signals any in-flight background prefetch to stop and joins the worker.
    // Must run before the encoder's page-cache pages are released.
    void stop_te_weight_prefetch();
}  // namespace sd

#endif  // __SD_CORE_TE_WEIGHT_PREFETCH_H__
