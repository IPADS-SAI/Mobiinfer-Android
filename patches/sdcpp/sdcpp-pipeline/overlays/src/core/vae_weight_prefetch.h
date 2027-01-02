#ifndef __SD_CORE_VAE_WEIGHT_PREFETCH_H__
#define __SD_CORE_VAE_WEIGHT_PREFETCH_H__

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/weight_prefetch_common.h"

class ModelLoader;
struct ggml_tensor;

namespace sd {
    // Best-effort page-cache warm-up of the VAE decoder weights that the first
    // decode loads lazily from the mapped model file.
    //
    // The caller resolves the decode parameter tensor names (the same subset
    // get_decode_param_tensors() reports) and arms this object before
    // denoising. At the tail of the final denoising step the diffusion
    // runner's segment hook calls start() at the penultimate segment, which
    // issues chunked posix_fadvise(WILLNEED) hints on a helper thread while
    // the penultimate and final segments compute. The hints are stopped and
    // the worker joined before the step returns, so the decode that follows
    // hits page cache instead of storage. Only kernel page-cache hints are
    // issued: loaded bytes, arithmetic and precision are unchanged.
    //
    // The runner's segment hook starts this at the beginning of the
    // penultimate segment's compute. The preceding heavy next-segment weight
    // preload (the last layer segment) has already been joined by the runner
    // before that segment starts; only the final tiny output segment is queued
    // next, so the hints use otherwise idle storage bandwidth without
    // competing with the diffusion weight stream. If the shared
    // encoder/diffusion start-up prefetchers are still issuing, the worker
    // waits for them to go idle first.
    //
    // The MemAvailable and page-cache residency gates are evaluated in the
    // worker when issue begins (the final-step tail), not at arm() time: the
    // eight denoising steps stream several GiB of diffusion weights and can
    // evict decoder pages that were still resident when this object was armed.
    // A stale arm-time skip would miss the eviction; an arm-time pass would
    // issue redundant hints for pages that stayed cached.
    //
    // Environment controls:
    //   SD_VAE_PREFETCH=0                     disable (default enabled)
    //   SD_VAE_PREFETCH_MB=<MiB>              byte budget (default 256, 0 = off)
    //   SD_VAE_PREFETCH_RATE_MBPS=<MiB/s>     pacing limit (default 0 =
    //                                         unlimited; the penultimate
    //                                         segment compute window is only
    //                                         ~50-65 ms at the smallest size,
    //                                         close to the ~35 ms cold read, so
    //                                         pacing the ~95 MiB warm-up would
    //                                         leave hints unissued before decode)
    //   SD_VAE_PREFETCH_CHUNK_KB=<KiB>        WILLNEED chunk override (default
    //                                         0 = read_ahead_kb, 128 KiB fallback)
    //   SD_VAE_PREFETCH_IDLE_IOPRIO=0         keep default I/O priority
    //                                         (default idle)
    //   SD_PREFETCH_MEM_RESERVE_MB=<M>        MemAvailable reserve (default 1024)
    //   SD_PREFETCH_RESIDENCY_GATE=0          disable cached-range skip (default on)
    //   SD_PREFETCH_SKIP_RESIDENT_PCT=<P>     skip above cached fraction (default 50)
    //                                         evaluated when hints start issuing
    class VaeDecodePrefetch {
    public:
        VaeDecodePrefetch() = default;
        ~VaeDecodePrefetch();

        VaeDecodePrefetch(const VaeDecodePrefetch&)            = delete;
        VaeDecodePrefetch& operator=(const VaeDecodePrefetch&) = delete;

        // True when the warm-up is enabled and its byte budget is non-zero.
        static bool configured();

        // Resolves the file ranges backing the named decode tensors, applies
        // the configured byte budget, and stores the plan. The MemAvailable
        // and residency gates are checked by the worker when it begins
        // issuing, so they observe the page cache after denoising.
        // Returns true when the plan is non-empty and start() may be called.
        bool arm(const ModelLoader& loader, const std::map<std::string, ggml_tensor*>& decode_tensors);

        bool armed() const { return armed_; }
        bool started() const { return started_; }

        // Starts the hint worker. Only the first call has an effect; returns
        // immediately without blocking.
        void start();

        // Signals the worker to stop after the current small chunk and joins
        // it. Idempotent; never waits for the kernel read-ahead to finish.
        void stop_and_join();

    private:
        bool arm_ranges(std::vector<prefetch::PendingRange>& ranges,
                        const ModelLoader& loader,
                        const std::map<std::string, ggml_tensor*>& decode_tensors);

        std::vector<prefetch::PendingRange> ranges_;
        uint64_t rate_bytes_per_sec_ = 0;
        prefetch::WorkerState worker_;
        bool armed_   = false;
        bool started_ = false;
    };
}  // namespace sd

#endif  // __SD_CORE_VAE_WEIGHT_PREFETCH_H__
