#ifndef __SD_CORE_PAGE_CACHE_RECLAIM_H__
#define __SD_CORE_PAGE_CACHE_RECLAIM_H__

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/util.h"

namespace sd {
    // A page-aligned file range to evict from the kernel page cache after the
    // component that read it has been staged to its compute backend and
    // unregistered. mapping keeps the read-only mmap alive while a background
    // worker may still call madvise(MADV_DONTNEED) on it.
    struct PageCacheReclaimRange {
        std::string path;
        uint64_t offset                 = 0;
        uint64_t length                 = 0;
        const uint8_t* mapping_base     = nullptr;
        size_t mapping_size             = 0;
        bool mapping_writable           = false;
        std::shared_ptr<MmapWrapper> mapping;
    };

    struct PageCacheReclaimStats {
        uint64_t bytes         = 0;
        uint64_t madvise_bytes = 0;
        uint64_t fadvise_bytes = 0;
        uint64_t madvise_ns    = 0;
        uint64_t fadvise_ns    = 0;
        size_t chunks          = 0;
        size_t ranges          = 0;
    };

    struct FileByteRange {
        std::string path;
        uint64_t offset = 0;
        uint64_t length = 0;
    };

    // Environment:
    //   SD_DROP_RELEASED_PAGE_CACHE=0        disable reclamation (default on)
    //   SD_PAGE_CACHE_RECLAIM_ASYNC=0        run synchronously on the caller
    //                                        thread (default: async worker)
    //   SD_PAGE_CACHE_RECLAIM_CHUNK_KB=<K>   syscall chunk size (default 16384)
    //   SD_PAGE_CACHE_RECLAIM_MAX_MB=<M>     byte cap (default 0 = all)
    //   SD_PAGE_CACHE_RECLAIM_MADVISE=0      skip madvise (unmap) pass
    //   SD_PAGE_CACHE_RECLAIM_FADVISE=0      skip posix_fadvise pass
    //   SD_PAGE_CACHE_RECLAIM_SLEEP_EVERY=<N> yield/sleep cadence (default 16)
    bool page_cache_reclaim_enabled();
    bool page_cache_reclaim_async();

    // Normalizes/merges the ranges and either schedules a chunked background
    // reclaim or performs it synchronously. Only kernel cache hints are issued:
    // mappings stay valid and later touches re-fault from storage.
    PageCacheReclaimStats drop_page_cache_ranges(std::vector<PageCacheReclaimRange> ranges);

    // Signals an in-flight reclaim to stop at the next chunk boundary and joins
    // it. Must run before a released component is recovered and before the
    // owning model mappings/loader are torn down.
    void stop_page_cache_reclaim();

    // Estimates how much of the supplied file ranges is already in the page
    // cache. Uses a temporary PROT_READ mapping plus mincore() so the check is
    // cheap and never faults the ranges into the process. Returns false when
    // no sample could be taken (callers should treat residency as unknown).
    bool sample_file_ranges_residency(const std::vector<FileByteRange>& ranges,
                                      uint64_t max_probes,
                                      double& resident_fraction);
}  // namespace sd

#endif  // __SD_CORE_PAGE_CACHE_RECLAIM_H__
