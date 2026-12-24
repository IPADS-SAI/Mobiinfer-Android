#pragma once
// Diagnostic timing, zero-copy direct-to-target O_DIRECT, pipelined Linux AIO
// (SYS_io_setup/io_submit/io_getevents), LPT run scheduling, and heterogeneous
// non-prime performance-core classification for the MoE I/O engine.
//
// Invariants:
//   * pread_bytes == copy_bytes == span bytes for a scratch-bounced direct read;
//   * pread_bytes == span bytes and copy_bytes == 0 for a zero-copy direct read;
//   * pread_calls counts every pread()/preadv()/AIO completion, EINTR included;
//   * direct_ok is incremented once per completed direct span;
//   * Once any AIO iocb is submitted to the kernel, ALL submitted iocbs are
//     reaped before returning or throwing (never leaves DMA pointing at scratch).

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#endif
#endif

struct llama_moe_io_span_timing {
    int64_t  pread_ns       = 0;  // wall time of the pread / AIO wait segment
    int64_t  copy_ns        = 0;  // wall time of the scratch -> iov memcpy loop
    int64_t  upload_ns      = 0;  // wall time of an optional backend upload loop
    int64_t  unit_total_ns  = 0;  // wall time of the whole read unit (set by caller)
    uint64_t pread_calls    = 0;  // number of pread()/preadv()/AIO completions, EINTR included
    uint64_t pread_bytes    = 0;  // bytes actually read from fd
    uint64_t copy_bytes     = 0;  // bytes copied from scratch to iov (0 when zero-copy)
    uint64_t upload_bytes   = 0;  // bytes passed to the upload loop
    uint64_t direct_ok      = 0;  // completed direct (O_DIRECT aligned) spans
    uint64_t direct_fallback = 0; // spans routed to the buffered fallback
    uint64_t buffered_ok    = 0;  // spans read through the buffered primary path

    void add(const llama_moe_io_span_timing & o) {
        pread_ns        += o.pread_ns;
        copy_ns         += o.copy_ns;
        upload_ns       += o.upload_ns;
        unit_total_ns   += o.unit_total_ns;
        pread_calls     += o.pread_calls;
        pread_bytes     += o.pread_bytes;
        copy_bytes      += o.copy_bytes;
        upload_bytes    += o.upload_bytes;
        direct_ok       += o.direct_ok;
        direct_fallback += o.direct_fallback;
        buffered_ok     += o.buffered_ok;
    }
};

inline int64_t llama_moe_io_now_ns() {
#ifdef _WIN32
    return (int64_t) std::clock() * 1000000000LL / CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}

// ── Pure helpers (host-testable without hardware dependencies) ───────────────

// Returns true iff every iovec base and length is non-zero and aligned to `align` (power of 2).
inline bool llama_moe_iov_direct_aligned(const struct iovec * iov, int niov, size_t align = 4096) {
    if (!iov || niov <= 0 || align == 0 || (align & (align - 1)) != 0) {
        return false;
    }
    const size_t mask = align - 1;
    for (int i = 0; i < niov; ++i) {
        if (!iov[i].iov_base || iov[i].iov_len == 0) {
            return false;
        }
        if (((uintptr_t) iov[i].iov_base & mask) != 0 || (iov[i].iov_len & mask) != 0) {
            return false;
        }
    }
    return true;
}

// Scatters `range_len` bytes from `src_slice[0..range_len)` into the destination
// interval `[range_off, range_off + range_len)` across `iov[0..niov-1]`.
inline size_t llama_moe_scatter_slice(const struct iovec * iov, int niov,
                                      size_t range_off,
                                      const uint8_t * src_slice, size_t range_len) {
    if (!iov || niov <= 0 || !src_slice || range_len == 0) {
        return 0;
    }
    const size_t range_end = range_off + range_len;
    size_t iov_pos = 0;
    size_t copied = 0;
    for (int i = 0; i < niov && iov_pos < range_end; ++i) {
        const size_t seg_len = iov[i].iov_len;
        const size_t seg_end = iov_pos + seg_len;
        if (seg_end > range_off) {
            const size_t lo = iov_pos > range_off ? iov_pos : range_off;
            const size_t hi = seg_end < range_end ? seg_end : range_end;
            const size_t n  = hi - lo;
            if (n > 0) {
                std::memcpy((uint8_t *) iov[i].iov_base + (lo - iov_pos),
                            src_slice + (lo - range_off), n);
                copied += n;
            }
        }
        iov_pos = seg_end;
    }
    return copied;
}

// Scatters byte slice [range_off, range_off + range_len) from `src_base + range_off`
// into the corresponding destination interval(s) of `iov[0..niov-1]`.
inline size_t llama_moe_scatter_range(const struct iovec * iov, int niov,
                                      const uint8_t * src_base,
                                      size_t range_off, size_t range_len) {
    if (!src_base) {
        return 0;
    }
    return llama_moe_scatter_slice(iov, niov, range_off, src_base + range_off, range_len);
}

// Cross-vendor safe multi-thread sub-expert split count for 1-unit demand waves
// using already-idle `moe_io_pool` threads (parallel `pread` + parallel `memcpy`).
// Calibrated on SM8750 & SM8850 UFS 4.0:
//   - 1 MiB (s=3): -3.2% on SM8750, -23.5% on SM8850
//   - 1.88 MiB (s=4): -8.0% on SM8750, -17.5% on SM8850
// Avoids single-thread libaio serialization collapse seen at QD>=4 on SM8850.
inline int llama_moe_compute_mt_splits(int n_threads, size_t span_bytes) {
    constexpr size_t kMinSplitTotal = 768u * 1024u;
    constexpr size_t kMinChunkBytes = 256u * 1024u;
    if (n_threads < 2 || span_bytes < kMinSplitTotal || (span_bytes & 4095u) != 0) {
        return 1;
    }
    const int max_by_size = (int) std::min<size_t>(4u, span_bytes / kMinChunkBytes);
    if (max_by_size < 2) {
        return 1;
    }
    const int want = (span_bytes >= 1536u * 1024u) ? 4 : 3;
    return std::max(1, std::min(want, std::min(n_threads, max_by_size)));
}

// Partitions a 4 KiB-aligned byte span into `n_splits` (1..8) contiguous, disjoint
// 4 KiB-aligned ranges covering `[0, total)`.
inline int llama_moe_partition_4k_slices(size_t total, int n_splits,
                                         size_t * out_off, size_t * out_len) {
    const int splits = std::max(1, std::min(n_splits, 8));
    if (total == 0 || (total & 4095u) != 0) {
        if (out_off) out_off[0] = 0;
        if (out_len) out_len[0] = total;
        return 1;
    }
    const size_t total_pages = total / 4096u;
    const int eff = (int) std::min<size_t>((size_t) splits, total_pages);
    size_t cur_page = 0;
    for (int s = 0; s < eff; ++s) {
        const size_t pages = (total_pages - cur_page) / (size_t) (eff - s);
        out_off[s] = cur_page * 4096u;
        out_len[s] = pages * 4096u;
        cur_page += pages;
    }
    return eff;
}

// Decides how many 4 KiB-aligned async AIO sub-reads (1..8) to submit for a single
// O_DIRECT span when opt-in LLAMA_MOE_IO_AIO is enabled.
inline int llama_moe_compute_aio_splits(int aio_mode, int n_units, int n_threads, size_t span_bytes) {
    (void) n_threads;
    constexpr size_t kMinSplitTotal = 512u * 1024u;
    constexpr size_t kMinChunkBytes = 256u * 1024u;
    if (aio_mode <= 0 || span_bytes < kMinSplitTotal) {
        return 1;
    }
    const int max_by_size = (int) std::min<size_t>(8u, span_bytes / kMinChunkBytes);
    if (max_by_size < 2) {
        return 1;
    }
    int want = 1;
    if (aio_mode >= 2) {
        want = aio_mode;
    } else {
        // aio_mode == 1 (auto): target total UFS QD <= 4
        if (n_units <= 1) {
            want = (span_bytes >= 3u * 1024u * 1024u) ? 4
                 : (span_bytes >= 1536u * 1024u) ? 3 : 2;
        } else if (n_units == 2) {
            want = 2;
        } else {
            want = 1;
        }
    }
    return std::max(1, std::min(want, max_by_size));
}

// Cap merged run size relative to wave size & thread count so small decode waves
// never pack all experts into one straggler run while sibling moe-io threads idle.
inline int llama_moe_effective_merge_cap(int merge_max, int n_experts, int io_threads) {
    const int base = std::max(1, merge_max);
    if (base <= 1 || n_experts <= 1 || io_threads <= 1) {
        return base;
    }
    const int per_thread = (n_experts + io_threads - 1) / io_threads;
    return std::min(base, std::max(2, per_thread));
}

// LPT (Longest-Processing-Time-First) dispatch order for variable-size merged runs:
// largest runs first, tie-broken by original ascending file-position index.
inline void llama_moe_lpt_order(const int * unit_counts, size_t n_units, std::vector<size_t> & out_order) {
    out_order.resize(n_units);
    std::iota(out_order.begin(), out_order.end(), (size_t) 0);
    if (!unit_counts || n_units <= 1) {
        return;
    }
    std::stable_sort(out_order.begin(), out_order.end(), [&](size_t a, size_t b) {
        if (unit_counts[a] != unit_counts[b]) {
            return unit_counts[a] > unit_counts[b];
        }
        return a < b;
    });
}

// Pure 3-tier SoC classifier for urgent demand I/O threads: identifies non-prime
// Performance cores (`min_freq < freqs[c] < max_freq`), excluding BOTH Prime cores
// and Little cores so no demand thread gets stuck as a Little-core straggler.
// Returns the count of middle-tier Performance cores (0 on homogeneous or 2-tier
// SoCs such as 2+6 SM8750, where caller keeps the standard non-prime mask).
inline int llama_classify_non_prime_perf_freqs(const long * freqs, int n_cpus, bool * out_perf) {
    if (!freqs || !out_perf || n_cpus < 6) {
        return 0;
    }
    long max_freq = 0;
    long min_freq = 0;
    for (int c = 0; c < n_cpus; ++c) {
        out_perf[c] = false;
        if (freqs[c] <= 0) {
            return 0;
        }
        if (c == 0 || freqs[c] > max_freq) max_freq = freqs[c];
        if (c == 0 || freqs[c] < min_freq) min_freq = freqs[c];
    }
    if (max_freq <= min_freq) {
        return 0;
    }
    int count = 0;
    for (int c = 0; c < n_cpus; ++c) {
        if (freqs[c] < max_freq && freqs[c] > min_freq) {
            out_perf[c] = true;
            ++count;
        }
    }
    return count;
}

// ── Synchronous scratch-bounced O_DIRECT read + copy ─────────────────────────

// Reads `total` bytes starting at `offset` into the aligned `scratch`, then
// scatters them into `iov`.  `on_error(offset_done, result, err)` must throw;
// it is called only for the same conditions the original loop treated as fatal
// (result <= 0 after an EINTR retry).  `on_pread_done()` runs after pread_ns is
// final and before the copy starts, so callers can close their trace span with
// the original pread-only scope.
template <typename ErrorFn, typename MidFn>
inline void llama_moe_pread_copy_timed(int fd, size_t offset,
                                       struct iovec * iov, int niov,
                                       uint8_t * scratch,
                                       llama_moe_io_span_timing & io,
                                       ErrorFn on_error, MidFn on_pread_done) {
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }

    const int64_t t0 = llama_moe_io_now_ns();
    size_t done = 0;
    while (done < total) {
        const ssize_t result = pread(fd, scratch + done, total - done,
                                     (off_t) (offset + done));
        ++io.pread_calls;
        if (result < 0 && errno == EINTR) {
            continue;
        }
        if (result <= 0) {
            on_error(offset + done, result, errno);
        }
        io.pread_bytes += (uint64_t) result;
        done += (size_t) result;
    }
    const int64_t t1 = llama_moe_io_now_ns();
    io.pread_ns += t1 - t0;
    on_pread_done();

    size_t at = 0;
    for (int i = 0; i < niov; ++i) {
        std::memcpy(iov[i].iov_base, scratch + at, iov[i].iov_len);
        at += iov[i].iov_len;
    }
    const int64_t t2 = llama_moe_io_now_ns();
    io.copy_ns += t2 - t1;
    io.copy_bytes += total;
    ++io.direct_ok;
}

// ── Zero-Copy Direct-to-Target O_DIRECT (no bounce buffer / no memcpy) ───────

// Attempts O_DIRECT pread/preadv directly into `iov[0..niov-1]`.
// Caller must ensure `offset` and every iovec base/len are 4096-byte aligned.
// Returns false (with `fallback_errno` set to EFAULT or EINVAL) if the kernel
// rejects the first direct DMA to this VMA (e.g., Android GKI dma-heap VM_PFNMAP),
// allowing the caller to fall back cleanly to the scratch path without throwing.
template <typename ErrorFn, typename MidFn>
inline bool llama_moe_preadv_direct_zerocopy(int fd, size_t offset,
                                             struct iovec * iov, int niov,
                                             llama_moe_io_span_timing & io,
                                             ErrorFn on_error, MidFn on_pread_done,
                                             int & fallback_errno) {
    fallback_errno = 0;
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }
    if (total == 0) {
        on_pread_done();
        return true;
    }

    const int64_t t0 = llama_moe_io_now_ns();
    size_t done = 0;
#ifdef _WIN32
    (void) fd; (void) offset; (void) on_error;
    fallback_errno = ENOSYS;
    return false;
#else
    if (niov == 1) {
        uint8_t * dst = (uint8_t *) iov[0].iov_base;
        while (done < total) {
            const ssize_t r = pread(fd, dst + done, total - done, (off_t) (offset + done));
            if (r < 0 && errno == EINTR) {
                ++io.pread_calls;
                continue;
            }
            if (r < 0 && done == 0 && (errno == EFAULT || errno == EINVAL)) {
                fallback_errno = errno;
                return false;
            }
            ++io.pread_calls;
            if (r <= 0) {
                on_error(offset + done, r, errno);
            }
            io.pread_bytes += (uint64_t) r;
            done += (size_t) r;
        }
    } else {
        struct iovec local_stack[16];
        std::vector<struct iovec> local_heap;
        struct iovec * cur = local_stack;
        if (niov > 16) {
            local_heap.resize((size_t) niov);
            cur = local_heap.data();
        }
        std::memcpy(cur, iov, (size_t) niov * sizeof(struct iovec));
        int head = 0;
        while (done < total) {
            const ssize_t r = preadv(fd, cur + head, niov - head, (off_t) (offset + done));
            if (r < 0 && errno == EINTR) {
                ++io.pread_calls;
                continue;
            }
            if (r < 0 && done == 0 && (errno == EFAULT || errno == EINVAL)) {
                fallback_errno = errno;
                return false;
            }
            ++io.pread_calls;
            if (r <= 0) {
                on_error(offset + done, r, errno);
            }
            io.pread_bytes += (uint64_t) r;
            done += (size_t) r;
            size_t adv = (size_t) r;
            while (head < niov && adv >= cur[head].iov_len) {
                adv -= cur[head].iov_len;
                ++head;
            }
            if (head < niov && adv > 0) {
                cur[head].iov_base = (uint8_t *) cur[head].iov_base + adv;
                cur[head].iov_len -= adv;
            }
        }
    }
#endif
    const int64_t t1 = llama_moe_io_now_ns();
    io.pread_ns += t1 - t0;
    on_pread_done();
    ++io.direct_ok;
    return true;
}

// ── Pipelined Linux AIO (SYS_io_setup/io_submit/io_getevents) ────────────────

#if defined(__linux__)
struct llama_moe_aio_context {
    aio_context_t ctx = 0;
    bool initialized = false;
    bool unavailable = false;

    ~llama_moe_aio_context() {
        if (ctx != 0) {
            (void) syscall(__NR_io_destroy, ctx);
            ctx = 0;
        }
    }

    bool ensure_init(unsigned nr_events = 16) {
        if (initialized) return !unavailable;
        initialized = true;
        ctx = 0;
        if (syscall(__NR_io_setup, nr_events, &ctx) < 0) {
            ctx = 0;
            unavailable = true;
            return false;
        }
        return true;
    }
};

// Submits `n_splits` (2..8) 4 KiB-aligned async O_DIRECT reads into `scratch` in one
// `io_submit()`, overlapping each chunk's `scratch -> iov` scatter memcpy behind the
// remaining in-flight UFS DMA transfers. Falls back to `llama_moe_pread_copy_timed`
// if AIO is unavailable or initial submission fails.
template <typename ErrorFn, typename MidFn>
inline void llama_moe_pread_copy_pipelined(int fd, size_t offset,
                                           struct iovec * iov, int niov,
                                           uint8_t * scratch,
                                           int n_splits,
                                           llama_moe_aio_context & aio,
                                           llama_moe_io_span_timing & io,
                                           ErrorFn on_error, MidFn on_pread_done) {
    size_t total = 0;
    for (int i = 0; i < niov; ++i) {
        total += iov[i].iov_len;
    }
    const int splits = std::max(1, std::min(n_splits, 8));
    if (splits < 2 || total < 512u * 1024u || (offset & 4095u) != 0 || (total & 4095u) != 0 || !aio.ensure_init()) {
        llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io, on_error, on_pread_done);
        return;
    }

    size_t chunk_off[8] = {};
    size_t chunk_len[8] = {};
    const int eff_splits = llama_moe_partition_4k_slices(total, splits, chunk_off, chunk_len);
    if (eff_splits < 2) {
        llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io, on_error, on_pread_done);
        return;
    }

    struct iocb cbs[8];
    struct iocb * ptrs[8];
    for (int s = 0; s < eff_splits; ++s) {
        std::memset(&cbs[s], 0, sizeof(cbs[s]));
        cbs[s].aio_data       = (uint64_t) s;
        cbs[s].aio_lio_opcode = IOCB_CMD_PREAD;
        cbs[s].aio_fildes     = (uint32_t) fd;
        cbs[s].aio_buf        = (uint64_t) (uintptr_t) (scratch + chunk_off[s]);
        cbs[s].aio_nbytes     = chunk_len[s];
        cbs[s].aio_offset     = (int64_t) (offset + chunk_off[s]);
        ptrs[s]               = &cbs[s];
    }

    const int64_t t0 = llama_moe_io_now_ns();
    int submitted = 0;
    while (submitted < splits) {
        const long r = syscall(__NR_io_submit, aio.ctx, (long) (splits - submitted), ptrs + submitted);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (submitted == 0) {
                // Nothing in flight: fall back cleanly to synchronous pread+copy.
                llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io, on_error, on_pread_done);
                return;
            }
            break;
        }
        if (r == 0) break;
        submitted += (int) r;
    }

    // Reap ALL `submitted` iocbs unconditionally before throwing or returning so
    // the kernel never writes into `scratch` after this function exits.
    struct io_event evs[8];
    int completed = 0;
    bool had_error = false;
    size_t err_at = offset;
    ssize_t err_res = 0;
    int err_no = 0;
    int64_t copy_ns_acc = 0;

    while (completed < submitted) {
        const long got = syscall(__NR_io_getevents, aio.ctx, 1L, (long) (submitted - completed), evs, nullptr);
        if (got < 0) {
            if (errno == EINTR) continue;
            if (!had_error) {
                had_error = true;
                err_at = offset;
                err_res = -1;
                err_no = errno;
            }
            break;
        }
        for (long i = 0; i < got; ++i) {
            ++io.pread_calls;
            const int s = (int) evs[i].data;
            const int64_t res = evs[i].res;
            if (s < 0 || s >= splits) {
                if (!had_error) { had_error = true; err_at = offset; err_res = -1; err_no = EIO; }
                continue;
            }
            if (res <= 0) {
                if (!had_error) {
                    had_error = true;
                    err_at = offset + chunk_off[s];
                    err_res = (ssize_t) res;
                    err_no = res < 0 ? (int) (-res) : 0;
                }
                continue;
            }
            size_t got_bytes = (size_t) res;
            io.pread_bytes += (uint64_t) got_bytes;
            // Finish any partial sub-chunk synchronously before scattering.
            while (got_bytes < chunk_len[s]) {
                const ssize_t r = pread(fd, scratch + chunk_off[s] + got_bytes,
                                        chunk_len[s] - got_bytes,
                                        (off_t) (offset + chunk_off[s] + got_bytes));
                ++io.pread_calls;
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    if (!had_error) {
                        had_error = true;
                        err_at = offset + chunk_off[s] + got_bytes;
                        err_res = r;
                        err_no = errno;
                    }
                    break;
                }
                io.pread_bytes += (uint64_t) r;
                got_bytes += (size_t) r;
            }
            if (got_bytes == chunk_len[s] && !had_error) {
                const int64_t c0 = llama_moe_io_now_ns();
                llama_moe_scatter_range(iov, niov, scratch, chunk_off[s], chunk_len[s]);
                copy_ns_acc += llama_moe_io_now_ns() - c0;
                io.copy_bytes += chunk_len[s];
            }
        }
        completed += (int) got;
    }

    if (had_error) {
        on_error(err_at, err_res, err_no);
    }

    // Complete any chunks that io_submit did not accept synchronously.
    for (int s = submitted; s < splits; ++s) {
        size_t done = 0;
        while (done < chunk_len[s]) {
            const ssize_t r = pread(fd, scratch + chunk_off[s] + done,
                                    chunk_len[s] - done,
                                    (off_t) (offset + chunk_off[s] + done));
            ++io.pread_calls;
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                on_error(offset + chunk_off[s] + done, r, errno);
            }
            io.pread_bytes += (uint64_t) r;
            done += (size_t) r;
        }
        const int64_t c0 = llama_moe_io_now_ns();
        llama_moe_scatter_range(iov, niov, scratch, chunk_off[s], chunk_len[s]);
        copy_ns_acc += llama_moe_io_now_ns() - c0;
        io.copy_bytes += chunk_len[s];
    }

    const int64_t t_end = llama_moe_io_now_ns();
    const int64_t wall = std::max<int64_t>(0, t_end - t0);
    io.copy_ns += copy_ns_acc;
    io.pread_ns += std::max<int64_t>(0, wall - copy_ns_acc);
    on_pread_done();
    ++io.direct_ok;
}
#endif // defined(__linux__)

// ── Flat 256-512 KiB Sub-Expert Chunk Work-Stealing ──────────────────────────

// Returns true when background prefetch is actively contending with demand I/O.
// When `demand_gate_active` is true (demand_priority_gate holds demand_inflight > 0),
// background lookahead workers pause before submitting UFS reads, so demand waves
// can safely split experts across idle io_pool threads without flash contention.
inline bool llama_moe_bg_prefetch_active(bool window_mode, bool lookahead_enabled,
                                         bool demand_gate_active, bool prefill_prefetch) {
    return window_mode ? (lookahead_enabled && !demand_gate_active) : prefill_prefetch;
}

// Parses LLAMA_MOE_IO_CHUNK_STEAL mode:
//   unset / empty -> 1 (auto: decode demand waves with 1..12 units when prefetch paused)
//   0 / false / off -> 0 (disabled)
//   1 / true / on -> 1 (auto)
//   2 -> 2 (force on decode demand waves even when background prefetch is active)
// Numeric values are clamped to [0, 2]; unrecognized strings fall back to 1.
inline int llama_moe_parse_chunk_steal_mode(const char * raw) {
    if (!raw || !*raw) {
        return 1;
    }
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "FALSE") == 0 || std::strcmp(raw, "off") == 0 ||
        std::strcmp(raw, "OFF") == 0) {
        return 0;
    }
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
        std::strcmp(raw, "TRUE") == 0 || std::strcmp(raw, "on") == 0 ||
        std::strcmp(raw, "ON") == 0) {
        return 1;
    }
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0') {
        return 1;
    }
    if (v <= 0) return 0;
    if (v >= 2) return 2;
    return (int) v;
}

// Computes the per-expert 4 KiB-aligned sub-expert chunk count (1 = disabled,
// 2..4 = active) for flat chunk work-stealing across `n_threads` io_pool workers.
//
// Targets 240-512 KiB chunks:
//   - Q2_K (~1008-1024 KiB) -> 4 x 252-256 KiB (keeps 4/8 workers balanced for n_units=1..16)
//   - Q4_K (~1792-1920 KiB) -> 4 x 448-480 KiB
//   - 720..959 KiB -> 3 chunks
//   - 480..719 KiB -> 2 chunks
//   - <480 KiB, non-4K aligned, n_threads<2, or n_units>max_units -> 1 (no split)
inline int llama_moe_compute_chunk_steal_splits(int n_threads, size_t n_units,
                                                size_t span_bytes, int max_units = 16) {
    constexpr size_t kMinChunkBytes = 240u * 1024u;
    constexpr size_t kMinSplitTotal = 480u * 1024u;
    if (n_threads < 2 || n_units == 0 || (max_units > 0 && n_units > (size_t) max_units)) {
        return 1;
    }
    if (span_bytes < kMinSplitTotal || (span_bytes & 4095u) != 0) {
        return 1;
    }
    const int max_by_size = (int) std::min<size_t>(4u, span_bytes / kMinChunkBytes);
    if (max_by_size < 2) {
        return 1;
    }
    const int cap = std::min(4, std::max(2, n_threads));
    return std::max(1, std::min(max_by_size, cap));
}

struct llama_moe_chunk_task {
    size_t unit_idx  = 0; // index into caller's active unit array [0..n_units)
    int    slice_idx = 0; // [0..n_slices)
    size_t slice_off = 0; // 4 KiB-aligned byte offset within the unit's iov span
    size_t slice_len = 0; // 4 KiB-aligned byte length of this chunk
};

struct llama_moe_chunk_unit_desc {
    int                  fd          = -1;
    size_t               file_offset = 0; // 4 KiB-aligned file offset
    size_t               total_bytes = 0; // 4 KiB-aligned total span bytes
    const struct iovec * iov         = nullptr;
    int                  niov        = 0;
};

// Builds a flat unit-major list of 4 KiB-aligned sub-expert chunks across
// `units[0..n_units-1]`. Populates `out_tasks` and `out_unit_chunks[u]`.
// Returns total chunk count (0 if any unit cannot be cleanly partitioned into >=2 slices).
inline size_t llama_moe_build_chunk_tasks(const llama_moe_chunk_unit_desc * units,
                                          size_t n_units,
                                          int target_splits,
                                          std::vector<llama_moe_chunk_task> & out_tasks,
                                          std::vector<int> & out_unit_chunks) {
    out_tasks.clear();
    out_unit_chunks.assign(n_units, 0);
    if (!units || n_units == 0 || target_splits < 2) {
        return 0;
    }
    out_tasks.reserve(n_units * (size_t) std::min(target_splits, 8));
    for (size_t u = 0; u < n_units; ++u) {
        const auto & ud = units[u];
        if (ud.fd < 0 || !ud.iov || ud.niov <= 0 || ud.total_bytes == 0 ||
            (ud.file_offset & 4095u) != 0 || (ud.total_bytes & 4095u) != 0) {
            out_tasks.clear();
            out_unit_chunks.clear();
            return 0;
        }
        size_t offs[8] = {};
        size_t lens[8] = {};
        const int eff = llama_moe_partition_4k_slices(ud.total_bytes, target_splits, offs, lens);
        if (eff < 2) {
            out_tasks.clear();
            out_unit_chunks.clear();
            return 0;
        }
        out_unit_chunks[u] = eff;
        for (int s = 0; s < eff; ++s) {
            out_tasks.push_back({ u, s, offs[s], lens[s] });
        }
    }
    return out_tasks.size();
}

#ifndef _WIN32
// RAII wrapper for a 4 KiB-aligned thread_local O_DIRECT scratch buffer.
// Frees the backing allocation automatically on thread exit so dynamic or
// short-lived worker threads never leak posix_memalign() memory.
struct llama_moe_aligned_scratch {
    uint8_t * ptr = nullptr;
    size_t    cap = 0;

    llama_moe_aligned_scratch() = default;
    llama_moe_aligned_scratch(const llama_moe_aligned_scratch &) = delete;
    llama_moe_aligned_scratch & operator=(const llama_moe_aligned_scratch &) = delete;

    ~llama_moe_aligned_scratch() {
        if (ptr) {
            std::free(ptr);
        }
    }

    uint8_t * ensure(size_t need, const char * err_msg) {
        if (cap < need) {
            // aligned_alloc() is API 28+ on Android (minSdk 24); posix_memalign() is available
            // on every supported API level and gives the 4096-byte alignment O_DIRECT needs.
            // Allocate before freeing the old buffer so a failure leaves ptr/cap valid.
            void * aligned = nullptr;
            if (posix_memalign(&aligned, 4096, need) != 0 || aligned == nullptr) {
                throw std::runtime_error(err_msg);
            }
            if (ptr) {
                std::free(ptr);
            }
            ptr = static_cast<uint8_t *>(aligned);
            cap = need;
        }
        return ptr;
    }
};

// Executes a flat 4 KiB-aligned sub-expert chunk work-stealing wave across
// worker threads launched via `launch_fn(int n_workers, const auto & worker_body)`.
//
// Invariants:
//   - Workers steal chunks atomically via `next_chunk.fetch_add(1)`, pread into a
//     thread_local 4 KiB-aligned scratch buffer, and scatter into disjoint unit iovs.
//   - Per-unit completion barrier (`remaining[u].fetch_sub(1, acq_rel) == 1`):
//     ONLY the last completing chunk of unit `u` runs `on_unit_complete(u)` (after
//     all sibling chunks happen-before via acq_rel) or `on_unit_error(u, eptr)`.
//   - Worker body is completely wrapped in try/catch so no exception ever escapes
//     an io_pool worker thread.
//   - Any unit not finalized after workers join is still cleaned up via `on_unit_error`.
template <typename LaunchFn, typename PreadErrFn, typename CompleteFn, typename UnitErrFn>
inline bool llama_moe_run_chunk_steal(
        const llama_moe_chunk_unit_desc * units,
        size_t n_units,
        const std::vector<llama_moe_chunk_task> & tasks,
        const std::vector<int> & unit_chunks,
        int n_threads,
        LaunchFn && launch_fn,
        PreadErrFn && on_pread_error,
        CompleteFn && on_unit_complete,
        UnitErrFn && on_unit_error,
        std::vector<llama_moe_io_span_timing> & out_chunk_io,
        std::vector<std::exception_ptr> & out_unit_errs) {
    const size_t total_chunks = tasks.size();
    if (!units || n_units == 0 || total_chunks == 0 || unit_chunks.size() != n_units || n_threads < 2) {
        return false;
    }

    out_chunk_io.assign(total_chunks, llama_moe_io_span_timing{});
    out_unit_errs.assign(n_units, std::exception_ptr{});

    auto remaining      = std::unique_ptr<std::atomic<int>[]>(new std::atomic<int>[n_units]);
    auto unit_failed    = std::unique_ptr<std::atomic<bool>[]>(new std::atomic<bool>[n_units]);
    auto unit_finalized = std::unique_ptr<std::atomic<bool>[]>(new std::atomic<bool>[n_units]);
    for (size_t u = 0; u < n_units; ++u) {
        remaining[u].store(unit_chunks[u], std::memory_order_relaxed);
        unit_failed[u].store(false, std::memory_order_relaxed);
        unit_finalized[u].store(false, std::memory_order_relaxed);
    }

    std::atomic<size_t> next_chunk{0};
    std::mutex err_mtx;
    std::exception_ptr fatal_err;

    auto worker = [&]() {
        static thread_local llama_moe_aligned_scratch tl_scratch;
        try {
            for (;;) {
                const size_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= total_chunks) {
                    break;
                }
                const auto & task = tasks[c];
                const size_t u    = task.unit_idx;
                const auto & ud   = units[u];

                if (!unit_failed[u].load(std::memory_order_acquire)) {
                    try {
                        const size_t len = task.slice_len;
                        uint8_t * buf = tl_scratch.ensure(len, "failed to allocate aligned MoE chunk read buffer");
                        llama_moe_io_span_timing cio;
                        const int64_t t0 = llama_moe_io_now_ns();
                        size_t done = 0;
                        while (done < len) {
                            const ssize_t r = pread(ud.fd, buf + done, len - done,
                                                    (off_t) (ud.file_offset + task.slice_off + done));
                            ++cio.pread_calls;
                            if (r < 0 && errno == EINTR) {
                                continue;
                            }
                            if (r <= 0) {
                                on_pread_error(ud.file_offset + task.slice_off + done, r, errno);
                            }
                            cio.pread_bytes += (uint64_t) r;
                            done += (size_t) r;
                        }
                        const int64_t t1 = llama_moe_io_now_ns();
                        cio.pread_ns = t1 - t0;
                        const size_t copied = llama_moe_scatter_slice(
                            ud.iov, ud.niov, task.slice_off, buf, len);
                        if (copied != len) {
                            throw std::runtime_error("MoE chunk scatter length mismatch");
                        }
                        const int64_t t2 = llama_moe_io_now_ns();
                        cio.copy_ns    = t2 - t1;
                        cio.copy_bytes = len;
                        out_chunk_io[c] = cio;
                    } catch (...) {
                        unit_failed[u].store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (!out_unit_errs[u]) {
                            out_unit_errs[u] = std::current_exception();
                        }
                    }
                }

                // Per-expert completion barrier: only the last completing chunk
                // runs finalization (CRC32, publish, finish_managed) or error cleanup.
                if (remaining[u].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (!unit_failed[u].load(std::memory_order_acquire)) {
                        try {
                            on_unit_complete(u);
                        } catch (...) {
                            unit_failed[u].store(true, std::memory_order_release);
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (!out_unit_errs[u]) {
                                out_unit_errs[u] = std::current_exception();
                            }
                        }
                    }
                    if (unit_failed[u].load(std::memory_order_acquire)) {
                        std::exception_ptr eptr;
                        {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            eptr = out_unit_errs[u];
                        }
                        try {
                            on_unit_error(u, eptr);
                        } catch (const std::exception & e) {
                            std::fprintf(stderr, "llama_moe_run_chunk_steal: on_unit_error(unit=%zu) threw: %s\n", u, e.what());
                        } catch (...) {
                            std::fprintf(stderr, "llama_moe_run_chunk_steal: on_unit_error(unit=%zu) threw unknown exception\n", u);
                        }
                    }
                    unit_finalized[u].store(true, std::memory_order_release);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mtx);
            if (!fatal_err) {
                fatal_err = std::current_exception();
            }
        }
    };

    const int n_workers = std::max(1, std::min(n_threads, (int) total_chunks));
    if (!launch_fn(n_workers, worker)) {
        return false;
    }

    // Defensive sweep: ensure any unfinalized unit runs error cleanup so no
    // managed ticket or direct-read reservation can ever leak.
    for (size_t u = 0; u < n_units; ++u) {
        if (!unit_finalized[u].load(std::memory_order_acquire)) {
            std::exception_ptr eptr = out_unit_errs[u] ? out_unit_errs[u] : fatal_err;
            if (!eptr) {
                eptr = std::make_exception_ptr(
                    std::runtime_error("MoE chunk work-steal unit did not complete"));
            }
            out_unit_errs[u] = eptr;
            try {
                on_unit_error(u, eptr);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "llama_moe_run_chunk_steal: defensive on_unit_error(unit=%zu) threw: %s\n", u, e.what());
            } catch (...) {
                std::fprintf(stderr, "llama_moe_run_chunk_steal: defensive on_unit_error(unit=%zu) threw unknown exception\n", u);
            }
        }
    }
    if (fatal_err) {
        bool any_unit_err = false;
        for (size_t u = 0; u < n_units; ++u) {
            if (out_unit_errs[u]) {
                any_unit_err = true;
                break;
            }
        }
        if (!any_unit_err) {
            out_unit_errs[0] = fatal_err;
        }
    }
    return true;
}
#endif // !defined(_WIN32)
