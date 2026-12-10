#pragma once
// Diagnostic-only timing for the O_DIRECT MoE read path.
//
// `readv_span_direct()` used to run the pread loop and the scratch->slot memcpy
// loop back to back, so a layer's "slowest read" could not be split into I/O
// service time and copy time.  This header hosts the byte-for-byte identical
// two loops with segment timestamps and counters added.  The production path
// and the host unit test both call the same function, so the accounting can be
// checked without a device.
//
// Invariants (see tests/test-moe-io-timing.cpp):
//   * pread_bytes == copy_bytes == span bytes for a successful direct read;
//   * pread_calls counts every pread() return, including EINTR retries;
//   * pread_ns covers only the pread loop; copy_ns covers only the memcpy loop;
//   * direct_ok is incremented once per completed direct span.
//
// No bytes are moved differently because of this instrumentation; the loops
// keep the original pread()/memcpy() calls and error policy (the caller's
// on_error callback throws exactly the same exception as before).

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>

#ifdef _WIN32
#include <io.h>
#else
#include <sys/uio.h>
#include <unistd.h>
#endif

struct llama_moe_io_span_timing {
    int64_t  pread_ns       = 0;  // wall time of the pread loop
    int64_t  copy_ns        = 0;  // wall time of the scratch -> iov memcpy loop
    int64_t  upload_ns      = 0;  // wall time of an optional backend upload loop
    int64_t  unit_total_ns  = 0;  // wall time of the whole read unit (set by caller)
    uint64_t pread_calls    = 0;  // number of pread() returns, EINTR included
    uint64_t pread_bytes    = 0;  // bytes actually returned by pread()
    uint64_t copy_bytes     = 0;  // bytes copied from scratch to iov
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
