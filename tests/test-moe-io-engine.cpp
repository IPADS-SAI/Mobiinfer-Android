// Host unit tests for MoE I/O engine primitives in src/llama-moe-io-timing.h:
//   - Zero-copy direct-to-target alignment check & pread/preadv + EFAULT fallback
//   - Out-of-order chunk scatter across non-uniform multi-iovec spans
//   - Pipelined Linux AIO (SYS_io_setup/io_submit/io_getevents) read + scatter
//   - Auto AIO split sizing, LPT merged-run dispatch, balanced run cap
//   - 3-tier heterogeneous SoC Performance non-Prime core classifier

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "llama-moe-io-timing.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static int g_failures = 0;

static void check(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check(#expr, (bool)(expr), __LINE__)

static void test_alignment_check() {
    void * buf = nullptr;
    CHECK(posix_memalign(&buf, 4096, 16384) == 0 && buf != nullptr);
    uint8_t * p = (uint8_t *) buf;

    struct iovec good[2] = { { p, 4096 }, { p + 8192, 8192 } };
    CHECK(llama_moe_iov_direct_aligned(good, 2, 4096));

    struct iovec bad_ptr[1] = { { p + 512, 4096 } };
    CHECK(!llama_moe_iov_direct_aligned(bad_ptr, 1, 4096));

    struct iovec bad_len[1] = { { p, 4096 + 512 } };
    CHECK(!llama_moe_iov_direct_aligned(bad_len, 1, 4096));

    struct iovec zero_len[1] = { { p, 0 } };
    CHECK(!llama_moe_iov_direct_aligned(zero_len, 1, 4096));

    CHECK(!llama_moe_iov_direct_aligned(nullptr, 1, 4096));
    CHECK(!llama_moe_iov_direct_aligned(good, 0, 4096));

    free(buf);
}

static void test_scatter_range_out_of_order() {
    // 3 non-uniform, non-4K-sized iovecs (simulating gate/up/down families)
    const size_t s0 = 300 * 1024 + 137;
    const size_t s1 = 450 * 1024 + 519;
    const size_t s2 = 274 * 1024 - 656; // sum = 1024 KiB exactly
    const size_t total = s0 + s1 + s2;
    CHECK(total == 1024u * 1024u);

    std::vector<uint8_t> src(total);
    for (size_t i = 0; i < total; ++i) {
        src[i] = (uint8_t) ((i * 131u + 17u) & 0xFFu);
    }

    std::vector<uint8_t> d0(s0, 0xAA), d1(s1, 0xBB), d2(s2, 0xCC);
    struct iovec iov[3] = {
        { d0.data(), d0.size() },
        { d1.data(), d1.size() },
        { d2.data(), d2.size() },
    };

    // Scatter 4 chunks in reverse / out-of-order completion order (2, 0, 3, 1)
    const size_t chunk = total / 4;
    const size_t order[4] = { 2, 0, 3, 1 };
    size_t total_copied = 0;
    for (size_t idx : order) {
        total_copied += llama_moe_scatter_range(iov, 3, src.data(), idx * chunk, chunk);
    }
    CHECK(total_copied == total);
    CHECK(std::memcmp(d0.data(), src.data(), s0) == 0);
    CHECK(std::memcmp(d1.data(), src.data() + s0, s1) == 0);
    CHECK(std::memcmp(d2.data(), src.data() + s0 + s1, s2) == 0);
}

static void test_aio_splits_and_lpt_and_cap() {
    // AIO split heuristic (QD_target <= 4)
    CHECK(llama_moe_compute_aio_splits(0, 1, 4, 1920 * 1024) == 1);
    CHECK(llama_moe_compute_aio_splits(1, 1, 4, 256 * 1024) == 1);
    CHECK(llama_moe_compute_aio_splits(1, 1, 4, 1024 * 1024) == 2);
    CHECK(llama_moe_compute_aio_splits(1, 1, 4, 1920 * 1024) == 3);
    CHECK(llama_moe_compute_aio_splits(1, 1, 4, 4 * 1024 * 1024) == 4);
    CHECK(llama_moe_compute_aio_splits(1, 2, 4, 1920 * 1024) == 2);
    CHECK(llama_moe_compute_aio_splits(1, 4, 4, 1920 * 1024) == 1);
    CHECK(llama_moe_compute_aio_splits(1, 4, 4, 1024 * 1024) == 1);
    CHECK(llama_moe_compute_aio_splits(1, 4, 4, 4 * 1024 * 1024) == 1);
    CHECK(llama_moe_compute_aio_splits(4, 4, 4, 1024 * 1024) == 4);

    // Balanced merge run cap
    CHECK(llama_moe_effective_merge_cap(4, 5, 4) == 2);
    CHECK(llama_moe_effective_merge_cap(4, 8, 4) == 2);
    CHECK(llama_moe_effective_merge_cap(4, 12, 4) == 3);
    CHECK(llama_moe_effective_merge_cap(4, 16, 4) == 4);
    CHECK(llama_moe_effective_merge_cap(4, 200, 4) == 4);
    CHECK(llama_moe_effective_merge_cap(4, 5, 1) == 4);

    // LPT order: descending unit count, stable ascending tie-break
    const int counts[5] = { 1, 3, 1, 4, 2 };
    std::vector<size_t> order;
    llama_moe_lpt_order(counts, 5, order);
    CHECK(order.size() == 5);
    CHECK(order[0] == 3); // len 4
    CHECK(order[1] == 1); // len 3
    CHECK(order[2] == 4); // len 2
    CHECK(order[3] == 0); // len 1 (first)
    CHECK(order[4] == 2); // len 1 (second)
}

static void test_perf_core_classifier() {
    bool perf[16] = {};

    // 2-tier SM8750 (6x 3.53 GHz + 2x 4.32 GHz): no Little tier -> returns 0
    const long sm8750[8] = { 3532800, 3532800, 3532800, 3532800, 3532800, 3532800, 4320000, 4320000 };
    CHECK(llama_classify_non_prime_perf_freqs(sm8750, 8, perf) == 0);

    // 3-tier 1+3+4 SoC (4x Little + 3x Perf + 1x Prime): returns 3, marks cpus 4..6 only
    const long tier3_134[8] = { 1800000, 1800000, 1800000, 1800000, 2800000, 2800000, 2800000, 3300000 };
    CHECK(llama_classify_non_prime_perf_freqs(tier3_134, 8, perf) == 3);
    CHECK(!perf[0] && !perf[3] && perf[4] && perf[5] && perf[6] && !perf[7]);

    // 3-tier 2+4+2 SoC (2x Little + 4x Perf + 2x Prime): returns 4, marks cpus 2..5 only
    const long tier3_242[8] = { 1900000, 1900000, 3000000, 3000000, 3000000, 3000000, 3800000, 3800000 };
    CHECK(llama_classify_non_prime_perf_freqs(tier3_242, 8, perf) == 4);
    CHECK(!perf[0] && !perf[1] && perf[2] && perf[3] && perf[4] && perf[5] && !perf[6] && !perf[7]);

    // Homogeneous 8-core: returns 0
    const long homo[8] = { 2400000, 2400000, 2400000, 2400000, 2400000, 2400000, 2400000, 2400000 };
    CHECK(llama_classify_non_prime_perf_freqs(homo, 8, perf) == 0);
}

static void test_zerocopy_and_pipelined_aio_file_io() {
    // Create a 2 MiB temp file with deterministic data
    char tmpl[] = "/tmp/test-moe-io-engine-XXXXXX";
    const int fd_rw = mkstemp(tmpl);
    CHECK(fd_rw >= 0);
    if (fd_rw < 0) return;

    const size_t file_size = 2u * 1024u * 1024u;
    std::vector<uint8_t> ref(file_size);
    for (size_t i = 0; i < file_size; ++i) {
        ref[i] = (uint8_t) ((i * 251u + (i >> 8) * 37u + 13u) & 0xFFu);
    }
    size_t written = 0;
    while (written < file_size) {
        const ssize_t w = write(fd_rw, ref.data() + written, file_size - written);
        CHECK(w > 0);
        if (w <= 0) break;
        written += (size_t) w;
    }
    CHECK(written == file_size);
    close(fd_rw);

    // Try O_DIRECT first; fall back to plain O_RDONLY on filesystems without O_DIRECT (e.g. tmpfs)
    int fd = -1;
#ifdef O_DIRECT
    fd = open(tmpl, O_RDONLY | O_CLOEXEC | O_DIRECT);
#endif
    if (fd < 0) {
        fd = open(tmpl, O_RDONLY | O_CLOEXEC);
    }
    CHECK(fd >= 0);
    if (fd < 0) {
        unlink(tmpl);
        return;
    }

    auto on_err = [](size_t at, ssize_t r, int err) {
        throw std::runtime_error("read error at " + std::to_string(at) + " r=" + std::to_string(r) + " err=" + std::to_string(err));
    };

    // 1. Zero-copy direct read (single iovec + 3 iovecs)
    {
        void * a0 = nullptr, * a1 = nullptr, * a2 = nullptr;
        CHECK(posix_memalign(&a0, 4096, 64 * 1024) == 0);
        CHECK(posix_memalign(&a1, 4096, 128 * 1024) == 0);
        CHECK(posix_memalign(&a2, 4096, 64 * 1024) == 0);
        std::memset(a0, 0x55, 64 * 1024);
        std::memset(a1, 0x55, 128 * 1024);
        std::memset(a2, 0x55, 64 * 1024);
        struct iovec iov[3] = {
            { a0, 64 * 1024 },
            { a1, 128 * 1024 },
            { a2, 64 * 1024 },
        };
        llama_moe_io_span_timing io;
        bool mid_called = false;
        int fb_errno = 0;
        const size_t off = 4096 * 17;
        const bool ok = llama_moe_preadv_direct_zerocopy(
            fd, off, iov, 3, io, on_err, [&]() { mid_called = true; }, fb_errno);
        CHECK(ok);
        CHECK(mid_called);
        CHECK(fb_errno == 0);
        CHECK(io.pread_bytes == 256u * 1024u);
        CHECK(io.copy_bytes == 0);
        CHECK(io.direct_ok == 1);
        CHECK(std::memcmp(a0, ref.data() + off, 64 * 1024) == 0);
        CHECK(std::memcmp(a1, ref.data() + off + 64 * 1024, 128 * 1024) == 0);
        CHECK(std::memcmp(a2, ref.data() + off + 192 * 1024, 64 * 1024) == 0);
        free(a0); free(a1); free(a2);
    }

    // 2. Zero-copy EFAULT fallback check using PROT_NONE mapping (returns false, no throw!)
    {
        void * unwritable = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(unwritable != MAP_FAILED);
        if (unwritable != MAP_FAILED) {
            struct iovec iov[1] = { { unwritable, 4096 } };
            llama_moe_io_span_timing io;
            int fb_errno = 0;
            bool threw = false;
            bool ok = true;
            try {
                ok = llama_moe_preadv_direct_zerocopy(
                    fd, 0, iov, 1, io, on_err, []() {}, fb_errno);
            } catch (...) {
                threw = true;
            }
            CHECK(!threw);
            CHECK(!ok);
            CHECK(fb_errno == EFAULT || fb_errno == EINVAL);
            munmap(unwritable, 4096);
        }
    }

#if defined(__linux__)
    // 3. Pipelined Linux AIO read + out-of-order scatter across 3 non-4K-sized iovecs
    {
        const size_t total = 1920u * 1024u; // 1.875 MiB (exact Q3K/Q4K expert size)
        const size_t s0 = 600 * 1024 + 333;
        const size_t s1 = 700 * 1024 + 777;
        const size_t s2 = total - s0 - s1;
        void * scratch = nullptr;
        CHECK(posix_memalign(&scratch, 4096, total) == 0 && scratch != nullptr);
        llama_moe_aio_context aio;

        for (int splits : { 2, 3, 4 }) {
            std::vector<uint8_t> d0(s0, 0), d1(s1, 0), d2(s2, 0);
            struct iovec iov[3] = {
                { d0.data(), d0.size() },
                { d1.data(), d1.size() },
                { d2.data(), d2.size() },
            };
            llama_moe_io_span_timing io;
            bool mid_called = false;
            const size_t off = 4096 * 8;
            llama_moe_pread_copy_pipelined(
                fd, off, iov, 3, (uint8_t *) scratch, splits, aio, io,
                on_err, [&]() { mid_called = true; });
            CHECK(mid_called);
            CHECK(io.pread_bytes == total);
            CHECK(io.copy_bytes == total);
            CHECK(io.direct_ok == 1);
            CHECK(std::memcmp(d0.data(), ref.data() + off, s0) == 0);
            CHECK(std::memcmp(d1.data(), ref.data() + off + s0, s1) == 0);
            CHECK(std::memcmp(d2.data(), ref.data() + off + s0 + s1, s2) == 0);
        }
        free(scratch);
    }
#endif

    close(fd);
    unlink(tmpl);
}

static void test_mt_splits_and_slice_scatter() {
    // 1. Multi-thread sub-expert split heuristic (SM8750 + SM8850 cross-vendor calibration)
    CHECK(llama_moe_compute_mt_splits(1, 1920u * 1024u) == 1);
    CHECK(llama_moe_compute_mt_splits(4, 512u * 1024u) == 1);      // below 768 KiB threshold
    CHECK(llama_moe_compute_mt_splits(4, 1024u * 1024u + 16u) == 1); // non-4K aligned
    CHECK(llama_moe_compute_mt_splits(4, 1024u * 1024u) == 3);     // 1 MiB -> 3 slices
    CHECK(llama_moe_compute_mt_splits(2, 1024u * 1024u) == 2);     // capped by io_threads=2
    CHECK(llama_moe_compute_mt_splits(4, 1920u * 1024u) == 4);     // 1.875 MiB -> 4 slices
    CHECK(llama_moe_compute_mt_splits(3, 1920u * 1024u) == 3);     // capped by io_threads=3

    // 2. 4 KiB partition + independent slice scatter
    const size_t total = 1920u * 1024u;
    size_t offs[8] = {}, lens[8] = {};
    const int eff = llama_moe_partition_4k_slices(total, 4, offs, lens);
    CHECK(eff == 4);
    size_t sum = 0;
    for (int s = 0; s < eff; ++s) {
        CHECK((offs[s] & 4095u) == 0);
        CHECK((lens[s] & 4095u) == 0);
        CHECK(offs[s] == sum);
        sum += lens[s];
    }
    CHECK(sum == total);

    std::vector<uint8_t> src(total);
    for (size_t i = 0; i < total; ++i) src[i] = (uint8_t) ((i * 131u + 7u) & 0xffu);
    std::vector<uint8_t> d0(555555, 0), d1(777777, 0), d2(total - 555555 - 777777, 0);
    struct iovec iov[3] = {
        { d0.data(), d0.size() },
        { d1.data(), d1.size() },
        { d2.data(), d2.size() },
    };
    for (int s : { 3, 1, 0, 2 }) {
        std::vector<uint8_t> local_slice(src.begin() + (ptrdiff_t) offs[s],
                                         src.begin() + (ptrdiff_t) (offs[s] + lens[s]));
        const size_t c = llama_moe_scatter_slice(iov, 3, offs[s], local_slice.data(), lens[s]);
        CHECK(c == lens[s]);
    }
    CHECK(std::memcmp(d0.data(), src.data(), d0.size()) == 0);
    CHECK(std::memcmp(d1.data(), src.data() + d0.size(), d1.size()) == 0);
    CHECK(std::memcmp(d2.data(), src.data() + d0.size() + d1.size(), d2.size()) == 0);
}

int main() {
    test_alignment_check();
    test_scatter_range_out_of_order();
    test_aio_splits_and_lpt_and_cap();
    test_mt_splits_and_slice_scatter();
    test_perf_core_classifier();
    test_zerocopy_and_pipelined_aio_file_io();

    if (g_failures > 0) {
        std::printf("FAILED: %d assertion(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test-moe-io-engine (all assertions passed)\n");
    return 0;
}
