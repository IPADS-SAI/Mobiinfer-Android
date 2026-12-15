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
#include "llama-moe-crc-cache.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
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

static uint32_t test_crc32_update(uint32_t crc, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t) (-(int32_t) (c & 1u)));
        }
    }
    return ~c;
}

static void test_demand_gate_and_chunk_steal_policy() {
    // 1. Demand-priority gate unblocks mt_split / chunk_steal when lookahead is paused.
    //    (window_mode=true, lookahead=true, demand_gate=false) -> bg prefetch active
    CHECK(llama_moe_bg_prefetch_active(true, true, false, false) == true);
    //    (window_mode=true, lookahead=true, demand_gate=true) -> paused by demand gate -> NOT active
    CHECK(llama_moe_bg_prefetch_active(true, true, true, false) == false);
    //    (window_mode=true, lookahead=false, demand_gate=false) -> NOT active
    CHECK(llama_moe_bg_prefetch_active(true, false, false, true) == false);
    //    (window_mode=false, prefill_prefetch=true) -> follows prefill_prefetch
    CHECK(llama_moe_bg_prefetch_active(false, false, true, true) == true);
    CHECK(llama_moe_bg_prefetch_active(false, true, false, false) == false);

    // 2. LLAMA_MOE_IO_CHUNK_STEAL env parser
    CHECK(llama_moe_parse_chunk_steal_mode(nullptr) == 1);
    CHECK(llama_moe_parse_chunk_steal_mode("") == 1);
    CHECK(llama_moe_parse_chunk_steal_mode("0") == 0);
    CHECK(llama_moe_parse_chunk_steal_mode("false") == 0);
    CHECK(llama_moe_parse_chunk_steal_mode("off") == 0);
    CHECK(llama_moe_parse_chunk_steal_mode("1") == 1);
    CHECK(llama_moe_parse_chunk_steal_mode("true") == 1);
    CHECK(llama_moe_parse_chunk_steal_mode("on") == 1);
    CHECK(llama_moe_parse_chunk_steal_mode("2") == 2);
    CHECK(llama_moe_parse_chunk_steal_mode("99") == 2);   // clamped to 2
    CHECK(llama_moe_parse_chunk_steal_mode("-3") == 0);   // clamped to 0
    CHECK(llama_moe_parse_chunk_steal_mode("bogus") == 1); // fallback default 1

    // 3. Per-expert chunk split sizing across Q2_K/Q4_K sizes & miss counts
    CHECK(llama_moe_compute_chunk_steal_splits(1, 3, 1024u * 1024u) == 1);          // single thread
    CHECK(llama_moe_compute_chunk_steal_splits(4, 0, 1024u * 1024u) == 1);          // 0 units
    CHECK(llama_moe_compute_chunk_steal_splits(4, 17, 1024u * 1024u) == 1);         // > max_units (16)
    CHECK(llama_moe_compute_chunk_steal_splits(4, 3, 384u * 1024u) == 1);           // < 480 KiB
    CHECK(llama_moe_compute_chunk_steal_splits(4, 3, 1024u * 1024u + 64u) == 1);    // non-4K aligned
    CHECK(llama_moe_compute_chunk_steal_splits(4, 3, 512u * 1024u) == 2);           // 512 KiB -> 2 x 256 KiB
    CHECK(llama_moe_compute_chunk_steal_splits(4, 3, 768u * 1024u) == 3);           // 768 KiB -> 3 x 256 KiB
    CHECK(llama_moe_compute_chunk_steal_splits(4, 1, 1008u * 1024u) == 4);          // Q2_K 1008 KiB -> 4 x 252 KiB
    CHECK(llama_moe_compute_chunk_steal_splits(4, 1, 1024u * 1024u) == 4);          // Q2_K 1024 KiB -> 4 x 256 KiB
    CHECK(llama_moe_compute_chunk_steal_splits(4, 5, 1024u * 1024u) == 4);          // Q2_K n_miss=5 -> 20 chunks
    CHECK(llama_moe_compute_chunk_steal_splits(4, 16, 1920u * 1024u) == 4);         // Q4_K 1.88 MiB -> 4 x 480 KiB
    CHECK(llama_moe_compute_chunk_steal_splits(2, 3, 1920u * 1024u) == 2);          // capped by 2 threads
}

static void test_chunk_steal_multithreaded_parity_and_crc() {
    // Create a 10 MiB temp file containing 10 distinct 1 MiB experts (Q2_K stride)
    char tmpl[] = "/tmp/test-moe-chunk-steal-XXXXXX";
    const int fd_rw = mkstemp(tmpl);
    CHECK(fd_rw >= 0);
    if (fd_rw < 0) return;

    const size_t n_experts_file = 10;
    const size_t stride = 1024u * 1024u; // 1 MiB (4K aligned)
    const size_t file_size = n_experts_file * stride;
    std::vector<uint8_t> ref(file_size);
    std::vector<uint32_t> expected_crc(n_experts_file, 0);
    for (size_t e = 0; e < n_experts_file; ++e) {
        uint8_t * base = ref.data() + e * stride;
        for (size_t i = 0; i < stride; ++i) {
            base[i] = (uint8_t) ((i * 131u + (e + 1u) * 53u + (i >> 10) * 19u) & 0xFFu);
        }
        expected_crc[e] = test_crc32_update(0, base, stride);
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

    auto launch_threads = [](int n_workers, const auto & worker_fn) -> bool {
        std::vector<std::thread> threads;
        threads.reserve((size_t) n_workers);
        for (int t = 0; t < n_workers; ++t) {
            threads.emplace_back([&]() { worker_fn(); });
        }
        for (auto & t : threads) t.join();
        return true;
    };
    auto on_pread_err = [](size_t at, ssize_t r, int err) {
        throw std::runtime_error("pread failed at " + std::to_string(at) +
                                 " r=" + std::to_string(r) + " err=" + std::to_string(err));
    };

    // Non-uniform 3-family iov split summing to exactly 1 MiB
    const size_t s0 = 333333;
    const size_t s1 = 444444;
    const size_t s2 = stride - s0 - s1;

    llama_moe::verified_crc_bitmap crc_bmp;
    crc_bmp.init(1, (int32_t) n_experts_file);

    // 1. Exact scatter parity + completion barrier firing exactly once for n_miss = 1, 2, 3, 5, 6, 7, 9
    for (size_t n_miss : { (size_t) 1, (size_t) 2, (size_t) 3, (size_t) 5, (size_t) 6, (size_t) 7, (size_t) 9 }) {
        std::vector<std::vector<uint8_t>> b0(n_miss), b1(n_miss), b2(n_miss);
        std::vector<struct iovec> iovs(n_miss * 3);
        std::vector<llama_moe_chunk_unit_desc> descs(n_miss);
        for (size_t u = 0; u < n_miss; ++u) {
            b0[u].assign(s0, 0xAA);
            b1[u].assign(s1, 0xBB);
            b2[u].assign(s2, 0xCC);
            iovs[u * 3 + 0] = { b0[u].data(), s0 };
            iovs[u * 3 + 1] = { b1[u].data(), s1 };
            iovs[u * 3 + 2] = { b2[u].data(), s2 };
            descs[u] = { fd, u * stride, stride, &iovs[u * 3], 3 };
        }

        const int splits = llama_moe_compute_chunk_steal_splits(4, n_miss, stride);
        CHECK(splits == 4);
        std::vector<llama_moe_chunk_task> tasks;
        std::vector<int> unit_chunks;
        const size_t total_chunks = llama_moe_build_chunk_tasks(
            descs.data(), n_miss, splits, tasks, unit_chunks);
        CHECK(total_chunks == n_miss * 4u);

        auto complete_cnt = std::unique_ptr<std::atomic<int>[]>(new std::atomic<int>[n_miss]);
        auto error_cnt    = std::unique_ptr<std::atomic<int>[]>(new std::atomic<int>[n_miss]);
        for (size_t u = 0; u < n_miss; ++u) {
            complete_cnt[u].store(0, std::memory_order_relaxed);
            error_cnt[u].store(0, std::memory_order_relaxed);
        }
        std::atomic<int> crc_computed{0};
        std::atomic<int> crc_skipped{0};

        std::vector<llama_moe_io_span_timing> chunk_io;
        std::vector<std::exception_ptr> unit_errs;
        const bool ok = llama_moe_run_chunk_steal(
            descs.data(), n_miss, tasks, unit_chunks, 4,
            launch_threads,
            on_pread_err,
            [&](size_t u) {
                complete_cnt[u].fetch_add(1, std::memory_order_relaxed);
                if (!crc_bmp.is_verified(0, (int32_t) u)) {
                    uint32_t crc = 0;
                    for (int f = 0; f < 3; ++f) {
                        crc = test_crc32_update(crc, iovs[u * 3 + (size_t) f].iov_base,
                                                iovs[u * 3 + (size_t) f].iov_len);
                    }
                    if (crc != expected_crc[u]) {
                        throw std::runtime_error("unexpected CRC mismatch");
                    }
                    crc_bmp.mark_verified(0, (int32_t) u);
                    crc_computed.fetch_add(1, std::memory_order_relaxed);
                } else {
                    crc_skipped.fetch_add(1, std::memory_order_relaxed);
                }
            },
            [&](size_t u, std::exception_ptr) {
                error_cnt[u].fetch_add(1, std::memory_order_relaxed);
            },
            chunk_io, unit_errs);
        CHECK(ok);
        for (size_t u = 0; u < n_miss; ++u) {
            CHECK(!unit_errs[u]);
            CHECK(complete_cnt[u].load() == 1);
            CHECK(error_cnt[u].load() == 0);
            const uint8_t * exp_base = ref.data() + u * stride;
            CHECK(std::memcmp(b0[u].data(), exp_base, s0) == 0);
            CHECK(std::memcmp(b1[u].data(), exp_base + s0, s1) == 0);
            CHECK(std::memcmp(b2[u].data(), exp_base + s0 + s1, s2) == 0);
        }
        // Verify CRC verified-once bitmap works across waves:
        // On n_miss=1 -> 1 computed; on n_miss=9 -> experts 0..6 already verified (7 skipped, 2 computed).
        if (n_miss == 1) {
            CHECK(crc_computed.load() == 1 && crc_skipped.load() == 0);
        } else if (n_miss == 9) {
            CHECK(crc_computed.load() == 2 && crc_skipped.load() == 7);
        }
    }

    // 2. CRC32 corruption catch + pread error + exception unwind cleanup
    {
        const size_t n_miss = 3;
        std::vector<std::vector<uint8_t>> bufs(n_miss);
        std::vector<struct iovec> iovs(n_miss);
        std::vector<llama_moe_chunk_unit_desc> descs(n_miss);
        for (size_t u = 0; u < n_miss; ++u) {
            bufs[u].assign(stride, 0);
            iovs[u] = { bufs[u].data(), stride };
            // Unit 0: healthy; Unit 1: healthy read but forced CRC mismatch; Unit 2: out-of-range EOF pread error
            const size_t off = (u == 2) ? (n_experts_file + 2u) * stride : u * stride;
            descs[u] = { fd, off, stride, &iovs[u], 1 };
        }
        std::vector<llama_moe_chunk_task> tasks;
        std::vector<int> unit_chunks;
        CHECK(llama_moe_build_chunk_tasks(descs.data(), n_miss, 4, tasks, unit_chunks) == 12u);

        auto complete_cnt = std::unique_ptr<std::atomic<int>[]>(new std::atomic<int>[n_miss]);
        auto error_cnt    = std::unique_ptr<std::atomic<int>[]>(new std::atomic<int>[n_miss]);
        for (size_t u = 0; u < n_miss; ++u) {
            complete_cnt[u].store(0, std::memory_order_relaxed);
            error_cnt[u].store(0, std::memory_order_relaxed);
        }

        std::vector<llama_moe_io_span_timing> chunk_io;
        std::vector<std::exception_ptr> unit_errs;
        const bool ok = llama_moe_run_chunk_steal(
            descs.data(), n_miss, tasks, unit_chunks, 4,
            launch_threads,
            on_pread_err,
            [&](size_t u) {
                complete_cnt[u].fetch_add(1, std::memory_order_relaxed);
                uint32_t crc = test_crc32_update(0, bufs[u].data(), stride);
                uint32_t want = expected_crc[u];
                if (u == 1) {
                    want ^= 0xDEADBEEFu; // simulate corruption on unit 1
                }
                if (crc != want) {
                    throw std::runtime_error("MoE expert CRC mismatch");
                }
            },
            [&](size_t u, std::exception_ptr eptr) {
                CHECK((bool) eptr);
                error_cnt[u].fetch_add(1, std::memory_order_relaxed);
            },
            chunk_io, unit_errs);
        CHECK(ok);
        // Unit 0: succeeded cleanly
        CHECK(!unit_errs[0]);
        CHECK(complete_cnt[0].load() == 1);
        CHECK(error_cnt[0].load() == 0);
        CHECK(std::memcmp(bufs[0].data(), ref.data(), stride) == 0);
        // Unit 1: CRC mismatch caught in on_unit_complete -> on_unit_error called exactly once
        CHECK((bool) unit_errs[1]);
        CHECK(complete_cnt[1].load() == 1);
        CHECK(error_cnt[1].load() == 1);
        // Unit 2: pread EOF error -> on_unit_complete skipped, on_unit_error called exactly once
        CHECK((bool) unit_errs[2]);
        CHECK(complete_cnt[2].load() == 0);
        CHECK(error_cnt[2].load() == 1);
    }

    close(fd);
    unlink(tmpl);
}

int main() {
    test_alignment_check();
    test_scatter_range_out_of_order();
    test_aio_splits_and_lpt_and_cap();
    test_mt_splits_and_slice_scatter();
    test_demand_gate_and_chunk_steal_policy();
    test_chunk_steal_multithreaded_parity_and_crc();
    test_perf_core_classifier();
    test_zerocopy_and_pipelined_aio_file_io();

    if (g_failures > 0) {
        std::printf("FAILED: %d assertion(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test-moe-io-engine (all assertions passed)\n");
    return 0;
}
