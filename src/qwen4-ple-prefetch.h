#pragma once

// Page planning for the Qwen4 PLE MADV_WILLNEED prefetch.
//
// This helper is deliberately syscall-free so the host unit test can exercise
// the exact page/span math used by qwen4exp.cpp.  It never reads or writes the
// table; the caller turns the returned spans into madvise(MADV_WILLNEED).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(__linux__)
#include "llama-thread-affinity.h"
#include <condition_variable>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>
#endif

struct q4_ple_prefetch_span {
    uintptr_t begin;
    size_t    bytes;
};

struct q4_ple_prefetch_plan {
    size_t n_pages;
    size_t n_spans;
};

// Map the selected rows onto page-aligned spans.
//   base        start address of the table mapping
//   table_bytes size of the table mapping
//   row_bytes   bytes actually gathered per row
//   row_stride  ggml nb[1] (may include padding)
//   rows        selected row indices
//   page        sysconf(_SC_PAGESIZE)
// Out-of-range/negative rows are ignored.  pages/spans are truncated at the
// supplied capacities.  Adjacent pages are merged into one span.
inline q4_ple_prefetch_plan q4_ple_prefetch_compute(
        uintptr_t base, size_t table_bytes, size_t row_bytes, size_t row_stride,
        const int32_t * rows, size_t n_rows, size_t page,
        uintptr_t * pages, size_t max_pages,
        q4_ple_prefetch_span * spans, size_t max_spans) {
    q4_ple_prefetch_plan plan{0, 0};
    if (page == 0 || row_bytes == 0 || row_stride == 0 || table_bytes == 0 ||
        rows == nullptr || pages == nullptr || spans == nullptr) {
        return plan;
    }

    const uintptr_t end = base + table_bytes;
    size_t n_pages = 0;

    for (size_t i = 0; i < n_rows; ++i) {
        const int32_t row = rows[i];
        if (row < 0) {
            continue;
        }
        const uintptr_t off = base + (uintptr_t) row * row_stride;
        if (off < base || off > end || row_bytes > end - off) {
            continue;
        }
        for (uintptr_t p = off - off % (uintptr_t) page;
             p < off + row_bytes && n_pages < max_pages;
             p += (uintptr_t) page) {
            pages[n_pages++] = p;
        }
    }
    if (n_pages == 0) {
        return plan;
    }

    std::sort(pages, pages + n_pages);
    n_pages = (size_t) (std::unique(pages, pages + n_pages) - pages);

    size_t n_spans = 0;
    for (size_t i = 0; i < n_pages; ) {
        size_t j = i + 1;
        while (j < n_pages && pages[j] == pages[j - 1] + (uintptr_t) page) {
            ++j;
        }
        if (n_spans < max_spans) {
            spans[n_spans].begin = pages[i];
            spans[n_spans].bytes = (j - i) * page;
            ++n_spans;
        }
        i = j;
    }

    plan.n_pages = n_pages;
    plan.n_spans = n_spans;
    return plan;
}

#if defined(__linux__)
// Persistent worker pool for Qwen4 PLE MADV_WILLNEED prefetch.
// Supports both blocking run_sync() (decode / hoisted prefill) and non-blocking
// submit_async() (wide prefill overlapping Layer 0 DSP execution) without
// per-ubatch std::thread spawn/join churn. Destructor and every new submission
// drain any in-flight async work so spans and the PLE table mapping stay valid
// for the entire lifetime of every madvise syscall.
class q4_ple_madvise_pool {
public:
    static constexpr int kMaxWorkers = 8;

    using advise_fn_t = void (*)(uintptr_t begin, size_t bytes, void * user_data);

    explicit q4_ple_madvise_pool(advise_fn_t advise_fn = &default_advise, void * user_data = nullptr)
        : advise_fn_(advise_fn ? advise_fn : &default_advise), user_data_(user_data) {}

    ~q4_ple_madvise_pool() {
        drain();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto & w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    q4_ple_madvise_pool(const q4_ple_madvise_pool &) = delete;
    q4_ple_madvise_pool & operator=(const q4_ple_madvise_pool &) = delete;

    // Wait for any in-flight async submission to finish. Safe to call repeatedly.
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!async_inflight_) {
            return;
        }
        cv_done_.wait(lk, [&]() { return done_count_ >= active_workers_; });
        async_inflight_ = false;
        cur_spans_      = nullptr;
        cur_n_spans_    = 0;
        cur_threads_    = 0;
        active_workers_ = 0;
    }

    // Blocking parallel prefetch: caller executes slice 0, workers execute 1..total_threads-1.
    int run_sync(const q4_ple_prefetch_span * spans, size_t n_spans) {
        drain();
        if (spans == nullptr || n_spans == 0) {
            return 0;
        }
        if (n_spans < 16) {
            for (size_t i = 0; i < n_spans; ++i) {
                advise_fn_(spans[i].begin, spans[i].bytes, user_data_);
            }
            return 1;
        }
        const int total_threads = (int) std::min<size_t>((size_t) kMaxWorkers, n_spans / 2);
        const int need_workers  = total_threads - 1;
        ensure_workers(need_workers);

        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_spans_        = spans;
            cur_n_spans_      = n_spans;
            cur_threads_      = total_threads;
            cur_slice_offset_ = 1;
            done_count_       = 0;
            active_workers_   = need_workers;
            async_inflight_   = false;
            ++gen_;
        }
        cv_work_.notify_all();

        const size_t hi0 = n_spans / (size_t) total_threads;
        for (size_t i = 0; i < hi0; ++i) {
            advise_fn_(spans[i].begin, spans[i].bytes, user_data_);
        }

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_count_ >= active_workers_; });
        cur_spans_      = nullptr;
        cur_n_spans_    = 0;
        cur_threads_    = 0;
        active_workers_ = 0;
        return total_threads;
    }

    // Non-blocking parallel prefetch onto persistent workers. Takes ownership of
    // `spans` and drains any prior in-flight async job before publishing the new one.
    int submit_async(std::vector<q4_ple_prefetch_span> && spans) {
        drain();
        if (spans.empty()) {
            return 0;
        }
        const int n_workers = (int) std::min<size_t>((size_t) kMaxWorkers, spans.size());
        ensure_workers(n_workers);

        {
            std::lock_guard<std::mutex> lk(mu_);
            async_spans_      = std::move(spans);
            cur_spans_        = async_spans_.data();
            cur_n_spans_      = async_spans_.size();
            cur_threads_      = n_workers;
            cur_slice_offset_ = 0;
            done_count_       = 0;
            active_workers_   = n_workers;
            async_inflight_   = true;
            ++gen_;
        }
        cv_work_.notify_all();
        return n_workers;
    }

    size_t worker_count() const { return workers_.size(); }

private:
    static void default_advise(uintptr_t begin, size_t bytes, void *) {
        (void) madvise(reinterpret_cast<void *>(begin), bytes, MADV_WILLNEED);
    }

    void ensure_workers(int count) {
        if ((int) workers_.size() >= count) {
            return;
        }
        uint64_t init_gen = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            init_gen = gen_;
        }
        while ((int) workers_.size() < count) {
            const int wid = (int) workers_.size();
            workers_.emplace_back([this, wid, init_gen]() { worker_loop(wid, init_gen); });
        }
    }

    void worker_loop(int wid, uint64_t seen_gen) {
        llama_configure_worker_thread("ple-madv", wid, llama_worker_class::background_io);
        for (;;) {
            const q4_ple_prefetch_span * spans = nullptr;
            size_t n_spans = 0;
            int total_threads = 0;
            int slice_idx = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) {
                    return;
                }
                seen_gen = gen_;
                if (wid >= active_workers_) {
                    continue;
                }
                spans         = cur_spans_;
                n_spans       = cur_n_spans_;
                total_threads = cur_threads_;
                slice_idx     = wid + cur_slice_offset_;
            }

            const size_t lo = (n_spans * (size_t) slice_idx) / (size_t) total_threads;
            const size_t hi = (n_spans * (size_t) (slice_idx + 1)) / (size_t) total_threads;
            for (size_t i = lo; i < hi; ++i) {
                advise_fn_(spans[i].begin, spans[i].bytes, user_data_);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_count_ >= active_workers_) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    advise_fn_t                       advise_fn_        = &default_advise;
    void *                            user_data_        = nullptr;
    std::mutex                        mu_;
    std::condition_variable           cv_work_;
    std::condition_variable           cv_done_;
    std::vector<std::thread>          workers_;
    std::vector<q4_ple_prefetch_span> async_spans_;
    const q4_ple_prefetch_span *      cur_spans_        = nullptr;
    size_t                            cur_n_spans_      = 0;
    int                               cur_threads_      = 0;
    int                               cur_slice_offset_ = 0;
    int                               active_workers_   = 0;
    int                               done_count_       = 0;
    uint64_t                          gen_              = 0;
    bool                              async_inflight_   = false;
    bool                              stop_             = false;
};
#else
class q4_ple_madvise_pool {
public:
    void drain() {}
};
#endif
