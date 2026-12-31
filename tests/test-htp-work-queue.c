// Host concurrency and correctness regression test for HTP work-queue.c.
// Compiles the production ggml/src/ggml-hexagon/htp/work-queue.c directly against
// POSIX pthread/condvar shims in tests/htp-work-queue-stubs/ so both functional
// invariants and TSan/ASan/UBSan happen-before edges are verified on the host.

#define _POSIX_C_SOURCE 200809L

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Pre-include host shims with matching include guards before production work-queue.c.
#include "dma-queue.h"
#include "hex-utils.h"
#include "htp-trace.h"

#include "work-queue.c"

// Always active even in Release (-DNDEBUG) builds.
#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            abort();                                                                        \
        }                                                                                   \
    } while (0)

atomic_uint htp_thread_count = 0;

static void sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec  = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

static void * alloc_queue_mem(uint32_t n_threads, uint32_t capacity, uint32_t stack_sz) {
    size_t sz    = work_queue_sizeof(n_threads, capacity, stack_sz);
    size_t align = work_queue_alignof();
    void * mem   = NULL;
    int    rc    = posix_memalign(&mem, align, sz);
    CHECK(rc == 0 && mem != NULL);
    return mem;
}

struct stress_job {
    unsigned    expected_n;
    unsigned    delay_id;
    int         delay_iters;
    atomic_int  exec_count[HTP_MAX_NTHREADS];
    atomic_int  in_flight;
    atomic_bool returned;
    atomic_int  double_exec;
    atomic_int  premature_access;
    atomic_int  oob_id;
};

static void stress_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int id, void * arg) {
    (void) th;
    struct stress_job * job = (struct stress_job *) arg;

    atomic_fetch_add_explicit(&job->in_flight, 1, memory_order_acq_rel);

    if (atomic_load_explicit(&job->returned, memory_order_acquire)) {
        atomic_fetch_add_explicit(&job->premature_access, 1, memory_order_relaxed);
    }

    const unsigned eff_n = (job->expected_n == 0) ? 1u : job->expected_n;
    if (id >= eff_n || n != job->expected_n) {
        atomic_fetch_add_explicit(&job->oob_id, 1, memory_order_relaxed);
    }

    int prev = atomic_fetch_add_explicit(&job->exec_count[id], 1, memory_order_acq_rel);
    if (prev != 0) {
        atomic_fetch_add_explicit(&job->double_exec, 1, memory_order_relaxed);
    }

    if (job->delay_iters > 0 && id == job->delay_id) {
        for (volatile int k = 0; k < job->delay_iters; ++k) {
        }
    }

    if (atomic_load_explicit(&job->returned, memory_order_acquire)) {
        atomic_fetch_add_explicit(&job->premature_access, 1, memory_order_relaxed);
    }

    atomic_fetch_sub_explicit(&job->in_flight, 1, memory_order_acq_rel);
}

static void assert_job_clean(struct stress_job * job, uint32_t max_threads) {
    atomic_store_explicit(&job->returned, true, memory_order_release);

    const int inf = atomic_load_explicit(&job->in_flight, memory_order_acquire);
    CHECK(inf == 0);
    CHECK(atomic_load_explicit(&job->double_exec, memory_order_acquire) == 0);
    CHECK(atomic_load_explicit(&job->premature_access, memory_order_acquire) == 0);
    CHECK(atomic_load_explicit(&job->oob_id, memory_order_acquire) == 0);

    const unsigned eff_n = (job->expected_n == 0) ? 1u : job->expected_n;
    for (unsigned t = 0; t < max_threads; ++t) {
        const int c = atomic_load_explicit(&job->exec_count[t], memory_order_acquire);
        CHECK(c == (t < eff_n ? 1 : 0));
    }
}

static void test_invalid_args(void) {
    const uint32_t stack_sz = 4096;
    void * mem = alloc_queue_mem(4, 16, stack_sz);

    CHECK(work_queue_init(mem, 0, 16, stack_sz, NULL, NULL) == NULL);
    CHECK(work_queue_init(mem, HTP_MAX_NTHREADS + 1, 16, stack_sz, NULL, NULL) == NULL);

    htp_thread_reset();
    work_queue_t q = work_queue_init(mem, 4, 16, stack_sz, NULL, NULL);
    CHECK(q != NULL);
    work_queue_wakeup(q);

    struct stress_job job;
    memset(&job, 0, sizeof(job));
    job.expected_n = 5;
    CHECK(!work_queue_run(q, stress_worker_fn, &job, 5));
    for (unsigned t = 0; t < 4; ++t) {
        CHECK(atomic_load_explicit(&job.exec_count[t], memory_order_acquire) == 0);
    }

    work_queue_free(q);
    free(mem);
}

static void test_basic_dispatch_all_widths(uint32_t n_threads) {
    const uint32_t capacity = 16;
    const uint32_t stack_sz = 4096;
    void * mem = alloc_queue_mem(n_threads, capacity, stack_sz);
    htp_thread_reset();
    work_queue_t q = work_queue_init(mem, n_threads, capacity, stack_sz, NULL, NULL);
    CHECK(q != NULL);
    work_queue_wakeup(q);

    for (unsigned n = 0; n <= n_threads; ++n) {
        struct stress_job job;
        memset(&job, 0, sizeof(job));
        job.expected_n = n;
        CHECK(work_queue_run(q, stress_worker_fn, &job, n));
        assert_job_clean(&job, n_threads);
    }

    work_queue_free(q);
    free(mem);
}

// Reproduces the P0 double-execution and premature barrier release race when
// alternating partial (n < n_threads) and full (n == n_threads) dispatches.
static void test_partial_to_full_stress_no_double_exec(void) {
    const uint32_t n_threads = 4;
    const uint32_t capacity  = 16;
    const uint32_t stack_sz  = 4096;
    void * mem = alloc_queue_mem(n_threads, capacity, stack_sz);
    htp_thread_reset();
    work_queue_t q = work_queue_init(mem, n_threads, capacity, stack_sz, NULL, NULL);
    CHECK(q != NULL);
    work_queue_wakeup(q);

    const unsigned widths[] = { 2u, 4u, 2u, 3u, 4u, 1u, 4u, 2u };
    const size_t   n_widths = sizeof(widths) / sizeof(widths[0]);

    for (uint32_t iter = 0; iter < 20000; ++iter) {
        struct stress_job job;
        memset(&job, 0, sizeof(job));
        job.expected_n  = widths[iter % n_widths];
        job.delay_id    = (job.expected_n > 1) ? (job.expected_n - 1) : 0;
        job.delay_iters = (job.expected_n == 4) ? 150 : 0;

        CHECK(work_queue_run(q, stress_worker_fn, &job, job.expected_n));
        assert_job_clean(&job, n_threads);
    }

    work_queue_free(q);
    free(mem);
}

// Verifies that running > capacity consecutive partial-width ops (leaving high-id
// workers idle across multiple ring wrap-arounds) followed by a full-width op
// causes zero data races, zero double execution, and zero missed workers.
static void test_ring_wrap_partial_burst_then_full(void) {
    const uint32_t n_threads = 8;
    const uint32_t capacity  = 16;
    const uint32_t stack_sz  = 4096;
    void * mem = alloc_queue_mem(n_threads, capacity, stack_sz);
    htp_thread_reset();
    work_queue_t q = work_queue_init(mem, n_threads, capacity, stack_sz, NULL, NULL);
    CHECK(q != NULL);
    work_queue_wakeup(q);

    for (uint32_t cycle = 0; cycle < 150; ++cycle) {
        // 4 * capacity consecutive partial ops where workers 2..7 stay idle.
        for (uint32_t k = 0; k < 64; ++k) {
            struct stress_job job;
            memset(&job, 0, sizeof(job));
            job.expected_n = 2;
            CHECK(work_queue_run(q, stress_worker_fn, &job, 2));
            assert_job_clean(&job, n_threads);
        }

        // Immediately dispatch a full-width op across all 8 threads.
        struct stress_job full_job;
        memset(&full_job, 0, sizeof(full_job));
        full_job.expected_n  = n_threads;
        full_job.delay_id    = n_threads - 1;
        full_job.delay_iters = 100;
        CHECK(work_queue_run(q, stress_worker_fn, &full_job, n_threads));
        assert_job_clean(&full_job, n_threads);
    }

    work_queue_free(q);
    free(mem);
}

struct payload_job {
    uint64_t in[HTP_MAX_NTHREADS];
    uint64_t out[HTP_MAX_NTHREADS];
    uint64_t salt;
};

static void payload_worker_fn(const htp_thread_t * th, unsigned int n, unsigned int id, void * arg) {
    (void) th;
    (void) n;
    struct payload_job * job = (struct payload_job *) arg;
    job->out[id] = job->in[id] ^ job->salt ^ ((uint64_t) id * 0x9e3779b97f4a7c15ULL);
}

// Verifies strict release-acquire happens-before on non-atomic payload buffers
// both from main -> worker (publish) and worker -> main (barrier completion).
static void test_data_visibility_happens_before(void) {
    const uint32_t n_threads = 4;
    const uint32_t capacity  = 16;
    const uint32_t stack_sz  = 4096;
    void * mem = alloc_queue_mem(n_threads, capacity, stack_sz);
    htp_thread_reset();
    work_queue_t q = work_queue_init(mem, n_threads, capacity, stack_sz, NULL, NULL);
    CHECK(q != NULL);
    work_queue_wakeup(q);

    struct payload_job job;
    for (uint32_t iter = 0; iter < 5000; ++iter) {
        const unsigned n = (iter % n_threads) + 1u;
        job.salt         = 0xa5a5a5a500000000ULL | iter;
        for (unsigned t = 0; t < n; ++t) {
            job.in[t]  = ((uint64_t) iter << 16) + t + 1u;
            job.out[t] = 0;
        }
        CHECK(work_queue_run(q, payload_worker_fn, &job, n));
        for (unsigned t = 0; t < n; ++t) {
            const uint64_t expected = job.in[t] ^ job.salt ^ ((uint64_t) t * 0x9e3779b97f4a7c15ULL);
            CHECK(job.out[t] == expected);
        }
    }

    work_queue_free(q);
    free(mem);
}

static void test_suspend_wakeup_and_free(void) {
    const uint32_t n_threads = 4;
    const uint32_t capacity  = 16;
    const uint32_t stack_sz  = 4096;
    void * mem = alloc_queue_mem(n_threads, capacity, stack_sz);
    htp_thread_reset();
    work_queue_t q = work_queue_init(mem, n_threads, capacity, stack_sz, NULL, NULL);
    CHECK(q != NULL);

    for (int round = 0; round < 5; ++round) {
        work_queue_wakeup(q);
        struct stress_job job;
        memset(&job, 0, sizeof(job));
        job.expected_n = n_threads;
        CHECK(work_queue_run(q, stress_worker_fn, &job, n_threads));
        assert_job_clean(&job, n_threads);

        work_queue_suspend(q);
        sleep_ms(2);
    }

    // Free while workers are suspended in qurt_futex_wait must wake and join cleanly.
    work_queue_free(q);
    free(mem);
}

int main(void) {
    test_invalid_args();
    test_basic_dispatch_all_widths(4);
    test_basic_dispatch_all_widths(8);
    test_partial_to_full_stress_no_double_exec();
    test_ring_wrap_partial_burst_then_full();
    test_data_visibility_happens_before();
    test_suspend_wakeup_and_free();

    printf("test-htp-work-queue: PASS\n");
    return 0;
}
