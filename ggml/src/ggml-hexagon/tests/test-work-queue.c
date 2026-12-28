// Execute the DSP work queue on a host with pthreads as the worker runtime.
// Pause the third worker between observing a sequence and taking its
// queue snapshot. Only the second dispatch includes that worker.
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// The queue uses its production dispatch loop with host threads and no HVX or DMA.
#define HTP_THREAD_H
#define HEX_UTILS_H
#define HTP_MAX_NTHREADS 8
#define HEX_L2_LINE_SIZE 64
#define FARF(...)        ((void) 0)
typedef void * dma_queue_t;
struct htp_thread_trace;

typedef struct {
    unsigned tid;
} htp_thread_t;

typedef unsigned  qurt_thread_attr_t;
typedef pthread_t qurt_thread_t;

typedef struct {
    void (*fn)(void *);
    void * arg;
} launch;

static _Thread_local unsigned worker;
static unsigned               next_tid;

static void htp_thread_init(htp_thread_t * t, dma_queue_t * d, struct htp_thread_trace * trace) {
    (void) d;
    (void) trace;
    t->tid = next_tid++;
}

static void * start(void * p) {
    launch l = *(launch *) p;
    free(p);
    worker = ((htp_thread_t *) l.arg)->tid;
    l.fn(l.arg);
    return NULL;
}

static int qurt_thread_create(pthread_t * th, qurt_thread_attr_t * attr, void (*fn)(void *), void * arg) {
    (void) attr;
    launch * l = malloc(sizeof(*l));
    l->arg     = arg;
    l->fn      = fn;
    return pthread_create(th, NULL, start, l);
}

#define qurt_thread_join(thread, s)          ((void) (s), pthread_join((thread), NULL))
#define qurt_thread_attr_init(attr)          (*(attr) = 0)
#define qurt_thread_attr_set_stack_addr(...) ((void) 0)
#define qurt_thread_attr_set_stack_size(...) ((void) 0)
#define qurt_thread_attr_set_name(...)       ((void) 0)
#define qurt_thread_attr_set_priority(...)   ((void) 0)
#define qurt_thread_get_priority(...)        80
#define qurt_hvx_unlock()                    ((void) 0)
#define qurt_futex_wake(...)                 ((void) 0)
#define qurt_futex_wait(...)                 sched_yield()
#define hex_ceil_pow2(x)                     (x)
#define hex_align_up(n, a)                   (((n) + (a) -1) & ~((a) -1))
#define hex_pause()                          sched_yield()
static _Atomic(atomic_uint *) watched;
static atomic_uint            parked, second_started;

static void delay_us(long n) {
    const struct timespec t = { .tv_sec = 0, .tv_nsec = 1000 * n };
    nanosleep(&t, NULL);
}

static unsigned load_uint(atomic_uint * ptr, memory_order order) {
    if (worker == 2 && ptr == atomic_load_explicit(&watched, memory_order_relaxed) && !atomic_exchange(&parked, 1)) {
        // First dispatch excludes worker 2. Advance to a wider job while
        // that worker still holds the old publication sequence.
        for (int i = 0; i < 100 && !atomic_load(&second_started); i++) {
            delay_us(1000);
        }
    }
    return atomic_load_explicit(ptr, order);
}

static bool load_bool(atomic_bool * ptr, memory_order order) {
    return atomic_load_explicit(ptr, order);
}

// Keep the production queue free of test hooks. Inject the delay only on
// the first idx_read load by worker 2.
#undef atomic_load_explicit
#define atomic_load_explicit(ptr, order) \
    _Generic((ptr), atomic_uint *: load_uint, atomic_bool *: load_bool)((ptr), (order))
#include "../htp/work-queue.c"

typedef struct {
    unsigned    n;
    atomic_uint calls[HTP_MAX_NTHREADS];
    bool        scheduled;
} Counts;

static void run(const htp_thread_t * th, unsigned n, unsigned i, void * v) {
    Counts * x = v;
    assert(th->tid == i && n == x->n && i < n);
    if (atomic_fetch_add(&x->calls[i], 1)) {
        fprintf(stderr, "DUPLICATE dispatch id=%u n=%u\n", i, n);
        _Exit(41);
    }
    if (x->scheduled && n == 2) {
        while (!atomic_load(&parked)) {
            sched_yield();
        }
    }
    if (x->scheduled && n == 3 && i == 0) {
        atomic_store(&second_started, 1);
        delay_us(12000);
    }
}

int main(void) {
    size_t bytes = work_queue_sizeof(3, 16, 4096);
    void * buf   = NULL;
    assert(!posix_memalign(&buf, work_queue_alignof(), bytes));
    work_queue_t q = work_queue_init(buf, 3, 16, 4096, NULL, NULL);
    assert(q);
    atomic_store(&watched, &q->idx_read);
    work_queue_wakeup(q);
    // Start with the forced 2->3 transition. Then wrap the ring many
    // times and include the synchronous one-thread fast path.
    static const unsigned widths[] = { 2, 3, 1, 3, 2, 1, 2, 2 };
    for (unsigned r = 0; r < 16384; r++) {
        const unsigned n = widths[r % (sizeof(widths) / sizeof(widths[0]))];
        Counts         x = { .n = n, .scheduled = r < 2 };
        assert(work_queue_run(q, run, &x, n));
        for (unsigned i = 0; i < 3; i++) {
            assert(atomic_load(&x.calls[i]) == (i < n));
        }
    }
    work_queue_suspend(q);
    work_queue_free(q);
    free(buf);
    puts("PASS work queue, 16384 mixed-width dispatches");
}
