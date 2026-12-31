#include "work-queue.h"
#include "hex-utils.h"

#include <qurt.h>
#include <qurt_hvx.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HAP_farf.h"

#define LOWEST_USABLE_QURT_PRIO (254)

// internal structure kept in thread-local storage per instance of work queue
typedef struct {
    htp_thread_t th;
    work_queue_t queue;
    atomic_uint  seqn; // per-worker dispatch counter (incremented only when id < n)
} worker_context_t;

struct work_queue_task_s {
    work_queue_func_t func;
    void *            data;
    unsigned int      n_threads;
    atomic_uint       barrier;
};

// internal structure kept in thread-local storage per instance of work queue
struct work_queue_s {
    struct work_queue_task_s task; // single synchronous active task

    qurt_thread_t      thread[HTP_MAX_NTHREADS];   // thread ID's of the workers
    worker_context_t   context[HTP_MAX_NTHREADS];  // worker contexts (0 = main, 1..n_workers = workers)
    void *             stack[HTP_MAX_NTHREADS];    // thread stack pointers
    unsigned int       n_threads;                  // total threads (workers + main)
    unsigned int       n_workers;                  // number of active threads (just workers)

    atomic_uint        active;                     // workers are polling/active
    atomic_bool        killed;                     // threads need to exit
    bool               external_mem;               // memory owned externally
};

static void work_queue_thread(void * context) {
    worker_context_t * me = (worker_context_t *) context;
    work_queue_t       q  = me->queue;
    unsigned int       id = (unsigned int) (me - q->context);

    FARF(HIGH, "work-queue: thread %u (tid %u) started", id, me->th.tid);

    unsigned int prev_seqn = 0;

    while (!atomic_load_explicit(&q->killed, memory_order_acquire)) {
        unsigned int seqn = atomic_load_explicit(&me->seqn, memory_order_acquire);
        if (seqn == prev_seqn) {
            if (atomic_load_explicit(&q->active, memory_order_acquire)) {
                hex_pause();
            } else {
                qurt_hvx_unlock();
                qurt_futex_wait(&q->active, 0);
            }
            continue;
        }

        prev_seqn = seqn;

        struct work_queue_task_s * task = &q->task;
        task->func(&me->th, task->n_threads, id, task->data);

        atomic_fetch_sub_explicit(&task->barrier, 1, memory_order_release);
    }

    FARF(HIGH, "work-queue: thread %u (tid %u) stopped", id, me->th.tid);
}

bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    if (n <= 1) {
        func(&q->context[0].th, n, 0, data);
        return true;
    }

    if (n > q->n_threads) {
        FARF(ERROR, "work-queue: invalid number of jobs %u for n-threads %u", n, q->n_threads);
        return false;
    }

    struct work_queue_task_s * task = &q->task;
    task->func      = func;
    task->data      = data;
    task->n_threads = n;
    atomic_store_explicit(&task->barrier, n, memory_order_relaxed);

    // Publish exclusively to the (n - 1) participating workers (already awake and polling).
    // Idle workers (id >= n) never observe this dispatch or touch `task`, preventing
    // double-execution, premature barrier release, and ring-slot reuse races.
    for (unsigned int i = 1; i < n; i++) {
        unsigned int next_seqn = atomic_load_explicit(&q->context[i].seqn, memory_order_relaxed) + 1;
        atomic_store_explicit(&q->context[i].seqn, next_seqn, memory_order_release);
    }

    // main thread runs job #0
    func(&q->context[0].th, n, 0, data);

    atomic_fetch_sub_explicit(&task->barrier, 1, memory_order_release);

    while (atomic_load_explicit(&task->barrier, memory_order_relaxed) > 0) {
        hex_pause();
    }

    // Establish release-acquire synchronization with all participating workers' barrier decrements.
    (void) atomic_load_explicit(&task->barrier, memory_order_acquire);

    return true;
}

size_t work_queue_sizeof(uint32_t n_threads, uint32_t capacity, uint32_t stack_size) {
    (void) capacity;
    uint32_t n_workers = n_threads > 1 ? n_threads - 1 : 0;
    size_t size_stacks = stack_size * n_workers;
    size_t size_q = hex_align_up(sizeof(struct work_queue_s), HEX_L2_LINE_SIZE);
    return size_stacks + size_q;
}

size_t work_queue_alignof(void) {
    return 4096;
}

work_queue_t work_queue_init(void * ptr, uint32_t n_threads, uint32_t capacity, uint32_t stack_size, dma_queue_t * dma, struct htp_thread_trace * trace) {
    (void) capacity;
    if (n_threads == 0 || n_threads > HTP_MAX_NTHREADS) {
        FARF(ERROR, "work-queue: invalid n-threads %u (max %u)", n_threads, HTP_MAX_NTHREADS);
        return NULL;
    }

    uint32_t n_workers = n_threads > 1 ? n_threads - 1 : 0;
    unsigned char * mem_blob = (unsigned char *) ptr;

    work_queue_t q = (work_queue_t) (mem_blob + stack_size * n_workers);
    memset(q, 0, sizeof(struct work_queue_s));

    q->n_threads = n_threads;
    q->n_workers = n_workers;
    q->external_mem = true;

    for (unsigned int i = 0; i < n_threads; i++) {
        htp_thread_init(&q->context[i].th, dma, trace);
        q->context[i].queue = q;
        atomic_init(&q->context[i].seqn, 0);
    }

    for (unsigned int i = 0; i < n_workers; i++) {
        q->stack[i]  = mem_blob; mem_blob += stack_size;
        q->thread[i] = 0;
    }

    atomic_init(&q->active, 0);
    atomic_init(&q->killed, false);
    atomic_init(&q->task.barrier, 0);
    q->task.func      = NULL;
    q->task.data      = NULL;
    q->task.n_threads = 0;

    // launch the workers
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);

    for (unsigned int i = 0; i < n_workers; i++) {
        qurt_thread_attr_set_stack_addr(&attr, q->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, stack_size);

        char thread_name[32];
        snprintf(thread_name, sizeof(thread_name), "work-queue:%u", i + 1);
        qurt_thread_attr_set_name(&attr, thread_name);

        // set up priority - by default, match the creating thread's prio
        int prio = qurt_thread_get_priority(qurt_thread_get_id());
        if (prio < 1) {
            prio = 1;
        }
        if (prio > LOWEST_USABLE_QURT_PRIO) {
            prio = LOWEST_USABLE_QURT_PRIO;
        }

        qurt_thread_attr_set_priority(&attr, prio);

        int err = qurt_thread_create(&q->thread[i], &attr, work_queue_thread, (void *) &q->context[i + 1]);
        if (err) {
            FARF(ERROR, "Could not launch worker threads!");
            work_queue_free(q);
            return NULL;
        }
    }

    return q;
}

void work_queue_free(work_queue_t q) {
    if (!q) { return; }

    atomic_store_explicit(&q->killed, 1, memory_order_release);
    atomic_store_explicit(&q->active, 1, memory_order_release);
    qurt_futex_wake(&q->active, q->n_workers);

    for (unsigned int i = 0; i < q->n_workers; i++) {
        if (q->thread[i]) {
            int status;
            (void) qurt_thread_join(q->thread[i], &status);
        }
    }
}

void work_queue_wakeup(work_queue_t q) {
    if (!atomic_load_explicit(&q->active, memory_order_relaxed)) {
        atomic_store_explicit(&q->active, 1, memory_order_release);
        qurt_futex_wake(&q->active, q->n_workers);
    }
}

void work_queue_suspend(work_queue_t q) {
    atomic_store_explicit(&q->active, 0, memory_order_release);
}
