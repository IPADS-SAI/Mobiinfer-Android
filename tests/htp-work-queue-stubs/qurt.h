#ifndef HTP_WQ_TEST_QURT_H
#define HTP_WQ_TEST_QURT_H

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef pthread_t qurt_thread_t;
typedef struct {
    int dummy;
} qurt_thread_attr_t;

static inline void qurt_thread_attr_init(qurt_thread_attr_t * a) { a->dummy = 0; }
static inline void qurt_thread_attr_set_stack_addr(qurt_thread_attr_t * a, void * p) { (void) a; (void) p; }
static inline void qurt_thread_attr_set_stack_size(qurt_thread_attr_t * a, size_t s) { (void) a; (void) s; }
static inline void qurt_thread_attr_set_name(qurt_thread_attr_t * a, const char * n) { (void) a; (void) n; }
static inline void qurt_thread_attr_set_priority(qurt_thread_attr_t * a, int p) { (void) a; (void) p; }
static inline int  qurt_thread_get_id(void) { return 0; }
static inline int  qurt_thread_get_priority(int id) { (void) id; return 100; }

struct qurt_test_trampoline {
    void (*fn)(void *);
    void * arg;
};

static void * qurt_test_trampoline_entry(void * p) {
    struct qurt_test_trampoline * t = (struct qurt_test_trampoline *) p;
    void (*fn)(void *) = t->fn;
    void * arg = t->arg;
    free(t);
    fn(arg);
    return NULL;
}

static inline int qurt_thread_create(qurt_thread_t * tid, qurt_thread_attr_t * a, void (*fn)(void *), void * arg) {
    (void) a;
    struct qurt_test_trampoline * t = (struct qurt_test_trampoline *) malloc(sizeof(*t));
    if (!t) {
        return -1;
    }
    t->fn  = fn;
    t->arg = arg;
    int rc = pthread_create(tid, NULL, qurt_test_trampoline_entry, t);
    if (rc != 0) {
        free(t);
    }
    return rc;
}

static inline int qurt_thread_join(qurt_thread_t tid, int * status) {
    if (status) {
        *status = 0;
    }
    return pthread_join(tid, NULL);
}

static pthread_mutex_t g_wq_test_futex_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_wq_test_futex_cv  = PTHREAD_COND_INITIALIZER;

static inline int qurt_futex_wait(atomic_uint * addr, uint32_t expected) {
    pthread_mutex_lock(&g_wq_test_futex_mtx);
    while (atomic_load_explicit(addr, memory_order_acquire) == expected) {
        pthread_cond_wait(&g_wq_test_futex_cv, &g_wq_test_futex_mtx);
    }
    pthread_mutex_unlock(&g_wq_test_futex_mtx);
    return 0;
}

static inline int qurt_futex_wake(atomic_uint * addr, uint32_t n) {
    (void) addr;
    (void) n;
    pthread_mutex_lock(&g_wq_test_futex_mtx);
    pthread_cond_broadcast(&g_wq_test_futex_cv);
    pthread_mutex_unlock(&g_wq_test_futex_mtx);
    return 0;
}

#endif // HTP_WQ_TEST_QURT_H
