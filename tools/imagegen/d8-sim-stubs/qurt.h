#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0 = 0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0u; }
static inline int qurt_futex_wake(void * addr, int n) { (void) addr; (void) n; return 0; }
static inline int qurt_futex_wait(void * addr, unsigned int val) { (void) addr; (void) val; return 0; }
