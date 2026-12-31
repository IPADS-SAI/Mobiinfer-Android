#ifndef HEX_UTILS_H
#define HEX_UTILS_H

#include <sched.h>
#include <stddef.h>
#include <stdint.h>

#define HTP_MAX_NTHREADS 8
#define HEX_L2_LINE_SIZE 64

static inline uint32_t hex_ceil_pow2(uint32_t x) {
    if (x <= 1) {
        return 1;
    }
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1;
}

static inline size_t hex_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static inline void hex_pause(void) {
    sched_yield();
}

#endif // HEX_UTILS_H
