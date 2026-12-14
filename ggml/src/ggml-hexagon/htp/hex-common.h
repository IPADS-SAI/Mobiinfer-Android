#ifndef HEX_COMMON_H
#define HEX_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif

#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

#ifndef HEX_L2_LINE_SIZE
#define HEX_L2_LINE_SIZE 128
#endif

// Hardware L1D/L2 cache line size operated on by dccleaninva/dccleana/dcinva
// across Hexagon compute architectures (v68-v85). HEX_L2_LINE_SIZE (128) is
// retained for wider alignment and false-sharing avoidance, whereas cache
// maintenance loops must step by HEX_DCACHE_LINE_SIZE (64) so odd 64-byte
// cache lines are never skipped.
#ifndef HEX_DCACHE_LINE_SIZE
#define HEX_DCACHE_LINE_SIZE 64
#endif

// Compute the HEX_DCACHE_LINE_SIZE-aligned start address and line count
// covering [addr, addr + size) in 32-bit DSP VA space without uint32 wraparound.
static inline void hex_dcache_line_range(uint32_t addr, uint32_t size, uint32_t * start_out, uint32_t * n_lines_out) {
    if (size == 0) {
        *start_out   = 0;
        *n_lines_out = 0;
        return;
    }
    const uint32_t mask   = (uint32_t) (HEX_DCACHE_LINE_SIZE - 1u);
    const uint32_t s      = addr & ~mask;
    const uint32_t last   = addr + (size - 1u);
    const uint32_t e_line = last & ~mask;
    *start_out   = s;
    *n_lines_out = ((e_line - s) / HEX_DCACHE_LINE_SIZE) + 1u;
}

static inline uint32_t hex_ceil_pow2(uint32_t x) {
    if (x <= 1) { return 1; }
    int p = 2;
    x--;
    while (x >>= 1) { p <<= 1; }
    return p;
}

static inline size_t hmx_ceil_div(size_t num, size_t den) {
    return (num + den - 1) / den;
}

static inline int32_t hex_is_aligned(const void * addr, uint32_t align) {
    return ((size_t) addr & (align - 1)) == 0;
}

static inline size_t hex_align_up(size_t v, size_t align) {
    return hmx_ceil_div(v, align) * align;
}

static inline size_t hex_align_down(size_t v, size_t align) {
    return (v / align) * align;
}

static inline int32_t hex_is_one_chunk(void * addr, uint32_t n, uint32_t chunk_size) {
    uint32_t left_off  = (size_t) addr & (chunk_size - 1);
    uint32_t right_off = left_off + n;
    return right_off <= chunk_size;
}

static inline uint32_t hex_round_up(uint32_t n, uint32_t m) {
    return m * ((n + m - 1) / m);
}

static inline size_t hex_smin(size_t a, size_t b) {
    return a < b ? a : b;
}

static inline size_t hex_smax(size_t a, size_t b) {
    return a > b ? a : b;
}

static inline void hex_swap_ptr(void ** p1, void ** p2) {
    void * t = *p1;
    *p1      = *p2;
    *p2      = t;
}

static inline bool hex_mul_overflow(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return true;
    *out = a * b;
    return false;
}

static inline bool hex_add_overflow(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return true;
    *out = a + b;
    return false;
}

static inline uint32_t hex_gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0) {
        uint32_t t = b;
        b = a % b;
        a = t;
    }
    return a;
}

#endif // HEX_COMMON_H
