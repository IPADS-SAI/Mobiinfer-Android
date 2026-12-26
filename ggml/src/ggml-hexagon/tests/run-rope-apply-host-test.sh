#!/usr/bin/env bash
# Host-only full-operation unit test runner for sdcpp's HTP ROPE_APPLY
# (`ggml/src/ggml-hexagon/htp/rope-apply-ops.{h,c}`).
# No Hexagon SDK, simulator, or device is needed; only a host C compiler is used.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CC=${CC:-cc}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-rope-apply-host.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" \
        --repo-root "$REPO_ROOT" \
        --out-dir "$CACHE_DIR" \
        --format path)
fi

HTP_DIR="$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/htp"
if [[ ! -f "$HTP_DIR/rope-apply-ops.c" || ! -f "$HTP_DIR/rope-apply-ops.h" ]]; then
    echo "run-rope-apply-host-test: missing rope-apply-ops.{h,c} under $HTP_DIR" >&2
    exit 1
fi

mkdir -p "$TMP/stubs" "$TMP/sut"
cp "$HTP_DIR/rope-apply-ops.h" "$HTP_DIR/rope-apply-ops.c" "$TMP/sut/"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void) 0)
EOF

cat > "$TMP/stubs/ggml-common.h" << 'EOF'
#pragma once
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
EOF

cat > "$TMP/stubs/hex-fastdiv.h" << 'EOF'
#pragma once
#include <stdint.h>
struct fastdiv_values { uint32_t m; uint32_t s; };
static inline struct fastdiv_values init_fastdiv_values(uint32_t d) {
    struct fastdiv_values v = { d, 0 };
    return v;
}
EOF

cat > "$TMP/stubs/hex-profile.h" << 'EOF'
#pragma once
#include <stdint.h>
#define HTP_TRACE_EVT_HVX_COMP 1
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
EOF

cat > "$TMP/stubs/htp-ops.h" << 'EOF'
#pragma once
enum htp_status {
    HTP_STATUS_OK             = 1,
    HTP_STATUS_INTERNAL_ERR   = 2,
    HTP_STATUS_NO_SUPPORT     = 3,
    HTP_STATUS_INVAL_PARAMS   = 4,
    HTP_STATUS_VTCM_TOO_SMALL = 5,
};
enum htp_data_type {
    HTP_TYPE_F32 = 0,
    HTP_TYPE_F16 = 1,
};
#define HTP_OP_MAX_INPUTS      4
#define HTP_OP_MAX_PARAMS      16
#define HTP_OP_MAX_KERN_PARAMS 32
EOF

cat > "$TMP/stubs/htp-tensor.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stdint.h>
struct htp_tensor {
    uint64_t data;
    uint32_t type;
    uint32_t flags;
    uint32_t ne[4];
    uint32_t nb[4];
    uint32_t size;
};
static inline bool htp_tensor_is_extended(const struct htp_tensor * t) {
    (void) t;
    return false;
}
EOF

cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint64_t dma_addr_t;

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

typedef struct dma_queue_s {
    dma_data   ring[64];
    uint32_t   head;
    uint32_t   tail;
    uint32_t   push_count;
    uint32_t   pop_count;
    uint32_t   oob_errors;
    uintptr_t  src_lo, src_hi;
    uintptr_t  dst_lo, dst_hi;
    uintptr_t  vtcm_lo, vtcm_hi;
} dma_queue;

typedef dma_queue * dma_queue_t;

static inline void host_dma_init(dma_queue * q,
                                 const void * src, size_t src_len,
                                 const void * dst, size_t dst_len,
                                 const void * vtcm, size_t vtcm_len) {
    memset(q, 0, sizeof(*q));
    q->src_lo  = (uintptr_t) src;  q->src_hi  = q->src_lo  + src_len;
    q->dst_lo  = (uintptr_t) dst;  q->dst_hi  = q->dst_lo  + dst_len;
    q->vtcm_lo = (uintptr_t) vtcm; q->vtcm_hi = q->vtcm_lo + vtcm_len;
}

static inline bool host_dma_in_range(uintptr_t addr, size_t len, uintptr_t lo, uintptr_t hi) {
    return len == 0u || (addr >= lo && addr <= hi && len <= (hi - addr));
}

static inline dma_data dma_make_data_impl(dma_addr_t dst, dma_addr_t src) {
    dma_data d = { dst, src };
    return d;
}

#define dma_make_data(dst, src) \
    dma_make_data_impl((dma_addr_t) (uintptr_t) (dst), (dma_addr_t) (uintptr_t) (src))

static inline bool dma_queue_push(dma_queue * q, dma_data d,
                                  size_t dst_stride, size_t src_stride,
                                  size_t row_size, size_t nrows) {
    for (size_t r = 0; r < nrows; ++r) {
        const uintptr_t s_addr = (uintptr_t) d.src + r * src_stride;
        const uintptr_t d_addr = (uintptr_t) d.dst + r * dst_stride;
        const bool src_ok = host_dma_in_range(s_addr, row_size, q->src_lo, q->src_hi) ||
                            host_dma_in_range(s_addr, row_size, q->vtcm_lo, q->vtcm_hi);
        const bool dst_ok = host_dma_in_range(d_addr, row_size, q->dst_lo, q->dst_hi) ||
                            host_dma_in_range(d_addr, row_size, q->vtcm_lo, q->vtcm_hi);
        if (!src_ok || !dst_ok) {
            q->oob_errors++;
            return false;
        }
        if (row_size > 0u) {
            memcpy((void *) d_addr, (const void *) s_addr, row_size);
        }
    }
    q->ring[q->tail & 63u] = d;
    q->tail++;
    q->push_count++;
    return true;
}

static inline dma_data dma_queue_pop(dma_queue * q) {
    dma_data d = { 0, 0 };
    if (q->head != q->tail) {
        d = q->ring[q->head & 63u];
        q->head++;
        q->pop_count++;
    } else {
        q->oob_errors++;
    }
    return d;
}
EOF

cat > "$TMP/stubs/work-queue.h" << 'EOF'
#pragma once
#include <stdbool.h>
typedef void (*work_queue_func_t)(unsigned int n, unsigned int i, void *);
typedef void * work_queue_t;
static inline bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    (void) q;
    for (unsigned int ith = 0; ith < n; ++ith) {
        func(n, ith, data);
    }
    return true;
}
EOF

cat > "$TMP/stubs/htp-ctx.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "dma-queue.h"
#include "hex-fastdiv.h"
#include "hex-profile.h"
#include "htp-ops.h"
#include "work-queue.h"

#define HTP_MAX_NTHREADS 10

struct htp_context;

struct htp_ops_context {
    struct htp_context * ctx;
    int32_t              kernel_params[HTP_OP_MAX_KERN_PARAMS];
    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    const struct htp_tensor * dst;
    uint32_t             n_threads;
    struct fastdiv_values n_threads_div;
};

struct htp_context {
    dma_queue_t             dma[HTP_MAX_NTHREADS];
    struct htp_thread_trace trace[HTP_MAX_NTHREADS + 1];
    work_queue_t            work_queue;
    uint32_t                n_threads;
    struct fastdiv_values   n_threads_div;
    uint8_t *               vtcm_base;
    size_t                  vtcm_size;
};

static inline bool htp_ops_context_set_n_threads(struct htp_ops_context * octx, uint32_t n_threads) {
    if (n_threads == 0u || n_threads > octx->ctx->n_threads) {
        return false;
    }
    octx->n_threads = n_threads;
    return true;
}
EOF

cat > "$TMP/stubs/hvx-utils.h" << 'EOF'
#pragma once
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef float HVX_Vector  __attribute__((vector_size(128), may_alias, aligned(128)));
typedef float HVX_UVector __attribute__((vector_size(128), may_alias, aligned(1)));

typedef struct {
    HVX_Vector lo;
    HVX_Vector hi;
} HVX_VectorPair;

static inline void * host_check_align128(void * p) {
    if (((uintptr_t) p & 127u) != 0u) {
        fprintf(stderr, "FATAL: hvx_vmem unaligned access %p\n", p);
        exit(3);
    }
    return p;
}

#define hvx_vmem(ptr)  (*(HVX_Vector *) host_check_align128((void *) (ptr)))
#define hvx_vmemu(ptr) (*(HVX_UVector *) (ptr))

static inline HVX_Vector Q6_V_lo_W(HVX_VectorPair p) { return p.lo; }
static inline HVX_Vector Q6_V_hi_W(HVX_VectorPair p) { return p.hi; }

static inline HVX_VectorPair Q6_W_vdeal_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    assert(rt == -4);
    float lo[32], hi[32], a[32], b[32];
    memcpy(a, &vv, 128);
    memcpy(b, &vu, 128);
    for (int i = 0; i < 16; ++i) {
        lo[i]      = a[2 * i];
        hi[i]      = a[2 * i + 1];
        lo[16 + i] = b[2 * i];
        hi[16 + i] = b[2 * i + 1];
    }
    HVX_VectorPair out;
    memcpy(&out.lo, lo, 128);
    memcpy(&out.hi, hi, 128);
    return out;
}

static inline HVX_VectorPair Q6_W_vshuff_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    assert(rt == -4);
    float lo[32], hi[32], a[32], b[32];
    memcpy(a, &vv, 128);
    memcpy(b, &vu, 128);
    for (int i = 0; i < 16; ++i) {
        lo[2 * i]     = a[i];
        lo[2 * i + 1] = b[i];
        hi[2 * i]     = a[16 + i];
        hi[2 * i + 1] = b[16 + i];
    }
    HVX_VectorPair out;
    memcpy(&out.lo, lo, 128);
    memcpy(&out.hi, hi, 128);
    return out;
}

static inline float host_mul_f32(float x, float y) {
    volatile float r = x * y;
    return r;
}

static inline float host_add_f32(float x, float y) {
    volatile float r = x + y;
    return r;
}

static inline float host_sub_f32(float x, float y) {
    volatile float r = x - y;
    return r;
}

static inline HVX_Vector hvx_vec_mul_f32_f32(HVX_Vector x, HVX_Vector y) {
    float ax[32], ay[32], ao[32];
    memcpy(ax, &x, 128);
    memcpy(ay, &y, 128);
    for (int i = 0; i < 32; ++i) ao[i] = host_mul_f32(ax[i], ay[i]);
    HVX_Vector out;
    memcpy(&out, ao, 128);
    return out;
}

static inline HVX_Vector hvx_vec_add_f32_f32(HVX_Vector x, HVX_Vector y) {
    float ax[32], ay[32], ao[32];
    memcpy(ax, &x, 128);
    memcpy(ay, &y, 128);
    for (int i = 0; i < 32; ++i) ao[i] = host_add_f32(ax[i], ay[i]);
    HVX_Vector out;
    memcpy(&out, ao, 128);
    return out;
}

static inline HVX_Vector hvx_vec_sub_f32_f32(HVX_Vector x, HVX_Vector y) {
    float ax[32], ay[32], ao[32];
    memcpy(ax, &x, 128);
    memcpy(ay, &y, 128);
    for (int i = 0; i < 32; ++i) ao[i] = host_sub_f32(ax[i], ay[i]);
    HVX_Vector out;
    memcpy(&out, ao, 128);
    return out;
}

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even conversion.
static inline uint16_t host_f32_to_f16_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    const uint16_t sign = (uint16_t) ((u >> 16) & 0x8000u);
    const uint32_t exp  = (u >> 23) & 0xffu;
    const uint32_t frac = u & 0x007fffffu;
    if (exp == 0xffu) {
        if (frac == 0u) return (uint16_t) (sign | 0x7c00u);
        return (uint16_t) (sign | 0x7e00u | (uint16_t) (frac >> 13));
    }
    int32_t e = (int32_t) exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t) (sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) return sign;
        uint32_t m = (frac | 0x00800000u);
        const uint32_t shift = (uint32_t) (14 - e);
        const uint32_t half = 1u << (shift - 1u);
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (r & 1u))) {
            r++;
        }
        return (uint16_t) (sign | (uint16_t) r);
    }
    uint32_t r = frac >> 13;
    const uint32_t rem = frac & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        r++;
        if (r == 0x400u) {
            r = 0;
            e++;
            if (e >= 31) return (uint16_t) (sign | 0x7c00u);
        }
    }
    return (uint16_t) (sign | ((uint16_t) e << 10) | (uint16_t) r);
}

static inline HVX_Vector hvx_vec_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    float f0[32], f1[32];
    uint16_t h[64];
    memcpy(f0, &v0, 128);
    memcpy(f1, &v1, 128);
    for (int i = 0; i < 32; ++i) h[i]      = host_f32_to_f16_bits(f0[i]);
    for (int i = 0; i < 32; ++i) h[32 + i] = host_f32_to_f16_bits(f1[i]);
    HVX_Vector out;
    memcpy(&out, h, 128);
    return out;
}

static inline void hvx_copy_f16_f32_uu(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        float f = 0.0f;
        memcpy(&f, src + (size_t) i * sizeof(float), sizeof(float));
        const uint16_t h = host_f32_to_f16_bits(f);
        memcpy(dst + (size_t) i * sizeof(uint16_t), &h, sizeof(uint16_t));
    }
}
EOF

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-function -Wno-psabi \
    -D_ISOC11_SOURCE ${CFLAGS:-} \
    -I "$TMP/sut" \
    -I "$TMP/stubs" \
    "$HERE/test-rope-apply-host.c" \
    -lm \
    -o "$TMP/test-rope-apply-host"

"$TMP/test-rope-apply-host"
