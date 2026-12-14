#!/usr/bin/env bash
# Hexagon simulator (v73 / v79 / v81 --timing) numerical parity & pcycles benchmark
# for MoE Router 4->1 (HTP_SORT_VARIANT_MOE_ROUTER) and Lookahead TOP_K+CONCAT (HTP_SORT_VARIANT_MULTI_CONCAT).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

ARCH="${HVX_ARCH:-v81}"
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-moe-router-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF

cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0 = 0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0u; }
EOF
cat > "$TMP/stubs/qurt_memory.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/qurt_thread.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
EOF
cat > "$TMP/stubs/qurt_futex.h" << 'EOF'
#pragma once
static inline void qurt_futex_wake(void * addr, int n) { (void)addr; (void)n; }
EOF

cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#ifndef HTP_DMA_H
#define HTP_DMA_H
#include <stdint.h>
#include <string.h>
#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
    uint32_t   width;
} dma_desc_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src), 0 })
static inline void dma_queue_push(dma_queue * q, dma_desc_t d, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t height) {
    (void)q;
    if (width > 0 && height > 0) {
        if (dst_stride == width && src_stride == width) {
            memcpy((void *)(uintptr_t)d.dst, (const void *)(uintptr_t)d.src, (size_t)width * height);
        } else {
            uint8_t * dst_p = (uint8_t *)(uintptr_t)d.dst;
            const uint8_t * src_p = (const uint8_t *)(uintptr_t)d.src;
            for (uint32_t r = 0; r < height; ++r) {
                memcpy(dst_p + (size_t)r * dst_stride, src_p + (size_t)r * src_stride, width);
            }
        }
    }
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) { (void)q; dma_desc_t z = {0, 0, 0}; return z; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
static inline void dma_sync_read(dma_queue * q, void * dst, dma_addr_t src, size_t n) {
    (void)q; memcpy(dst, (const void *)(uintptr_t)src, n);
}
static inline void dma_sync_write(dma_queue * q, dma_addr_t dst, const void * src, size_t n) {
    (void)q; memcpy((void *)(uintptr_t)dst, src, n);
}
#endif
EOF

cat > "$TMP/stubs/work-queue.h" << 'EOF'
#pragma once
#include "sim-stubs.h"
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <stdint.h>
struct htp_thread_trace { int dummy; };
#define HTP_TRACE_EVT_DMA      0
#define HTP_TRACE_EVT_HVX_COMP 1
#define HTP_TRACE_EVT_FENCE    2
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)tr; (void)evt; (void)info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)tr; (void)evt; (void)info;
}
#endif

#include "dma-queue.h"

#ifndef HTP_CTX_H
#define HTP_CTX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"

struct work_queue;
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers);

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_context {
    uint8_t *               vtcm_base;
    size_t                  vtcm_size;
    uint32_t                n_hvx;
    struct fastdiv_values   n_hvx_div;
    struct htp_mdev_info    mdev;
    struct work_queue *     hvx_queue;
    dma_queue *             dma[HTP_OP_MAX_NHVX];
    struct htp_thread_trace trace[HTP_OP_MAX_NTHREADS];
};

struct htp_ops_context {
    struct htp_context *      ctx;
    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    union {
        const struct htp_tensor * dst;
        const struct htp_tensor * dsts[HTP_OP_MAX_OUTPUTS];
    };
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
    int32_t                   op_params[HTP_OP_MAX_PARAMS];
    uint32_t                  kernel_params[HTP_OP_MAX_KERN_PARAMS];
};

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n) {
    if (n == 0) return false;
    octx->n_hvx     = n;
    octx->n_hvx_div = init_fastdiv_values(n);
    return true;
}

int op_softmax(struct htp_ops_context * octx);
void htp_hvx_fast_softmax_f32(const uint8_t * src, uint8_t * dst, int num_elems);

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#endif
EOF

cat > "$TMP/softmax_tu.c" << 'EOF'
#include <stdio.h>
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "sim-stubs.h"
#define HTP_WORK_QUEUE_H
#include "softmax-ops.c"
EOF

"$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O2 -flto -DNDEBUG \
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
    -I "$TMP/stubs" \
    -I "$HEX_DIR/htp" \
    -I "$HEX_DIR" \
    -I "$GGML_DIR/src" \
    -I "$GGML_DIR/include" \
    "$HERE/test-moe-router-sim.c" "$TMP/softmax_tu.c" -lhexagon -lm \
    -o "$TMP/test-moe-router-sim"

"$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test-moe-router-sim" 2>&1 | tee "$TMP/sim.out"
if grep -q "^FAIL" "$TMP/sim.out" || ! grep -q "^PASS: test-moe-router-sim" "$TMP/sim.out"; then
    echo "ERROR: test-moe-router-sim failed on ${ARCH}" >&2
    exit 1
fi
