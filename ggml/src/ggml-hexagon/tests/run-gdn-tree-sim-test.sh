#!/usr/bin/env bash
# Hexagon v81 simulator (hexagon-sim -mv81) parity test for
# op_gated_delta_net() tree-verify mode (HTP_GDN_FLAG_TREE_VERIFY).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-gdn-tree-sim.XXXXXX")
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

#ifndef HTP_DMA_H
#define HTP_DMA_H
#include <stdint.h>
#include <string.h>
typedef uint64_t dma_addr_t;
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_desc_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline void dma_queue_push(dma_queue * q, dma_desc_t d, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t height) {
    (void)q;
    if (width == 0 || height == 0) {
        return;
    }
    uint8_t * dst_p = (uint8_t *)(uintptr_t)d.dst;
    const uint8_t * src_p = (const uint8_t *)(uintptr_t)d.src;
    for (uint32_t r = 0; r < height; ++r) {
        memcpy(dst_p + (size_t)r * dst_stride, src_p + (size_t)r * src_stride, width);
    }
}
static inline void dma_queue_pop(dma_queue * q) { (void)q; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
#endif

#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
#include <stdint.h>
typedef struct hmx_queue_s { int dummy; } hmx_queue;
typedef hmx_queue * hmx_queue_t;
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*hmx_job_fn_t)(const htp_thread_t * th, void * arg);
typedef struct { hmx_job_fn_t fn; void * arg; } hmx_desc_t;
static inline hmx_desc_t hmx_queue_make_desc(hmx_job_fn_t fn, void * arg) {
    return (hmx_desc_t){ fn, arg };
}
static inline void hmx_queue_push(hmx_queue_t q, hmx_desc_t d) {
    (void)q; (void)d;
}
static inline void hmx_queue_pop(hmx_queue_t q) { (void)q; }
static inline void hmx_queue_flush(hmx_queue_t q) { (void)q; }
#endif

#ifndef HTP_CTX_H
#define HTP_CTX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-fastdiv.h"
#include "htp-tensor.h"

struct work_queue;
typedef struct work_queue * work_queue_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers);

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_context {
    uint8_t *            vtcm_base;
    size_t               vtcm_size;
    uint32_t             n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info mdev;
    work_queue_t         hvx_queue;
    hmx_queue_t          hmx_queue;
    dma_queue *          dma[4];
};

struct htp_ops_context {
    struct htp_context *      ctx;
    const struct htp_tensor * src[10];
    const struct htp_tensor * dst;
    const struct htp_tensor * dsts[4];
    int32_t                   op_params[16];
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
    uint32_t                  kernel_params[32];
};

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n) {
    if (n == 0) return false;
    octx->n_hvx     = n;
    octx->n_hvx_div = init_fastdiv_values(n);
    return true;
}

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#endif
EOF

"$HBIN/hexagon-clang" -mv81 -mhvx -mhvx-length=128B -O3 -DNDEBUG \
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
    -I "$TMP/stubs" \
    -I "$HEX_DIR/htp" \
    -I "$HEX_DIR" \
    -I "$GGML_DIR/src" \
    -I "$GGML_DIR/include" \
    "$HERE/test-gdn-tree-sim.c" -lhexagon -lm \
    -o "$TMP/test-gdn-tree-sim"

"$HBIN/hexagon-sim" -mv81 "$TMP/test-gdn-tree-sim" | tee "$TMP/sim.out"
grep -q "test-gdn-tree-sim: PASS" "$TMP/sim.out"
