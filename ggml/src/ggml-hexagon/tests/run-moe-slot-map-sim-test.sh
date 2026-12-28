#!/usr/bin/env bash
# Hexagon v81 simulator (hexagon-sim -mv81) verification for:
#   1. op_get_rows() scalar I32 L1/L2 fast-path (ggml/src/ggml-hexagon/htp/get-rows-ops.c)
#   2. Stage-2 htp_moe_map_slots_i16() contract (ggml/src/ggml-hexagon/htp/htp-moe-slot-map.h)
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-moe-slot-map-sim.XXXXXX")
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
#include <stdio.h>
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <stdint.h>
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)tr; (void)evt; (void)info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)tr; (void)evt; (void)info;
}
#endif

#ifndef HTP_DMA_H
#define HTP_DMA_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t dma_addr_t;
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_desc_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t height) {
    (void)q;
    for (uint32_t h = 0; h < height; ++h) {
        memcpy((uint8_t *)(uintptr_t)d.dst + h * dst_stride,
               (const uint8_t *)(uintptr_t)d.src + h * src_stride,
               width);
    }
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) { (void)q; return (dma_desc_t){ 0, 0 }; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
#endif

#ifndef HTP_CTX_H
#define HTP_CTX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-fastdiv.h"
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
    uint8_t *            vtcm_base;
    size_t               vtcm_size;
    uint32_t             n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info mdev;
    struct work_queue *  hvx_queue;
    dma_queue *          dma[10];
    void *               ddr_spad_base;
    size_t               ddr_spad_size;
};

struct htp_ops_context {
    struct htp_context *      ctx;
    const struct htp_tensor * src[10];
    union {
        struct htp_tensor *   dsts[4];
        struct htp_tensor *   dst;
    };
    int32_t  op_params[16];
    int32_t  kernel_params[32];
    uint32_t flags;
    uint32_t op;
    uint32_t n_hvx;
    struct fastdiv_values n_hvx_div;
};

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) return false;
    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = init_fastdiv_values(n_hvx);
    return true;
}
#endif

#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#endif
EOF

"$HBIN/hexagon-clang" \
    -mv81 -mhvx -mhvx-length=128B -O2 -Wall \
    -include "$TMP/stubs/sim-stubs.h" \
    -I"$TMP/stubs" \
    -I"$HEX_DIR/htp" \
    -I"$GGML_DIR/src" \
    -I"$GGML_DIR/include" \
    "$HEX_DIR/htp/get-rows-ops.c" \
    "$HERE/test-moe-slot-map-sim.c" \
    -lm -o "$TMP/test-moe-slot-map-sim"

SIM_OUT=$("$HBIN/hexagon-sim" -mv81 "$TMP/test-moe-slot-map-sim" 2>&1)
printf '%s\n' "$SIM_OUT"
if printf '%s\n' "$SIM_OUT" | grep -q '^FAIL \[' || ! printf '%s\n' "$SIM_OUT" | grep -q '^PASS: test-moe-slot-map-sim$'; then
    echo "ERROR: hexagon-sim test failed" >&2
    exit 1
fi
