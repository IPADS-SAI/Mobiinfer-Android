#!/usr/bin/env bash
# Hexagon simulator (v73 / v79 / v81) numerical parity & cycle benchmark for
# Qwen4 6-row HTP optimizations (ssm-conv.c, dsv4-hc-ops.c, unary-ops.c).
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-6row-opt-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_mem.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_ps.h" << 'EOF'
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
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_STRIDE 0xFFFFu
#else
#define DMA_MAX_2D_STRIDE 0x00FFFFFFu
#endif
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_desc_t;
typedef struct dma_queue_s {
    dma_desc_t ring[64];
    uint32_t   head;
    uint32_t   tail;
    uint32_t   push_count;
} dma_queue;
uint64_t sim_dma_begin(dma_queue * q);
void     sim_dma_end(uint64_t t0);
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    uint64_t t0 = sim_dma_begin(q);
    for (size_t h = 0; h < height; ++h) {
        if (width > 0) {
            memcpy((uint8_t *)(uintptr_t)d.dst + h * dst_stride,
                   (const uint8_t *)(uintptr_t)d.src + h * src_stride,
                   width);
        }
    }
    if (q) {
        q->ring[q->tail & 63u] = d;
        q->tail++;
    }
    sim_dma_end(t0);
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) {
    dma_desc_t d = { 0, 0 };
    if (q && q->head != q->tail) {
        d = q->ring[q->head & 63u];
        q->head++;
    }
    return d;
}
static inline void dma_queue_flush(dma_queue * q) {
    if (q) {
        q->head = q->tail;
    }
}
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

struct htp_spad {
    const struct htp_tensor * src;
    uint8_t *                 data;
    uint32_t                  stride;
    uint32_t                  size;
    uint32_t                  size_per_hvx;
};

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_context {
    uint8_t *             vtcm_base;
    size_t                vtcm_size;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info  mdev;
    struct work_queue *   hvx_queue;
    dma_queue *           dma[10];
};

struct htp_ops_context {
    struct htp_context *      ctx;
    uint32_t                  op;
    int32_t                   op_params[16];
    int32_t                   kernel_params[32];
    const struct htp_tensor * src[10];
    union {
        struct htp_tensor *   dst;
        struct htp_tensor *   dsts[4];
    };
    struct htp_spad           src0_spad;
    struct htp_spad           src1_spad;
    struct htp_spad           dst_spad;
    uint32_t                  flags;
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
};

static inline bool htp_ops_context_set_n_hvx_div(struct htp_ops_context * octx, uint32_t n_hvx, struct fastdiv_values n_hvx_div) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) return false;
    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = n_hvx_div;
    return true;
}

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

CFLAGS=(
    "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -DNDEBUG
    -Wall -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare
    -include "$TMP/stubs/sim-stubs.h"
    -I"$TMP/stubs"
    -I"$HEX_DIR/htp"
    -I"$GGML_DIR/src"
    -I"$GGML_DIR/include"
)

"$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/ssm-conv.c"     -o "$TMP/ssm-conv.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/dsv4-hc-ops.c"  -o "$TMP/dsv4-hc-ops.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/unary-ops.c"    -o "$TMP/unary-ops.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-htp-6row-opt-sim.c" -o "$TMP/test.o"
"$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 \
    "$TMP/ssm-conv.o" "$TMP/dsv4-hc-ops.o" "$TMP/unary-ops.o" "$TMP/test.o" \
    -lhexagon -lm -o "$TMP/test-htp-6row-opt-sim"

"$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test-htp-6row-opt-sim" 2>&1 | tee "$TMP/sim.out"
if grep -q '^FAIL \[' "$TMP/sim.out" || ! grep -q '^PASS: test-htp-6row-opt-sim$' "$TMP/sim.out"; then
    echo "ERROR: hexagon-sim ($ARCH) test failed" >&2
    exit 1
fi
