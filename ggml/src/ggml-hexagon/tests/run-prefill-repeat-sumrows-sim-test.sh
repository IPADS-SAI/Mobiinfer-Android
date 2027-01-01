#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85 --timing) bit-exact parity
# and cycle benchmark for HVX+DMA op_repeat & op_sum_rows(ne00==4) prefill kernels.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

TEST_FLAGS=()
SIM_FLAGS=(--timing)
if [ "${1:-}" = "--dspark-winner" ]; then
    TEST_FLAGS+=(-DDSPARK_WINNER_ONLY)
    SIM_FLAGS=()
    shift
fi
ARCHS="${*:-${HVX_ARCH:-v81}}"
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-prefill-rep-sum-sim.XXXXXX")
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
cat > "$TMP/stubs/work-queue.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/hmx-queue.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/htp-thread.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/htp-trace.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/htp-ctx.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#pragma once
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#ifndef HTP_TRACE_H
#define HTP_TRACE_H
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
typedef uint64_t dma_addr_t;
#define DMA_MAX_NROWS 0xFFFFu
#define DMA_MAX_SIZE_24B 0x00FFFFFFu
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
#define DMA_MAX_2D_STRIDE   0xFFFFu
#else
#define DMA_MAX_2D_ROW_SIZE 0x00FFFFFFu
#define DMA_MAX_2D_STRIDE   0x00FFFFFFu
#endif
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;
typedef struct dma_queue_s {
    dma_data ring[64];
    uint32_t head;
    uint32_t tail;
} dma_queue;
#define dma_make_data(dst, src) ((dma_data){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline uint32_t dma_queue_capacity(dma_queue * q) { (void)q; return 64u; }
static inline uint32_t dma_queue_depth(dma_queue * q) { return q ? (q->tail - q->head) : 0u; }
static inline void sim_dma_copy(uint8_t * dst, const uint8_t * src, size_t n) {
    size_t i = 0;
    for (; i + 128u <= n; i += 128u) {
        *(HVX_UVector *) (dst + i) = *(const HVX_UVector *) (src + i);
    }
    if (i < n) {
        memcpy(dst + i, src + i, n - i);
    }
}
static inline bool dma_queue_push(dma_queue * q, dma_data d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    if (q && (q->tail - q->head) >= 64u) {
        return false;
    }
    // Enforce Hexagon HW DMA constraint: 2D transfers with height > 1 require strides >= width.
    assert(height <= 1u || (src_stride >= width && dst_stride >= width));
    for (size_t h = 0; h < height; ++h) {
        if (width > 0) {
            sim_dma_copy((uint8_t *)(uintptr_t)d.dst + h * dst_stride,
                         (const uint8_t *)(uintptr_t)d.src + h * src_stride, width);
        }
    }
    if (q) {
        q->ring[q->tail & 63u] = d;
        q->tail++;
    }
    return true;
}
static inline dma_data dma_queue_pop(dma_queue * q) {
    dma_data d = { 0, 0 };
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

typedef void * hmx_queue_t;
typedef void (*hmx_queue_func_t)(const htp_thread_t * th, void * data);
typedef struct {
    hmx_queue_func_t func;
    void *           data;
} hmx_queue_desc_t;
static inline hmx_queue_desc_t hmx_queue_make_desc(hmx_queue_func_t fn, void * data) {
    hmx_queue_desc_t d = { fn, data };
    return d;
}
void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d);
void hmx_queue_pop(hmx_queue_t q);

struct htp_mdev_info {
    uint32_t              idx;
    uint32_t              count;
    struct fastdiv_values count_div;
};

struct htp_context {
    uint8_t *             vtcm_base;
    size_t                vtcm_size;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info  mdev;
    struct work_queue *   hvx_queue;
    hmx_queue_t           hmx_queue;
    dma_queue *           dma[8];
};

struct htp_ops_context {
    struct htp_context *      ctx;
    uint32_t                  op;
    uint32_t                  flags;
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    const struct htp_tensor * dst;
    const struct htp_tensor * dsts[HTP_OP_MAX_OUTPUTS];
    int32_t                   op_params[16];
    uint8_t                   kernel_params[128];
};

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0u || n_hvx > octx->ctx->n_hvx) {
        return false;
    }
    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = init_fastdiv_values(n_hvx);
    return true;
}
#endif
EOF

for ARCH in $ARCHS; do
    echo "=== Building & running prefill repeat/sum_rows sim test on $ARCH ==="
    BIN="$TMP/test-prefill-repeat-sumrows-sim-$ARCH"
    XQF_FLAGS=()
    if [ "$ARCH" != v73 ] && [ "$ARCH" != v75 ]; then
        XQF_FLAGS+=(-mllvm -enable-xqf-gen=true)
    fi
    "$HBIN/hexagon-clang" "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -O2 -DNDEBUG "${XQF_FLAGS[@]}" "${TEST_FLAGS[@]}" \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-prefill-repeat-sumrows-sim.c" -lhexagon -lm \
        -o "$BIN"
    SIM_OUTPUT=$("$HBIN/hexagon-sim" "-m${ARCH}" "${SIM_FLAGS[@]}" "$BIN")
    echo "$SIM_OUTPUT"
    [[ "$SIM_OUTPUT" == *"ALL PASS (0 failures)"* ]]
done
