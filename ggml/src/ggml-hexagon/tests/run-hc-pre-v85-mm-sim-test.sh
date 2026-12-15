#!/usr/bin/env bash
# Hexagon simulator (v73 / v79 / v81 / v85 --timing) end-to-end parity & cycle benchmark
# compiling and running the real matmul-ops.c kernels for Part A (HC_PRE streaming + HVX M=1..4)
# and Part B (v85 >=10 MiB VTCM Stage-2: nc0 bootstrap, overlap_act_weight k>=2048, n_prefetch=32).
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-hc-pre-v85-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_compute_res.h" << 'EOF'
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
cat > "$TMP/stubs/dspqueue.h" << 'EOF'
#pragma once
typedef void * dspqueue_t;
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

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
#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_STRIDE 0xFFFFu
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
#else
#define DMA_MAX_2D_STRIDE 0x00FFFFFFu
#define DMA_MAX_2D_ROW_SIZE 0x00FFFFFFu
#endif
#define DMA_MAX_NROWS    0xFFFFu
#define DMA_MAX_SIZE_24B 0x00FFFFFFu

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

typedef struct dma_queue_s {
    dma_data ring[256];
    uint32_t head;
    uint32_t tail;
} dma_queue;
typedef dma_queue * dma_queue_t;
typedef int dma_cache_dm;
typedef int dma_cache_fa;

void sim_dma_record(size_t bytes);

static inline dma_data dma_make_data(const void * dst, dma_addr_t src) {
    dma_data d = { (dma_addr_t) (uintptr_t) dst, src };
    return d;
}
#define dma_make_data(dst, src) ((dma_data){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })

static inline bool dma_queue_empty(dma_queue * q) {
    return !q || q->head == q->tail;
}

static inline bool dma_queue_push(dma_queue * q, dma_data d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    for (size_t h = 0; h < height; ++h) {
        if (width > 0) {
            memcpy((uint8_t *) (uintptr_t) d.dst + h * dst_stride,
                   (const uint8_t *) (uintptr_t) d.src + h * src_stride,
                   width);
        }
    }
    sim_dma_record(width * height);
    if (q) {
        q->ring[q->tail & 255u] = d;
        q->tail++;
    }
    return true;
}

static inline dma_data dma_queue_pop(dma_queue * q) {
    dma_data d = { 0, 0 };
    if (q && q->head != q->tail) {
        d = q->ring[q->head & 255u];
        q->head++;
    }
    return d;
}

static inline dma_data dma_queue_pop_nowait(dma_queue * q) {
    return dma_queue_pop(q);
}

static inline void dma_queue_flush(dma_queue * q) {
    if (q) {
        q->head = q->tail;
    }
}
#endif

#ifndef HTP_THREAD_H
#define HTP_THREAD_H
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
#endif

#include "work-queue.h"

#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
typedef void (*hmx_queue_func)(const htp_thread_t * th, void *);
struct hmx_queue_desc {
    hmx_queue_func func;
    void *         data;
    atomic_uint    done;
};
struct hmx_queue_s { int dummy; };
typedef struct hmx_queue_s * hmx_queue_t;
static inline struct hmx_queue_desc hmx_queue_make_desc(hmx_queue_func func, void * data) {
    struct hmx_queue_desc d = { func, data, 0 };
    return d;
}
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d);
void hmx_queue_pop(hmx_queue_t q);
void hmx_queue_flush(hmx_queue_t q);
#endif
EOF

"$HBIN/hexagon-clang" "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -mhmx -O3 -DNDEBUG \
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
    -I "$TMP/stubs" \
    -I "$HEX_DIR/htp" \
    -I "$HEX_DIR" \
    -I "$GGML_DIR/src" \
    -I "$GGML_DIR/include" \
    "$HERE/test-hc-pre-v85-mm-sim.c" -lhexagon -lm \
    -o "$TMP/test-hc-pre-v85-mm-sim"

# 1. Fast full E2E numerical & structural parity pass (functional mode, all M/quant/VTCM cases)
"$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test-hc-pre-v85-mm-sim" -- --parity 2>&1 | tee "$TMP/sim-parity.out"
if grep -q "^FAIL" "$TMP/sim-parity.out" || ! grep -q "^PASS: test-hc-pre-v85-mm-sim" "$TMP/sim-parity.out"; then
    echo "ERROR: test-hc-pre-v85-mm-sim (--parity) failed on ${ARCH}" >&2
    exit 1
fi

# 2. Cycle-accurate timing pass (--timing on focused before/after micro-benchmarks)
"$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test-hc-pre-v85-mm-sim" -- --bench 2>&1 | tee "$TMP/sim-bench.out"
if grep -q "^FAIL" "$TMP/sim-bench.out" || ! grep -q "^PASS: test-hc-pre-v85-mm-sim" "$TMP/sim-bench.out"; then
    echo "ERROR: test-hc-pre-v85-mm-sim (--bench) failed on ${ARCH}" >&2
    exit 1
fi
