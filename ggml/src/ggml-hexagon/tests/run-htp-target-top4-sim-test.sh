#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81) numerical parity, HVX spill audit,
# and cycle benchmark for Qwen4 Target HTP 6-row top-4 optimizations (C1, C2, C3, C4, C5, C7, C8).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

ARCHS="${1:-${HVX_ARCH:-v81}}"
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-target-top4-sim.XXXXXX")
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
cat > "$TMP/stubs/htp-thread.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/htp-dma.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/htp-trace.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/htp-ctx.h" << 'EOF'
#pragma once
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#pragma once
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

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
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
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
        q->push_count++;
    }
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
#define HTP_WORK_QUEUE_H
#define HTP_THREAD_H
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
extern uint32_t sim_wq_calls;
static inline void sim_reset_counters(void) { sim_wq_calls = 0; }
static inline void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n) {
    (void)q;
    sim_wq_calls++;
    dma_queue dq = {0};
    struct htp_thread_trace tr = {0};
    htp_thread_t th = { &dq, &tr };
    for (unsigned int i = 0; i < n; ++i) {
        fn(&th, n, i, data);
    }
}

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
    void *                ddr_spad_base;
    size_t                ddr_spad_size;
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

#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
typedef struct hmx_queue_s { int dummy; } hmx_queue;
#endif
EOF

for ARCH in $ARCHS; do
    echo "================ Testing Target Top-4 on Hexagon $ARCH ================"
    CFLAGS=(
        -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx
        -mllvm -enable-xqf-gen=true -fvectorize -O2 -DNDEBUG
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare
        -include "$TMP/stubs/sim-stubs.h"
        -I "$TMP/stubs"
        -I "$HEX_DIR/htp"
        -I "$HEX_DIR"
        -I "$GGML_DIR/src"
        -I "$GGML_DIR/include"
    )
    ELF="$TMP/test-htp-target-top4-sim-$ARCH"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/get-rows-ops.c" -o "$TMP/get-rows-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/unary-ops.c"    -o "$TMP/unary-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-htp-target-top4-sim.c" -o "$TMP/test-$ARCH.o"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx -O2 \
        "$TMP/get-rows-$ARCH.o" "$TMP/unary-$ARCH.o" "$TMP/test-$ARCH.o" \
        -lhexagon -lm -o "$ELF"

    for sym in dequantize_q2_k_sb_tiles rms_glu_128_f32_rows rms_glu_128_calc_scales_f32 rms_sigglu_128_apply_rows_f32 hvx_swiglu_f32_vec hvx_sigglu_f32_vec; do
        spills=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF" | grep -c "vmem(r29" || true)
        loop_spills=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF" | awk "/loop0/,/endloop0/" | grep -c "vmem(r29" || true)
        printf "  [%-3s] %-30s: spills=%2d (loop0=%d)\n" "$ARCH" "$sym" "$spills" "$loop_spills"
    done

    SIM_ARGS=("-m$ARCH")
    if [ "$ARCH" = "v81" ]; then
        SIM_ARGS+=("--timing")
    fi
    "$HBIN/hexagon-sim" "${SIM_ARGS[@]}" "$ELF" 2>&1 | tee "$TMP/sim-$ARCH.out"
    if grep -q '^FAIL \[' "$TMP/sim-$ARCH.out" || ! grep -q '^PASS: test-htp-target-top4-sim ' "$TMP/sim-$ARCH.out"; then
        echo "ERROR: hexagon-sim ($ARCH) test failed" >&2
        exit 1
    fi
done
