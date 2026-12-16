#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) bit-exact parity & cycle test for
# HVX TOP_K mask-tree + 16-bit search optimizations in argsort-ops.c.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

ARCHS="${*:-${HVX_ARCH:-v81}}"
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-topk-hvx-opt-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

for h in HAP_perf.h HAP_mem.h HAP_ps.h qurt_memory.h work-queue.h hmx-queue.h htp-thread.h htp-dma.h htp-trace.h htp-ctx.h dma-queue.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"
cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0u; }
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
#pragma once
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) { (void)tr; (void)evt; (void)info; }
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) { (void)tr; (void)evt; (void)info; }
static inline void htp_hvx_fast_softmax_f32(const uint8_t * src, uint8_t * dst, int n) { (void)src; (void)dst; (void)n; }
#endif
#define HTP_THREAD_H
#define HTP_WORK_QUEUE_H
#define HMX_QUEUE_H
#ifndef HTP_DMA_H
#define HTP_DMA_H
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst; dma_addr_t src; } dma_desc_t;
typedef struct dma_queue_s { int dummy; } dma_queue;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t a, size_t b, size_t c, size_t h) { (void)q;(void)d;(void)a;(void)b;(void)c;(void)h; return true; }
static inline dma_desc_t dma_queue_pop(dma_queue * q) { (void)q; return (dma_desc_t){0,0}; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
static inline void dma_sync_read(dma_queue * q, void * dst, dma_addr_t src, size_t n) { (void)q; memcpy(dst, (const void *)(uintptr_t)src, n); }
static inline void dma_sync_write(dma_queue * q, dma_addr_t dst, const void * src, size_t n) { (void)q; memcpy((void *)(uintptr_t)dst, src, n); }
#endif
#ifndef HTP_CTX_H
#define HTP_CTX_H
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
typedef struct { dma_queue * dma_q; struct htp_thread_trace * trace; } htp_thread_t;
struct work_queue;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int n, unsigned int i, void * data);
static inline void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n) { (void)q;(void)fn;(void)data;(void)n; }
struct htp_mdev_info { uint32_t idx; uint32_t count; struct fastdiv_values count_div; };
struct htp_spad { uint8_t * data; size_t stride; size_t size; size_t size_per_thread; };
struct htp_context {
    uint8_t * vtcm_base; size_t vtcm_size; uint32_t n_hvx;
    struct fastdiv_values n_hvx_div; struct htp_mdev_info mdev; struct work_queue * hvx_queue;
    dma_queue * dma[8]; struct htp_thread_trace trace[8];
};
struct htp_ops_context {
    struct htp_context * ctx;
    int32_t op_params[16];
    int32_t kernel_params[32];
    const struct htp_tensor * src[10];
    union { struct htp_tensor * dst; struct htp_tensor * dsts[4]; };
    struct htp_spad src0_spad;
    struct htp_spad src1_spad;
    struct htp_spad dst_spad;
    uint32_t flags;
    uint32_t n_hvx;
    struct fastdiv_values n_hvx_div;
};
static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) return false;
    octx->n_hvx = n_hvx;
    octx->n_hvx_div = init_fastdiv_values(n_hvx);
    return true;
}
#endif
EOF

for ARCH in $ARCHS; do
    ELF="$TMP/test-topk-hvx-opt-$ARCH"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B \
        -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-topk-hvx-opt-sim.c" -lhexagon -lm -o "$ELF"

    echo "=== TOP_K Stack & Spill Audit ($ARCH) ==="
    for sym in top_k_f32_to_key_u32_buf top_k_hvx_threshold_keys_desc top_k_hvx_threshold_desc; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        vext=$(echo "$d" | grep -c "vextract" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "  %-32s: spills=%3d | vextract=%2d | %s\n" "$sym" "$spills" "$vext" "$alloc"
    done

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
done
