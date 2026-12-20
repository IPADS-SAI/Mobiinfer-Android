#!/usr/bin/env bash
# Hexagon simulator 0-ULP parity & cycle benchmark for HMX FlashAttention softmax optimizations.
# Usage: ./run-fa-hmx-softmax-sim-test.sh [v73 v79 v81 v85]   (default: v81)
set -euo pipefail

ARCHS="${*:-${HVX_ARCH:-v81}}"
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-fa-hmx-sfm-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

for h in HAP_perf.h HAP_mem.h HAP_ps.h HAP_compute_res.h qurt_memory.h \
         work-queue.h hmx-queue.h htp-thread.h htp-dma.h htp-trace.h htp-ctx.h dma-queue.h; do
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
static inline void qurt_futex_wake(void * a, int n) { (void)a; (void)n; }
EOF
cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#define HTP_TRACE_H
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) { (void)tr; (void)evt; (void)info; }
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) { (void)tr; (void)evt; (void)info; }
#define HTP_THREAD_H
#define HTP_WORK_QUEUE_H
#define HMX_QUEUE_H
#define HTP_DMA_H
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst; dma_addr_t src; } dma_desc_t;
typedef struct dma_queue_s { dma_desc_t r[256]; uint32_t h, t; } dma_queue;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline uint32_t dma_queue_capacity(dma_queue * q) { (void)q; return 256u; }
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t ds, size_t ss, size_t w, size_t h) {
    if (d.dst && d.src && w > 0 && h > 0) {
        uint8_t * dp = (uint8_t *)(uintptr_t)d.dst;
        const uint8_t * sp = (const uint8_t *)(uintptr_t)d.src;
        for (size_t row = 0; row < h; ++row) {
            memcpy(dp + row * ds, sp + row * ss, w);
        }
    }
    q->r[q->t & 255u] = d;
    q->t++;
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) {
    if (q->h == q->t) return (dma_desc_t){0, 0};
    dma_desc_t d = q->r[q->h & 255u];
    q->h++;
    return d;
}
static inline void dma_queue_flush(dma_queue * q) { q->h = q->t; }
#define HTP_CTX_H
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
typedef struct { dma_queue * dma_q; struct htp_thread_trace * trace; } htp_thread_t;
typedef struct work_queue * work_queue_t;
typedef struct hmx_queue * hmx_queue_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int n, unsigned int i, void * data);
typedef void (*hmx_queue_func_t)(const htp_thread_t * th, void * data);
typedef struct { hmx_queue_func_t fn; void * data; } hmx_queue_desc_t;
static inline hmx_queue_desc_t hmx_queue_make_desc(hmx_queue_func_t fn, void * d) { return (hmx_queue_desc_t){fn, d}; }
static inline void work_queue_run(work_queue_t q, work_queue_func_t fn, void * d, unsigned int n) { (void)q; (void)fn; (void)d; (void)n; }
static inline void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void)q; (void)d; }
static inline void hmx_queue_pop(hmx_queue_t q) { (void)q; }
typedef struct { uint8_t * base; size_t slot; uint32_t sz; uint32_t idx; } dma_cache_fa;
typedef struct { uint8_t * base; size_t slot; uint32_t sz; } dma_cache_dm;
static inline void dma_cache_fa_init(dma_cache_fa * c, uint8_t * b, size_t s, uint32_t n) { c->base = b; c->slot = s; c->sz = n; c->idx = 0; }
static inline void dma_cache_fa_push(dma_queue * q, dma_cache_fa * c, dma_addr_t src, size_t ds, size_t ss, size_t w, size_t h) { (void)q; (void)c; (void)src; (void)ds; (void)ss; (void)w; (void)h; }
static inline void dma_cache_dm_init(dma_cache_dm * c, uint8_t * b, size_t s, uint32_t n) { c->base = b; c->slot = s; c->sz = n; }
static inline void dma_cache_dm_push(dma_queue * q, dma_cache_dm * c, uint32_t k, dma_addr_t src, size_t ds, size_t ss, size_t w, size_t h) { (void)q; (void)c; (void)k; (void)src; (void)ds; (void)ss; (void)w; (void)h; }
struct htp_mdev_info { uint32_t idx; uint32_t count; struct fastdiv_values count_div; };
struct htp_spad { uint8_t * data; size_t stride; size_t size; size_t size_per_thread; };
struct htp_context {
    uint8_t * vtcm_base; size_t vtcm_size; uint32_t n_hvx; bool hmx_enabled;
    uint8_t * ddr_spad_base; size_t ddr_spad_size;
    struct fastdiv_values n_hvx_div; struct htp_mdev_info mdev; work_queue_t hvx_queue; hmx_queue_t hmx_queue;
    dma_queue * dma[8]; struct htp_thread_trace trace[8];
};
struct htp_ops_context {
    struct htp_context * ctx; int32_t op_params[16]; int32_t kernel_params[32];
    const struct htp_tensor * src[10]; struct htp_tensor * dst;
    struct htp_spad src0_spad, src1_spad, dst_spad; uint32_t flags, n_hvx; struct fastdiv_values n_hvx_div;
    dma_cache_fa dma_cache_fa[2]; dma_cache_dm dma_cache_dm[8];
};
static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * o, uint32_t n) { o->n_hvx = n; return true; }
EOF

for ARCH in $ARCHS; do
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-undefined-optimized \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-fa-hmx-softmax-sim.c" -lhexagon -lm \
        -o "$TMP/test-fa-hmx-softmax-sim-$ARCH"

    # Static disassembly check: verify 0 raw qf16 #0x5082 constants in all FA softmax helpers
    for sym in fa_classify_mask_rows fa_sfm_exp_rowsum_dense fa_sfm_exp_rowsum_sparse fa_sfm_update_ml_and_d fa_softmax_fast_masked fa_softmax_fast_nomask; do
        vq=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$TMP/test-fa-hmx-softmax-sim-$ARCH" | grep -c "#0x5082\b" || true)
        if [ "$vq" -gt 0 ]; then
            echo "ERROR: $sym emitted $vq raw qf16 #0x5082 loads on $ARCH" >&2
            exit 1
        fi
    done

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$TMP/test-fa-hmx-softmax-sim-$ARCH" | tee "$TMP/sim-$ARCH.out"
    grep -q "test-fa-hmx-softmax-sim (arch=$ARCH): PASS" "$TMP/sim-$ARCH.out"
done
