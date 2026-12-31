#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, timing, and ISA/spill
# audit for hvx_div_f16, htp_hvx_fast_softmax_f32, mrope_cache_init, and sum_rows_ne4.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"
ARCH="${HVX_ARCH:-v81}"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-hvx-div-sm-rope-sum.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF

cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
#include <stdint.h>
static inline uint64_t HAP_perf_get_qtimer_count(void) { return 0; }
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
enum {
    QURT_PMUCNT0 = 0, QURT_PMUCNT1 = 1, QURT_PMUCNT2 = 2, QURT_PMUCNT3 = 3,
    QURT_PMUCNT4 = 4, QURT_PMUCNT5 = 5, QURT_PMUCNT6 = 6, QURT_PMUCNT7 = 7
};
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
#include "sim-stubs.h"
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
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
#include <stdint.h>
#include <string.h>
typedef uint64_t dma_addr_t;
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_desc_t;
typedef struct dma_queue_s {
    dma_desc_t ring[32];
    uint32_t   head;
    uint32_t   tail;
} dma_queue;
#define DMA_MAX_2D_STRIDE   0xFFFFu
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
#define DMA_MAX_NROWS       0xFFFFu
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline void dma_queue_push(dma_queue * q, dma_desc_t d, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t height) {
    q->ring[q->tail++ & 31u] = d;
    if (width == 0 || height == 0) return;
    uint8_t * dst_p = (uint8_t *)(uintptr_t)d.dst;
    const uint8_t * src_p = (const uint8_t *)(uintptr_t)d.src;
    for (uint32_t r = 0; r < height; ++r) {
        memcpy(dst_p + (size_t)r * dst_stride, src_p + (size_t)r * src_stride, width);
    }
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) {
    return q->ring[q->head++ & 31u];
}
static inline dma_desc_t dma_queue_pop_nowait(dma_queue * q) {
    return q->ring[q->head++ & 31u];
}
static inline uint32_t dma_queue_depth(const dma_queue * q) {
    return q->tail - q->head;
}
static inline void dma_queue_flush(dma_queue * q) {
    q->head = q->tail;
}
#endif

#ifndef HTP_CTX_H
#define HTP_CTX_H
#ifndef HTP_THREAD_H
#define HTP_THREAD_H
#endif
#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-fastdiv.h"
#include "htp-tensor.h"

struct work_queue;
typedef struct work_queue * work_queue_t;
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers);

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_spad {
    uint8_t * data;
    size_t    size;
    size_t    size_per_hvx;
    const struct htp_tensor * src;
};

struct htp_context {
    uint8_t *             vtcm_base;
    size_t                vtcm_size;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info  mdev;
    work_queue_t          hvx_queue;
    dma_queue *           dma[4];
};

struct htp_ops_context {
    struct htp_context *      ctx;
    int32_t                   op;
    uint32_t                  flags;
    const struct htp_tensor * src[10];
    const struct htp_tensor * dst;
    const struct htp_tensor * dsts[4];
    uint32_t                  n_dsts;
    int32_t                   op_params[16];
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
    uint32_t                  kernel_params[32];
    struct htp_spad           src0_spad;
    struct htp_spad           src1_spad;
    struct htp_spad           dst_spad;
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
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#endif
EOF

XQF_FLAGS=()
case "$ARCH" in
    v79|v81|v85) XQF_FLAGS=(-mllvm -enable-xqf-gen=true) ;;
esac

CFLAGS=(
    "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -DNDEBUG
    "${XQF_FLAGS[@]}"
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare
    -I "$TMP/stubs"
    -I "$HEX_DIR/htp"
    -I "$HEX_DIR"
    -I "$GGML_DIR/src"
    -I "$GGML_DIR/include"
)

"$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-hvx-div-softmax-rope-sum-sim.c" -o "$TMP/main.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -DTEST_ROPE_TU -c "$HERE/test-hvx-div-softmax-rope-sum-sim.c" -o "$TMP/rope.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -DTEST_SUM_TU  -c "$HERE/test-hvx-div-softmax-rope-sum-sim.c" -o "$TMP/sum.o"
"$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 \
    "$TMP/main.o" "$TMP/rope.o" "$TMP/sum.o" -lhexagon -lm -o "$TMP/test-hvx-div-sm-rope-sum"

echo "=== [$ARCH] Functional parity ==="
"$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test-hvx-div-sm-rope-sum" | tee "$TMP/parity.out"
grep -q "test-hvx-div-softmax-rope-sum-sim: PASS" "$TMP/parity.out"

echo "=== [$ARCH] Cycle timing (--timing --bench-only) ==="
"$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test-hvx-div-sm-rope-sum" -- --bench-only | tee "$TMP/bench.out"
grep -q "test-hvx-div-softmax-rope-sum-sim: BENCH_PASS" "$TMP/bench.out"

echo "=== [$ARCH] ISA / Spill audit ==="
ARCH="$ARCH" BIN="$TMP/test-hvx-div-sm-rope-sum" OBJDUMP="$HBIN/hexagon-llvm-objdump" python3 - << 'PY'
import os, re, subprocess, sys

arch = os.environ["ARCH"]
out = subprocess.check_output([os.environ["OBJDUMP"], "-d", os.environ["BIN"]], text=True, errors="ignore")
funcs = {}
cur = None
pkts = spills = bad_5082 = frame = 0
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
    if m:
        if cur is not None:
            funcs[cur] = (pkts, spills, bad_5082, frame)
        cur = m.group(1)
        pkts = spills = bad_5082 = frame = 0
        continue
    if cur is None:
        continue
    if "{" in line:
        pkts += 1
    if "vmem(r29+" in line or "vmem(r30+" in line or "vmem(r29-" in line or "vmem(r30-" in line:
        spills += 1
    if "#0x5082" in line:
        bad_5082 += 1
    fm = re.search(r"allocframe\(#(0x[0-9a-f]+)\)", line)
    if fm:
        frame = max(frame, int(fm.group(1), 16))
if cur is not None:
    funcs[cur] = (pkts, spills, bad_5082, frame)

TARGETS = [
    ("hvx_div_f16_aaa", 0, 0x400),
    ("hvx_div_f16_uuu", 0, 0x400),
    ("htp_hvx_fast_softmax_f32", 0, 0x400),
    ("mrope_cache_init", 1, 0x400),
    ("mrope_cache_init_ex", 1, 0x400),
    ("rope_cache_init", 0, 0x400),
    ("rope_cache_hvx_32", 0, 0x400),
    ("rope_yarn_scale_hvx_32", 0, 0x400),
    ("sum_rows_ne4_block_hvx", 0, 0x400),
]

err = 0
for name, max_spills, max_frame in TARGETS:
    if name not in funcs:
        print(f"FAIL [{arch}] missing symbol: {name}")
        err += 1
        continue
    p, s, b, fr = funcs[name]
    print(f"  [{arch}] {name:28s}: pkts={p:4d} spills={s:2d} (max={max_spills}) frame=0x{fr:04x} #0x5082={b}")
    if p == 0 or b != 0 or s > max_spills or fr >= max_frame:
        print(f"FAIL [{arch}] {name} failed audit!")
        err += 1

if err:
    sys.exit(1)
print(f"AUDIT PASS [{arch}] ({len(TARGETS)} symbols)")
PY
