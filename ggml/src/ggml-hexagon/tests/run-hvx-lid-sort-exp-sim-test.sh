#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, timing, and ISA/spill audit for:
#   - hvx_exp_f32_aligned / hvx_exp_f32_unaligned (hvx-exp.h)
#   - bitonic_sort_generic_hvx / bitonic_sort_256_hvx / bitonic_sort_vtcm_desc (argsort-ops.c)
#   - lid_compute_row / lid_compute_row2 / lid_prep_splat_step (lightning-indexer-ops.c)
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-hvx-lid-sort-exp-sim.XXXXXX")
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
#include <stddef.h>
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
#define DMA_MAX_2D_STRIDE 0xFFFFu
#define DMA_MAX_NROWS     0xFFFFu
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t a, size_t b, size_t c, size_t h) { (void)q;(void)d;(void)a;(void)b;(void)c;(void)h; return true; }
static inline dma_desc_t dma_queue_pop(dma_queue * q) { (void)q; return (dma_desc_t){0,0}; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
static inline void dma_sync_read(dma_queue * q, void * dst, dma_addr_t src, size_t n) { (void)q; memcpy(dst, (const void *)(uintptr_t)src, n); }
static inline void dma_sync_write(dma_queue * q, dma_addr_t dst, const void * src, size_t n) { (void)q; memcpy((void *)(uintptr_t)dst, src, n); }
#endif

typedef struct { dma_queue * dma_q; struct htp_thread_trace * trace; } htp_thread_t;
struct hmx_queue;
typedef struct hmx_queue * hmx_queue_t;
typedef void (*hmx_queue_func_t)(const htp_thread_t * th, void * data);
typedef struct { hmx_queue_func_t func; void * data; } hmx_queue_desc_t;
static inline hmx_queue_desc_t hmx_queue_make_desc(hmx_queue_func_t fn, void * d) { return (hmx_queue_desc_t){ fn, d }; }
static inline void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void)q; (void)d; }
static inline void hmx_queue_pop(hmx_queue_t q) { (void)q; }
static inline void hmx_queue_flush(hmx_queue_t q) { (void)q; }

#ifndef HTP_CTX_H
#define HTP_CTX_H
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
struct work_queue;
typedef struct work_queue * work_queue_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int n, unsigned int i, void * data);
static inline void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n) { (void)q;(void)fn;(void)data;(void)n; }
struct htp_mdev_info { uint32_t idx; uint32_t count; struct fastdiv_values count_div; };
struct htp_spad { uint8_t * data; size_t stride; size_t size; size_t size_per_thread; };
struct htp_context {
    uint8_t * vtcm_base; size_t vtcm_size; uint32_t n_hvx;
    struct fastdiv_values n_hvx_div; struct htp_mdev_info mdev; work_queue_t hvx_queue;
    hmx_queue_t hmx_queue;
    dma_queue * dma[8]; struct htp_thread_trace trace[8];
};
struct htp_ops_context {
    struct htp_context * ctx;
    int32_t op;
    uint32_t flags;
    int32_t op_params[16];
    uint32_t kernel_params[32];
    const struct htp_tensor * src[10];
    union { struct htp_tensor * dst; struct htp_tensor * dsts[4]; };
    uint32_t n_dsts;
    uint32_t n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_spad src0_spad;
    struct htp_spad src1_spad;
    struct htp_spad dst_spad;
};
static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n) {
    if (n == 0) return false;
    octx->n_hvx = n;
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
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-unused-variable -Wno-unused-but-set-variable
    -I "$TMP/stubs"
    -I "$HEX_DIR/htp"
    -I "$HEX_DIR"
    -I "$GGML_DIR/src"
    -I "$GGML_DIR/include"
)

"$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-hvx-lid-sort-exp-sim.c" -o "$TMP/main.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -DTEST_ARGSORT_DRIVER -c "$HERE/test-hvx-lid-sort-exp-sim.c" -o "$TMP/argsort.o"
"$HBIN/hexagon-clang" "${CFLAGS[@]}" -DTEST_LID_DRIVER -c "$HERE/test-hvx-lid-sort-exp-sim.c" -o "$TMP/lid.o"
"$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 \
    "$TMP/main.o" "$TMP/argsort.o" "$TMP/lid.o" -lhexagon -lm -o "$TMP/test-hvx-lid-sort-exp-sim"

echo "=== [$ARCH] Functional parity ==="
"$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test-hvx-lid-sort-exp-sim" | tee "$TMP/parity.out"
grep -q "test-hvx-lid-sort-exp-sim: PASS" "$TMP/parity.out"

echo "=== [$ARCH] Cycle timing (--timing --bench-only) ==="
"$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test-hvx-lid-sort-exp-sim" -- --bench-only | tee "$TMP/bench.out"
grep -q "test-hvx-lid-sort-exp-sim: BENCH_PASS" "$TMP/bench.out"

echo "=== [$ARCH] ISA / Spill audit ==="
OBJDUMP="$HBIN/hexagon-llvm-objdump"
ARCH="$ARCH" BIN="$TMP/test-hvx-lid-sort-exp-sim" OBJDUMP="$OBJDUMP" python3 - << 'PY'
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
    am = re.search(r"allocframe\(#(0x[0-9a-f]+)\)", line)
    if am:
        frame = max(frame, int(am.group(1), 16))
    if "vmem(r29" in line or "vmemu(r29" in line or "vmem(r30" in line or "vmemu(r30" in line:
        spills += 1
    if "#0x5082" in line:
        bad_5082 += 1
if cur is not None:
    funcs[cur] = (pkts, spills, bad_5082, frame)

TARGETS = {
    "hvx_exp_f32_aligned":      (4, 0x0f7f),
    "hvx_exp_f32_unaligned":    (8, 0x0f7f),
    "bitonic_sort_generic_hvx": (0, 0x0f7f),
    "bitonic_sort_256_hvx":     (0, 0x0f7f),
    "bitonic_sort_vtcm_desc":   (0, 0x0f7f),
    "lid_prep_splat_step":      (0, 0x0f7f),
    "lid_compute_row":          (0, 0x0f7f),
    "lid_compute_row2":         (0, 0x0f7f),
}

err = 0
for name, (max_spills, max_frame) in TARGETS.items():
    if name not in funcs:
        print(f"FAIL [{arch}] missing symbol: {name}")
        err += 1
        continue
    p, s, b, fr = funcs[name]
    print(f"  [{arch}] {name:28s}: pkts={p:4d} spills={s:2d} (max={max_spills}) frame=0x{fr:04x} #0x5082={b}")
    if p == 0 or b != 0 or s > max_spills or fr > max_frame:
        print(f"FAIL [{arch}] {name} failed audit!")
        err += 1

if err:
    sys.exit(1)
print(f"AUDIT PASS [{arch}] ({len(TARGETS)} symbols)")
PY
