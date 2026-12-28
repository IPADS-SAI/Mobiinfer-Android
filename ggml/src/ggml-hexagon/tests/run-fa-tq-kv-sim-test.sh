#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, Hadamard+TQ4_0/TQ3_0 FA accuracy,
# HW-VTCM Pcycles benchmark, and 0-spill / 0-XQF32 ISA audit for TurboQuant KV Cache in HTP FA.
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-fa-tq-kv-sim.XXXXXX")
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
printf "#pragma once\n#include <stdint.h>\ntypedef uint32_t qurt_thread_t;\n" > "$TMP/stubs/qurt_thread.h"
printf "#pragma once\nstatic inline void qurt_futex_wake(void * a, int n) { (void)a; (void)n; }\n" > "$TMP/stubs/qurt_futex.h"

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
typedef struct dma_queue_s { dma_desc_t r[64]; uint32_t h, t; } dma_queue;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline uint32_t dma_queue_capacity(dma_queue * q) { (void)q; return 64u; }
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t ds, size_t ss, size_t w, size_t h) {
    uint8_t * dst_p = (uint8_t *) (uintptr_t) d.dst;
    const uint8_t * src_p = (const uint8_t *) (uintptr_t) d.src;
    if (dst_p && src_p && w > 0 && h > 0) {
        for (size_t row = 0; row < h; ++row) {
            memcpy(dst_p + row * ds, src_p + row * ss, w);
        }
    }
    q->r[q->t & 63u] = d;
    q->t++;
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) {
    if (q->h == q->t) return (dma_desc_t){0, 0};
    return q->r[(q->h++) & 63u];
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
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * d, unsigned int n);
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
static inline void htp_ops_context_set_status(struct htp_ops_context * o, int s) { (void)o; (void)s; }
EOF

for ARCH in $ARCHS; do
    XQF_FLAGS=()
    case "$ARCH" in
        v79|v81|v85) XQF_FLAGS=(-mllvm -enable-xqf-gen=true) ;;
    esac
    BIN="$TMP/test-fa-tq-kv-sim-$ARCH"
    "$HBIN/hexagon-clang" -m"$ARCH" -mhvx -mhvx-length=128B -mhmx -O3 -DNDEBUG \
        "${XQF_FLAGS[@]}" \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-fa-tq-kv-sim.c" -lhexagon -lm \
        -o "$BIN"

    echo "=== [$ARCH] Functional parity & Hadamard+TQ4_0/TQ3_0 FA accuracy ==="
    "$HBIN/hexagon-sim" -m"$ARCH" "$BIN" | tee "$TMP/par-$ARCH.out"
    grep -q "test-fa-tq-kv-sim: PASS" "$TMP/par-$ARCH.out"

    echo "=== [$ARCH] HW-VTCM Cycle timing (--timing --bench-only) ==="
    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$BIN" -- --bench-only | tee "$TMP/bench-$ARCH.out"
    grep -q "test-fa-tq-kv-sim: BENCH_PASS" "$TMP/bench-$ARCH.out"

    echo "=== [$ARCH] ISA / Spill / XQF32 audit ==="
    "$HBIN/hexagon-llvm-objdump" -d "$BIN" | python3 -c "
import sys, re
want = {
    'hvx_quantize_row_tq4_0_f32',
    'hvx_quantize_row_tq3_0_f32',
    'fa_hvx_dequant_tq4_0_block',
    'fa_hvx_dequant_tq3_0_block',
    'fa_hmx_interleave_k_tq4_0',
    'fa_hmx_interleave_v_tq4_0',
    'fa_hmx_interleave_k_tq3_0',
    'fa_hmx_interleave_v_tq3_0',
}
cur = None
spills = pkts = bad5082 = 0
frame = '0x0'
seen = set()
fails = 0
def flush():
    global fails
    if cur in want:
        seen.add(cur)
        print(f'  [$ARCH] {cur:28s}: pkts={pkts:4d} spills={spills:2d} frame={frame:6s} #0x5082={bad5082}')
        if spills > 0 or bad5082 > 0 or int(frame, 16) >= 0xf80:
            fails += 1
for line in sys.stdin:
    m = re.match(r'^[0-9a-f]+ <([^>]+)>:', line)
    if m:
        flush()
        cur = m.group(1)
        spills = pkts = bad5082 = 0
        frame = '0x0'
        continue
    if cur in want:
        if 'vmem(r29' in line or 'vmem(r30' in line: spills += 1
        if '#0x5082' in line: bad5082 += 1
        am = re.search(r'allocframe\(#(0x[0-9a-f]+)\)', line)
        if am and frame == '0x0': frame = am.group(1)
        if '}' in line: pkts += 1
flush()
missing = want - seen
if missing:
    print(f'  ERROR: missing functions: {sorted(missing)}')
    sys.exit(1)
if fails > 0:
    print(f'  ERROR: {fails} functions failed spill/frame/#0x5082 audit')
    sys.exit(1)
print('  [$ARCH] ISA/Spill audit: PASS')
"
done
