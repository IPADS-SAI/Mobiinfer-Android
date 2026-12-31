#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v75 / v79 / v81 / v85) parity, NaN/sentinel guard,
# HVX spill/mix audit, and compute_bicubic_chunk pcycle benchmark for upscale-ops.c.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v75 v79 v81 v85}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-upscale-bicubic-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0; }
EOF

for h in qurt_memory.h qurt_thread.h HAP_perf.h HAP_compute_res.h dspqueue.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
echo "typedef void * dspqueue_t;" >> "$TMP/stubs/dspqueue.h"
cat > "$TMP/stubs/qurt_futex.h" << 'EOF'
#pragma once
#include <stdint.h>
static inline int qurt_futex_wake(void * addr, int n) { (void) addr; (void) n; return 0; }
EOF
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"

cat > "$TMP/stubs/hmx-queue.h" << 'EOF'
#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
typedef void * hmx_queue_t;
#endif
EOF

cat > "$TMP/stubs/htp-trace.h" << 'EOF'
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <stdint.h>
#include <hexagon_sim_timer.h>
struct htp_thread_trace { uint32_t dummy; };
static uint64_t g_sim_comp_cycles = 0;
static uint64_t g_sim_comp_start  = 0;
static inline void htp_trace_event_start(struct htp_thread_trace * tr, uint16_t id, uint16_t info) {
    (void) tr;
    (void) info;
    if (id == 20u) {
        g_sim_comp_start = hexagon_sim_read_pcycles();
    }
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, uint16_t id, uint16_t info) {
    (void) tr;
    (void) info;
    if (id == 20u) {
        g_sim_comp_cycles += hexagon_sim_read_pcycles() - g_sim_comp_start;
    }
}
#endif
EOF

cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#ifndef HTP_DMA_H
#define HTP_DMA_H
#include <stdint.h>
#include <string.h>
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef dma_queue * dma_queue_t;
typedef struct { int dummy; } dma_cache_dm;
typedef struct { int dummy; } dma_cache_fa;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
typedef uint32_t dma_addr_t;
#else
typedef uint64_t dma_addr_t;
#endif
typedef struct { void * dst; const void * src; } dma_data_t;
static inline dma_data_t dma_make_data_impl(uintptr_t dst, uintptr_t src) {
    dma_data_t d = { (void *) dst, (const void *) src };
    return d;
}
#define dma_make_data(d, s) dma_make_data_impl((uintptr_t) (d), (uintptr_t) (s))
static inline void dma_queue_push(
    dma_queue * q, dma_data_t data, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t nrows
) {
    (void) q;
    uint8_t * dst = (uint8_t *) data.dst;
    const uint8_t * src = (const uint8_t *) data.src;
    for (uint32_t r = 0; r < nrows; ++r) {
        memcpy(dst + (size_t) r * dst_stride, src + (size_t) r * src_stride, width);
    }
}
static inline void dma_queue_pop(dma_queue * q) { (void) q; }
static inline void dma_queue_flush(dma_queue * q) { (void) q; }
#endif
EOF

cat > "$TMP/stubs/work-queue.h" << 'EOF'
#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#include "dma-queue.h"
#include "htp-trace.h"
typedef void * work_queue_t;
typedef struct {
    struct htp_thread_trace * trace;
    dma_queue * dma_q;
} htp_thread_t;
typedef void (*work_fn_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
static inline void work_queue_run(work_queue_t q, work_fn_t fn, void * data, unsigned int nth) {
    (void) q;
    static struct htp_thread_trace tr;
    static dma_queue dq;
    htp_thread_t th = { &tr, &dq };
    for (unsigned int ith = 0; ith < nth; ++ith) {
        fn(&th, nth, ith, data);
    }
}
#endif
EOF

for ARCH in $ARCHS; do
    ELF="$TMP/test-upscale-bicubic-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx -mllvm -enable-xqf-gen=true)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-upscale-bicubic-sim.c" -lhexagon -lm -o "$ELF"

    echo "================ Upscale Bicubic HVX Audit & Sim ($ARCH) ================"
    d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols=compute_bicubic_chunk "$ELF" || true)
    spills=$(echo "$d" | grep -c "vmem(r29" || true)
    pkts=$(echo "$d" | grep -c "}" || true)
    mix=$(echo "$d" | grep -Ec "vadd\([^)]*\.qf32[^)]*\.sf|vmpy\([^)]*\.qf16" || true)
    alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
    printf "  %-24s: spills=%3d | pkts=%3d | mix=%2d | %s\n" "compute_bicubic_chunk" "$spills" "$pkts" "$mix" "$alloc"

    if [ "$pkts" -le 0 ]; then
        echo "FAIL: compute_bicubic_chunk disassembly empty on $ARCH" >&2
        exit 1
    fi
    if [ "$spills" -ne 0 ]; then
        echo "FAIL: compute_bicubic_chunk has $spills HVX stack spills on $ARCH" >&2
        exit 1
    fi
    if [ "$mix" -ne 0 ]; then
        echo "FAIL: compute_bicubic_chunk has $mix mixed-precision hazards on $ARCH" >&2
        exit 1
    fi

    SIM_OUT=$("$HBIN/hexagon-sim" -m"$ARCH" "$ELF")
    echo "$SIM_OUT"
    if ! echo "$SIM_OUT" | grep -Eq "ALL [0-9]+ bicubic upscale cases PASSED"; then
        echo "FAIL: simulator parity test did not report PASSED on $ARCH" >&2
        exit 1
    fi

    BENCH_OUT=$("$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF" -- --bench)
    echo "$BENCH_OUT"
    if ! echo "$BENCH_OUT" | grep -Eq "PASS: bench complete on $ARCH"; then
        echo "FAIL: simulator timing bench did not complete on $ARCH" >&2
        exit 1
    fi
done
