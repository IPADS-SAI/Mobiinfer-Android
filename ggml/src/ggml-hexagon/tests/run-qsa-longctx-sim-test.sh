#!/usr/bin/env bash
# Numerical checks, bounds checks and --timing benchmarks for Qwen4 QSA kernels.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'USAGE'
Usage: bash run-qsa-longctx-sim-test.sh [v73 v75 v79 v81 v85 ...]
The default architecture is HVX_ARCH or v81. Requires Hexagon tools and xargs -P.

QSA_JOBS  Maximum concurrent builds or simulators across all architectures.
          Defaults to the available CPU count, capped at 8. Set 1 for serial runs.
QSA_MODE  all (default), parity (numerics and bounds) or bench (simulator timing).
QSA_PART  all (default), core (indexer, mean pool, expand/add) or bulk4 (row gather).

Example: QSA_MODE=parity QSA_PART=bulk4 bash run-qsa-longctx-sim-test.sh v79 v81
For pcycle comparisons, use the same binary and test grouping on both sides.
USAGE
    exit 0
fi

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

# Accept both a single space-separated list and individual arguments.
arch_list="${*:-${HVX_ARCH:-v81}}"
read -r -a ARCHS <<< "${arch_list//$'\n'/ }"
JOBS=${QSA_JOBS:-}
if [[ -z $JOBS ]]; then
    JOBS=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
    if (( JOBS > 8 )); then JOBS=8; fi
fi
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || { echo "QSA_JOBS must be positive" >&2; exit 2; }
case "${QSA_MODE:-all}" in
    all) MODES=(parity bench) ;;
    parity|bench) MODES=("$QSA_MODE") ;;
    *) echo "QSA_MODE must be all, parity or bench" >&2; exit 2 ;;
esac
case "${QSA_PART:-all}" in
    all) PARTS=(core bulk4) ;;
    core|bulk4) PARTS=("$QSA_PART") ;;
    *) echo "QSA_PART must be all, core or bulk4" >&2; exit 2 ;;
esac
seen=" "
for arch in "${ARCHS[@]}"; do
    if [[ ! $arch =~ ^v[0-9]+$ || $seen == *" $arch "* ]]; then
        echo "Invalid or duplicate architecture: $arch" >&2
        exit 2
    fi
    seen+="$arch "
done
[[ $seen != " " ]] || { echo "No architecture selected" >&2; exit 2; }
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

HBIN=$(cd "$HBIN" && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-qsa-longctx-sim.XXXXXX")
TMP=$(cd "$TMP" && pwd)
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
cat > "$TMP/stubs/htp-dma.h" << 'EOF'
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

#ifndef HTP_THREAD_H
#define HTP_THREAD_H
#endif
#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#endif
#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
#endif

#ifndef HTP_DMA_H
#define HTP_DMA_H
typedef uint64_t dma_addr_t;
#define DMA_MAX_NROWS 0xFFFFu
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
} dma_queue;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
static inline void sim_dma_copy(uint8_t * dst, const uint8_t * src, size_t n) {
    size_t i = 0;
    for (; i + 128u <= n; i += 128u) {
        *(HVX_UVector *) (dst + i) = *(const HVX_UVector *) (src + i);
    }
    if (i < n) {
        memcpy(dst + i, src + i, n - i);
    }
}
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    if (q && (q->tail - q->head) >= 64u) {
        return false;
    }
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

struct htp_spad {
    uint8_t * data;
    size_t    stride;
    size_t    size;
    size_t    size_per_thread;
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
    void *                ddr_spad_base;
    size_t                ddr_spad_size;
};

struct htp_ops_context {
    struct htp_context *      ctx;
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

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) return false;
    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = init_fastdiv_values(n_hvx);
    return true;
}
#endif
EOF

build_qsa() {
    local ARCH=$1
    echo "Building QSA long-context tests for $ARCH"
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
    ELF="$TMP/test-qsa-longctx-sim-$ARCH"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/lightning-indexer-ops.c" -o "$TMP/lid-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/get-rows-ops.c"          -o "$TMP/get-rows-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-qsa-longctx-sim.c"         -o "$TMP/test-$ARCH.o"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx -O2 \
        "$TMP/lid-$ARCH.o" "$TMP/get-rows-$ARCH.o" "$TMP/test-$ARCH.o" \
        -lhexagon -lm -o "$ELF"
}

run_qsa() {
    local arch=$1 mode=$2 part=$3
    local flag=""
    if [[ $mode == bench ]]; then flag=--timing; fi
    # The simulator writes reports relative to the working directory.
    mkdir "$TMP/$arch-$mode-$part"
    cd "$TMP/$arch-$mode-$part"
    echo "Starting $arch $mode $part"
    "$HBIN/hexagon-sim" "-m$arch" ${flag:+"$flag"} "$TMP/test-qsa-longctx-sim-$arch" -- "--$mode" "--$part" >sim.log 2>&1
    # A simulator can exit successfully after the simulated program failed.
    # Reject empty, duplicate, wrong-mode and missing groups as well as explicit failures.
    if ! awk -v arch="$arch" -v mode="$mode" -v part="$part" '
        /^FAIL/ { bad = 1 }
        /^ALL QSA SIM TESTS PASSED on / && $7 == arch { passed++ }
        /^Part[A-D] / {
            if (seen[$2]++ || ($2 ~ /^\[BENCH_/) != (mode == "bench")) bad = 1
            count[$1]++
        }
        END {
            core = count["PartA"] && count["PartB"] && count["PartC"] && !count["PartD"]
            bulk = count["PartD"] && !count["PartA"] && !count["PartB"] && !count["PartC"]
            exit (bad || passed != 1 || !(part == "core" ? core : bulk))
        }
    ' sim.log; then
        echo "ERROR: $arch $mode $part did not pass" >&2
        exit 1
    fi
}

# Compile once per architecture. Bound the total simulators across all architectures.
export TMP HBIN HEX_DIR GGML_DIR HERE
export -f build_qsa run_qsa
printf '%s\n' "${ARCHS[@]}" | xargs -n 1 -P "$JOBS" bash -eu -c 'build_qsa "$@"' _
for arch in "${ARCHS[@]}"; do
    for mode in "${MODES[@]}"; do
        for part in "${PARTS[@]}"; do
            echo "$arch $mode $part"
        done
    done
done >"$TMP/tasks"

status=0
xargs -n 3 -P "$JOBS" bash -eu -c 'run_qsa "$@"' _ <"$TMP/tasks" || status=$?
# Keep each log intact and in invocation order, including when a simulator fails.
while read -r arch mode part; do
    echo "================ QSA $arch $mode $part ================"
    cat "$TMP/$arch-$mode-$part/sim.log" || status=1
done <"$TMP/tasks"
exit "$status"
