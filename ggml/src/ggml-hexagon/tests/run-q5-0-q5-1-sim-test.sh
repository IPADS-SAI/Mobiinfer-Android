#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v75 / v79 / v81 / v85) parity, zero-spill audit
# & cycle benchmark for Q5_0 and Q5_1 HMX FP16 dequantizers, HVX compact-Q8 decode
# kernels (32x1 / 32x2 / 32x4), and GET_ROWS flat/tiled dequantizers.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v81}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-q5-0-q5-1-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h HAP_perf.h HAP_compute_res.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\nstatic inline void qurt_futex_wake(void * a, int n) { (void)a; (void)n; }\n" > "$TMP/stubs/qurt_futex.h"
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef struct dma_queue_s * dma_queue_t;
typedef struct dma_queue_s dma_queue;
#if __HEXAGON_ARCH__ < 81
typedef uint32_t dma_addr_t;
#else
typedef uint64_t dma_addr_t;
#endif
EOF

for ARCH in $ARCHS; do
    ELF="$TMP/test-q5-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-q5-0-q5-1-sim.c" -lhexagon -lm -o "$ELF"

    echo "AUDIT [$ARCH] HVX Stack Spill & Instruction Audit"
    for sym in wrap_hmx_q5_0 wrap_hmx_q5_1 wrap_hvx_q5_0_32x1 wrap_hvx_q5_0_32x2 wrap_hvx_q5_0_32x4 wrap_hvx_q5_1_32x1 wrap_hvx_q5_1_32x2 wrap_hvx_q5_1_32x4 wrap_get_rows_flat_q5_0 wrap_get_rows_flat_q5_1 wrap_get_rows_tiled_q5_0 wrap_get_rows_tiled_q5_1; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        pkts=$(echo "$d" | grep -c "}" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "AUDIT [%s] %-28s: spills=%3d | pkts=%3d | %s\n" "$ARCH" "$sym" "$spills" "$pkts" "$alloc"
        if [[ $pkts -eq 0 || ( $sym == wrap_hvx_* && $d != *vrmpy* ) ]]; then
            echo "ERROR: missing kernel body in $sym ($ARCH)" >&2
            exit 1
        fi
        if [ "$spills" -ne 0 ]; then
            echo "ERROR: unexpected HVX spill in $sym ($ARCH)" >&2
            exit 1
        fi
    done

    SIM_OUT=$("$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF")
    echo "$SIM_OUT"
    if ! echo "$SIM_OUT" | grep -q "fails=0"; then
        echo "ERROR: simulation parity check failed for $ARCH" >&2
        exit 1
    fi
done
