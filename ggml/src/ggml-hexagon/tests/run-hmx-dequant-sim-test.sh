#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) bit-exact parity,
# zero-spill audit & cycle benchmark for HMX tiled FP16 dequantizers
# (Q3_K, Q3_K_COMPACT, Q5_K, Q6_K, Q8_0, Q2_K, Q4_1/Q4_K).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v81}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-hmx-dequant-sim.XXXXXX")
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
    ELF="$TMP/test-hmx-dequant-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-hmx-dequant-sim.c" -lhexagon -lm -o "$ELF"

    echo "=== HVX Stack Spill & Instruction Audit ($ARCH) ==="
    for sym in wrap_hmx_q3_k wrap_hmx_q3_k_compact hmx_dq_q3_k_compact_unpack_8_scales dequantize_q3_k_compact_group_aligned dequantize_q3_k_compact_group_off64 dequantize_q3_k_compact_group_unaligned wrap_hmx_q5_k wrap_hmx_q6_k wrap_hmx_q8_0 dequantize_q2_k_sb_tiles wrap_hmx_q4_1; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        pkts=$(echo "$d" | grep -c "}" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "  %-38s: spills=%3d | pkts=%3d | %s\n" "$sym" "$spills" "$pkts" "$alloc"
        if [ "$spills" -ne 0 ]; then
            echo "ERROR: unexpected HVX spill in $sym ($ARCH)" >&2
            exit 1
        fi
    done

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
done
