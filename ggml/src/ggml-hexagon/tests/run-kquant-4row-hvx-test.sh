#!/usr/bin/env bash
# Hexagon v81 simulator (hexagon-sim -mv81 --timing) 0-ULP parity, cycle benchmark,
# and HVX register-spill audit for 4-row HVX tiled dot kernels (Q3_K, Q4_K/Q4_1, Q5_K, Q4_0).
set -euo pipefail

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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-kquant-4row-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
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
cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_compute_res.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef struct dma_queue_s * dma_queue_t;
typedef struct dma_queue_s dma_queue;
typedef uint64_t dma_addr_t;
EOF

"$HBIN/hexagon-clang" -mcpu=v81 -mv81 -mhvx=v81 -mhvx-length=128B -mhmx -mllvm -enable-xqf-gen=true -O2 -DNDEBUG \
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
    -I "$TMP/stubs" \
    -I "$HEX_DIR/htp" \
    -I "$HEX_DIR" \
    -I "$GGML_DIR/src" \
    -I "$GGML_DIR/include" \
    "$HERE/test-kquant-4row-hvx.c" -lhexagon -lm \
    -o "$TMP/test-kquant-4row-hvx"

echo "=== HVX Stack Spill Audit (vmem(r29) in 32x4 kernels) ==="
SPILL_FAIL=0
for sym in tiled_vec_dot_q3_k_32x4 tiled_vec_dot_q4_1_32x4 tiled_vec_dot_q5_k_32x4 tiled_vec_dot_q4_0_32x4; do
    spills=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$TMP/test-kquant-4row-hvx" | grep -c "vmem(r29" || true)
    alloc=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$TMP/test-kquant-4row-hvx" | grep -m1 "allocframe" || echo "none")
    loop_pkts=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$TMP/test-kquant-4row-hvx" | awk "/loop0/,/endloop0/" | grep -c "}" || true)
    printf "  %-26s: vmem(r29) spills=%d | loop_pkts=%3d | %s\n" "$sym" "$spills" "$loop_pkts" "$alloc"
    if [ "$spills" -ne 0 ]; then
        SPILL_FAIL=1
    fi
done

"$HBIN/hexagon-sim" -mv81 --timing "$TMP/test-kquant-4row-hvx"

if [ "$SPILL_FAIL" -ne 0 ]; then
    echo "WARNING: HVX vector spills detected in one or more 32x4 kernels!" >&2
    exit 1
fi
