#!/usr/bin/env bash
# Hexagon simulator (v73 / v79 / v81 --timing) numerical parity & pcycles benchmark
# for #4 Shared Expert / Dense FFN fusions and #5 Inter-Op VTCM pinning + dcache bypass.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

ARCH="${HVX_ARCH:-v81}"
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-shexp-vtcm-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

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
#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif
EOF

"$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -DNDEBUG \
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
    -I "$TMP/stubs" \
    -I "$HEX_DIR/htp" \
    -I "$HEX_DIR" \
    -I "$GGML_DIR/src" \
    -I "$GGML_DIR/include" \
    "$HERE/test-shexp-vtcm-sim.c" -lhexagon -lm \
    -o "$TMP/test-shexp-vtcm-sim"

"$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test-shexp-vtcm-sim" 2>&1 | tee "$TMP/sim.out"
if grep -q "^FAIL" "$TMP/sim.out" || ! grep -q "^PASS: test-shexp-vtcm-sim" "$TMP/sim.out"; then
    echo "ERROR: test-shexp-vtcm-sim failed on ${ARCH}" >&2
    exit 1
fi
