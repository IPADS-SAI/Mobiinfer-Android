#!/usr/bin/env bash
# Hexagon simulator parity & cycle benchmark for Q8_0 FlashAttention HVX/HMX dequantization.
# Usage: ./run-fa-q8-dequant-sim-test.sh [v73|v79|v81]   (default: v81)
set -euo pipefail

ARCH="${1:-v81}"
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-fa-q8-dequant-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
#define QURT_PMUCNT0 0
#define QURT_PMUCNT1 1
#define QURT_PMUCNT2 2
#define QURT_PMUCNT3 3
#define QURT_PMUCNT4 4
#define QURT_PMUCNT5 5
#define QURT_PMUCNT6 6
#define QURT_PMUCNT7 7
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0; }
EOF
cat > "$TMP/stubs/qurt_memory.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/qurt_thread.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
EOF
cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF

"$HBIN/hexagon-clang" -m"$ARCH" -mhvx -mhvx-length=128B -O3 -DNDEBUG \
    -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
    -I "$TMP/stubs" \
    -I "$HEX_DIR/htp" \
    -I "$HEX_DIR" \
    -I "$GGML_DIR/src" \
    -I "$GGML_DIR/include" \
    "$HERE/test-fa-q8-dequant-sim.c" -lhexagon -lm \
    -o "$TMP/test-fa-q8-dequant-sim"

"$HBIN/hexagon-sim" -m"$ARCH" "$TMP/test-fa-q8-dequant-sim" | tee "$TMP/sim.out"
grep -q "test-fa-q8-dequant-sim: PASS" "$TMP/sim.out"
