#!/usr/bin/env bash
# Multi-arch Hexagon simulator (-O3) regression test for hvx_vec_exp2_f16 (hvx-exp.h).
# Usage: ./run-hvx-exp2-f16-sim-test.sh [v73 v79 v81 v85]
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v81}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-exp2-f16-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"
cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0u; }
EOF
for h in qurt_memory.h qurt_thread.h qurt_futex.h HAP_perf.h HAP_compute_res.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"

for ARCH in $ARCHS; do
    ELF="$TMP/test-hvx-exp2-f16-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-hvx-exp2-f16-sim.c" -lhexagon -lm -o "$ELF"

    echo "=== hvx_vec_exp2_f16 sim test ($ARCH) ==="
    if "$HBIN/hexagon-llvm-objdump" -d "$ELF" | grep -q "#0x5082"; then
        echo "FAIL ($ARCH): found raw qf16 constant #0x5082 in disassembly" >&2
        exit 1
    fi
    "$HBIN/hexagon-sim" -m"$ARCH" "$ELF" | tee "$TMP/sim-$ARCH.out"
    grep -q "test-hvx-exp2-f16-sim (arch=$ARCH): PASS" "$TMP/sim-$ARCH.out"
done
