#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
# parity, sentinel, 0-spill disassembly audit, and Before/After timing test for
# hvx-norm.h + hvx-sqrt.h (hvx_vec_rsqrt_f32).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-v73 v79 v81 v85}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-norm-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"
cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h qurt_futex.h HAP_perf.h HAP_compute_res.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"

for ARCH in $ARCHS; do
    ELF="$TMP/test-hvx-norm-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx -mllvm -enable-xqf-gen=true)
    fi

    echo "================ Testing HVX norm kernels on Hexagon $ARCH ================"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-hvx-norm-sim.c" -lhexagon -lm -o "$ELF"

    for sym in hvx_fast_rms_norm_f32_rows \
               hvx_fast_rms_norm_mul_f32_rows \
               hvx_fast_rms_norm_mul_f32_inplace_rows \
               hvx_fast_rms_norm_mul_add_f32_rows \
               hvx_fast_norm_f32_rows \
               hvx_fast_norm_mul_f32_rows \
               hvx_fast_norm_mul_add_f32_rows \
               hvx_fast_l2_norm_f32_rows; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        pkts=$(echo "$d" | grep -c "}" || true)
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        cur_qf=$(echo "$d" | grep -c "\.cur.*qf32" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed -E 's/.*allocframe\((#0x[0-9a-f]+)\).*/\1/' || true)
        [ -z "$alloc" ] && alloc="none"
        printf "  AUDIT [%s] %-40s: pkts=%3d frame=%-6s vmem=%2d cur_qf32=%d\n" \
            "$ARCH" "$sym" "$pkts" "$alloc" "$spills" "$cur_qf"
        if [ "$pkts" -eq 0 ]; then
            echo "ERROR: $sym was unexpectedly inlined/missing in $ELF" >&2
            exit 1
        fi
        if [ "$spills" -ne 0 ]; then
            echo "ERROR: $sym has $spills HVX stack spills on $ARCH (expected 0)" >&2
            exit 1
        fi
        if [ "$ARCH" != "v81" ] && [ "$ARCH" != "v85" ] && [ "$cur_qf" -ne 0 ]; then
            echo "ERROR: $sym has $cur_qf .cur qf32 packets on $ARCH (<v81)" >&2
            exit 1
        fi
    done

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
done
