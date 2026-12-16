#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
# parity, NaN/Inf guard, HVX spill/mix audit, and Legacy-vs-Optimized benchmark for
# flat F32 x F32 HVX matvec/matmul kernels (1x1 / 2x1 / 4x1 / 2x2).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v73 v79 v81 v85}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-f32-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h qurt_futex.h HAP_perf.h HAP_compute_res.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef struct dma_queue_s * dma_queue_t;
typedef struct dma_queue_s dma_queue;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
typedef uint32_t dma_addr_t;
#else
typedef uint64_t dma_addr_t;
#endif
EOF

for ARCH in $ARCHS; do
    ELF="$TMP/test-f32-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-f32-matvec-hvx-sim.c" -lhexagon -lm -o "$ELF"

    echo "================ F32xF32 HVX Audit & Sim ($ARCH) ================"
    for sym in legacy_f32_1x1 legacy_f32_2x1 legacy_f32_2x2 \
               wrap_opt_f32_1x1 wrap_opt_f32_2x1 wrap_opt_f32_4x1 wrap_opt_f32_2x2; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        pkts=$(echo "$d" | grep -c "}" || true)
        mix=$(echo "$d" | grep -Ec "vadd\([^)]*\.qf32[^)]*\.sf|vmpy\([^)]*\.qf16" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "  %-20s: spills=%3d | pkts=%3d | mix=%2d | %s\n" "$sym" "$spills" "$pkts" "$mix" "$alloc"
        if [ "$pkts" -eq 0 ]; then
            echo "ERROR: $sym was unexpectedly inlined/missing in $ELF" >&2
            exit 1
        fi
        case "$sym" in
            wrap_opt_f32_*)
                if [ "$spills" -ne 0 ]; then
                    echo "ERROR: $sym has $spills HVX stack spills on $ARCH (expected 0)" >&2
                    exit 1
                fi
                ;;
        esac
    done

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
done
