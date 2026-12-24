#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
# parity, NaN/Inf guard, HVX zero-spill audit, and cycle benchmark for IQ3_XXS
# HVX tiled decode (32x1 / 32x2 / 32x4) and HMX FP16 weight dequantizer.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v73 v79 v81 v85}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-iq3-xxs-sim.XXXXXX")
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
cat > "$TMP/stubs/qurt_futex.h" << 'EOF'
#pragma once
static inline int qurt_futex_wake(void * addr, int n) { (void)addr; (void)n; return 0; }
static inline int qurt_futex_wait(void * addr, unsigned int val) { (void)addr; (void)val; return 0; }
EOF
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
    ELF="$TMP/test-iq3-xxs-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx -mllvm -enable-xqf-gen=true)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-iq3-xxs-hvx-hmx-sim.c" -lhexagon -lm -o "$ELF"

    echo "================ IQ3_XXS HVX+HMX Audit & Sim ($ARCH) ================"
    for sym in iq3_xxs_sb_32x1 iq3_xxs_sb_32x2 iq3_xxs_sb_32x4 dequantize_iq3_xxs_sb_tiles; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        loop0_spills=$(echo "$d" | awk '
            /loop0\(0x[0-9a-f]+,/ { s=$0; sub(/.*loop0\(0x/, "", s); sub(/,.*/, "", s); target=s }
            target != "" && $1 ~ ("^" target ":$") { in_body=1 }
            in_body && /vmem\(r29/ { c++ }
            /:endloop0/ { in_body=0; target="" }
            END { print c+0 }')
        pkts=$(echo "$d" | grep -c "}" || true)
        pspill=$(echo "$d" | grep -Ec "q[0-3]\s*=\s*vand\(vmem|vmem.*=\s*q[0-3]" || true)
        mix=$(echo "$d" | grep -Ec "vadd\([^)]*\.qf32[^)]*\.sf|vmpy\([^)]*\.qf16" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "  %-30s: spills=%3d (l0=%2d) | pspill=%d | pkts=%3d | mix=%2d | %s\n" "$sym" "$spills" "$loop0_spills" "$pspill" "$pkts" "$mix" "$alloc"
        if [ "$pkts" -eq 0 ]; then
            echo "ERROR: $sym was unexpectedly inlined/missing in $ELF" >&2
            exit 1
        fi
        if [ "$spills" -ne 0 ] || [ "$loop0_spills" -ne 0 ]; then
            echo "ERROR: $sym has $spills HVX stack spills (l0=$loop0_spills) on $ARCH (expected 0)" >&2
            exit 1
        fi
        if [ "$pspill" -ne 0 ]; then
            echo "ERROR: $sym has $pspill HVX predicate spills on $ARCH (expected 0)" >&2
            exit 1
        fi
    done

    bad5082=$("$HBIN/hexagon-llvm-objdump" -d "$ELF" | grep -c "#0x5082" || true)
    if [ "$bad5082" -ne 0 ]; then
        echo "ERROR: found $bad5082 #0x5082 hazards in $ELF" >&2
        exit 1
    fi

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
done
