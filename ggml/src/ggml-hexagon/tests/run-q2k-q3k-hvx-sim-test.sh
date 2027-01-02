#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) production -O3 indirect-ABI
# parity, NaN/Inf guard, HVX spill/mix audit, and cycle benchmark for
# Q2_K, Q3_K, Q3_K_COMPACT, and Q4_0 tiled HVX decode kernels.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v73 v79 v81 v85}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-q2k-q3k-sim.XXXXXX")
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
    ELF="$TMP/test-q2k-q3k-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx -mllvm -enable-xqf-gen=true)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-q2k-q3k-hvx-sim.c" -lhexagon -lm -o "$ELF"

    echo "================ HVX Audit & Sim ($ARCH) ================"
    for sym in tiled_vec_dot_q2_k_32x1 tiled_vec_dot_q2_k_32x2 tiled_vec_dot_q2_k_32x4 \
               tiled_vec_dot_q3_k_32x1 tiled_vec_dot_q3_k_32x2 tiled_vec_dot_q3_k_32x4 \
               tiled_vec_dot_q3_k_compact_32x1 tiled_vec_dot_q3_k_compact_32x2 tiled_vec_dot_q3_k_compact_32x4 \
               q3_k_compact_sb_32x4_aligned q3_k_compact_sb_32x4_odd \
               tiled_vec_dot_q4_0_32x1 tiled_vec_dot_q4_0_32x2 tiled_vec_dot_q4_0_32x4; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        loop0_spills=$(echo "$d" | awk '
            /loop0\(0x[0-9a-f]+,/ { s=$0; sub(/.*loop0\(0x/, "", s); sub(/,.*/, "", s); target=s }
            target != "" && $1 ~ ("^" target ":$") { in_body=1 }
            in_body && /vmem\(r29/ { c++ }
            /:endloop0/ { in_body=0; target="" }
            END { print c+0 }')
        pkts=$(echo "$d" | grep -c "}" || true)
        mix=$(echo "$d" | grep -Ec "vadd\([^)]*\.qf32[^)]*\.sf|vmpy\([^)]*\.qf16" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "  %-34s: spills=%3d (l0=%2d) | pkts=%3d | mix=%2d | %s\n" "$sym" "$spills" "$loop0_spills" "$pkts" "$mix" "$alloc"
        if [ "$pkts" -eq 0 ]; then
            echo "ERROR: $sym was unexpectedly inlined/missing in $ELF" >&2
            exit 1
        fi
        case "$sym" in
            tiled_vec_dot_q2_k_32x1|tiled_vec_dot_q2_k_32x2|\
            tiled_vec_dot_q3_k_32x1|tiled_vec_dot_q3_k_32x2|tiled_vec_dot_q3_k_32x4|\
            tiled_vec_dot_q3_k_compact_32x1|q3_k_compact_sb_32x4_aligned|\
            tiled_vec_dot_q4_0_32x1|tiled_vec_dot_q4_0_32x2|tiled_vec_dot_q4_0_32x4)
                if [ "$spills" -ne 0 ]; then
                    echo "ERROR: $sym has $spills HVX stack spills on $ARCH (expected 0)" >&2
                    exit 1
                fi
                ;;
            tiled_vec_dot_q2_k_32x4)
                if [ "$loop0_spills" -ne 0 ]; then
                    echo "ERROR: $sym has $loop0_spills HVX stack spills inside loop0 on $ARCH (expected 0)" >&2
                    exit 1
                fi
                ;;
            q3_k_compact_sb_32x4_odd)
                if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
                    if [ "$spills" -ne 0 ]; then
                        echo "ERROR: $sym has $spills HVX stack spills on $ARCH (expected 0)" >&2
                        exit 1
                    fi
                fi
                ;;
        esac
    done

    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
done
