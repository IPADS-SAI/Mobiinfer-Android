#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"
ARCH="${1:-v81}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-q3k-q40-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"
cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h qurt_futex.h HAP_perf.h HAP_compute_res.h; do echo "#pragma once" > "$TMP/stubs/$h"; done
echo -e "#pragma once\n#define FARF(level, ...) ((void)0)" > "$TMP/stubs/HAP_farf.h"
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef struct dma_queue_s * dma_queue_t;
typedef struct dma_queue_s dma_queue;
typedef uint64_t dma_addr_t;
EOF

ELF="$TMP/test-q3k-q40-$ARCH"
"$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
    -mllvm -enable-xqf-gen=true -fvectorize -O2 -DNDEBUG \
    -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
    -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
    "$HERE/test-q3k-q40-hvx-sim.c" -lhexagon -lm -o "$ELF"

echo "=== HVX Stack Spill & Instruction Audit ($ARCH) ==="
for sym in tiled_vec_dot_q3_k_compact_32x1 tiled_vec_dot_q3_k_compact_32x2 tiled_vec_dot_q3_k_compact_32x4 tiled_vec_dot_q4_0_32x1 tiled_vec_dot_q4_0_32x2 tiled_vec_dot_q4_0_32x4 tiled_vec_dot_q2_k_32x1 tiled_vec_dot_q2_k_32x2 tiled_vec_dot_q2_k_32x4; do
    d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
    spills=$(echo "$d" | grep -c "vmem(r29" || true)
    vmemu=$(echo "$d" | grep -c "vmemu(" || true)
    pkts=$(echo "$d" | grep -c "}" || true)
    alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
    printf "  %-32s: spills=%3d | vmemu=%2d | pkts=%3d | %s\n" "$sym" "$spills" "$vmemu" "$pkts" "$alloc"
done

"$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF"
