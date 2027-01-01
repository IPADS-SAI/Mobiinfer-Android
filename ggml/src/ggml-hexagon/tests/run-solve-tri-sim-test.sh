#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73/v75/v79/v81/v85) parity, OOB guard, and
# ISA/spill audit for op_solve_tri (ggml/src/ggml-hexagon/htp/solve-tri-ops.c).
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

ARCHS=("$@")
if [ ${#ARCHS[@]} -eq 0 ]; then
    ARCHS=("${HVX_ARCH:-v81}")
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-solve-tri-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF

cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
#include <stdint.h>
static inline uint64_t HAP_perf_get_qtimer_count(void) { return 0; }
EOF

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum {
    QURT_PMUCNT0 = 0, QURT_PMUCNT1 = 1, QURT_PMUCNT2 = 2, QURT_PMUCNT3 = 3,
    QURT_PMUCNT4 = 4, QURT_PMUCNT5 = 5, QURT_PMUCNT6 = 6, QURT_PMUCNT7 = 7
};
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

cat > "$TMP/stubs/work-queue.h" << 'EOF'
#pragma once
#include "sim-stubs.h"
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <hexagon_sim_timer.h>
#include <stdint.h>
struct htp_thread_trace { int dummy; };
#define HTP_TRACE_EVT_DMA      0
#define HTP_TRACE_EVT_HVX_COMP 1
#define HTP_TRACE_EVT_FENCE    2
static uint64_t g_hvx_comp_pcycles = 0;
static uint64_t g_hvx_comp_t0      = 0;
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)tr; (void)info;
    if (evt == HTP_TRACE_EVT_HVX_COMP) {
        g_hvx_comp_t0 = hexagon_sim_read_pcycles();
    }
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)tr; (void)info;
    if (evt == HTP_TRACE_EVT_HVX_COMP) {
        g_hvx_comp_pcycles += hexagon_sim_read_pcycles() - g_hvx_comp_t0;
    }
}
#endif

#ifndef HTP_CTX_H
#define HTP_CTX_H
#ifndef HTP_THREAD_H
#define HTP_THREAD_H
#endif
#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-fastdiv.h"
#include "htp-tensor.h"

struct work_queue;
typedef struct work_queue * work_queue_t;
typedef struct {
    void *                    dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers);

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_context {
    uint8_t *             vtcm_base;
    size_t                vtcm_size;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info  mdev;
    work_queue_t          hvx_queue;
};

struct htp_ops_context {
    struct htp_context *      ctx;
    const struct htp_tensor * src[10];
    const struct htp_tensor * dst;
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
    uint32_t                  kernel_params[32];
};

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n) {
    if (n == 0) return false;
    octx->n_hvx     = n;
    octx->n_hvx_div = init_fastdiv_values(n);
    return true;
}

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#endif
EOF

for ARCH in "${ARCHS[@]}"; do
    XQF_FLAGS=()
    case "$ARCH" in
        v79|v81|v85) XQF_FLAGS=(-mllvm -enable-xqf-gen=true) ;;
    esac

    BIN="$TMP/test-solve-tri-sim-${ARCH}"
    "$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -DNDEBUG \
        "${XQF_FLAGS[@]}" \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-solve-tri-sim.c" -lhexagon -lm \
        -o "$BIN"

    echo "=== [$ARCH] Functional parity & OOB/negative guards ==="
    "$HBIN/hexagon-sim" "-m${ARCH}" "$BIN" | tee "$TMP/parity-${ARCH}.out"
    grep -q "test-solve-tri-sim: PASS" "$TMP/parity-${ARCH}.out"

    if [ -x "$HBIN/hexagon-llvm-objdump" ]; then
        echo "=== [$ARCH] ISA / HVX spill audit ==="
        "$HBIN/hexagon-llvm-objdump" -d "$BIN" > "$TMP/dis-${ARCH}.s"
        python3 - "$TMP/dis-${ARCH}.s" "$ARCH" << 'PYEOF'
import re, sys

dis_path, arch = sys.argv[1], sys.argv[2]
with open(dis_path, "r", encoding="utf-8", errors="ignore") as f:
    text = f.read()

funcs = [
    "solve_tri_batch_thread_f32",
    "solve_tri_chunk_thread_f32",
]
blocks = {}
cur = None
for line in text.splitlines():
    m = re.match(r"^[0-9a-f]+\s+<([^>]+)>:", line)
    if m:
        cur = m.group(1)
        blocks[cur] = []
    elif cur is not None:
        blocks[cur].append(line)

if "hvx_load_partial_f32" in blocks:
    print(f"FAIL [{arch}]: unsafe hvx_load_partial_f32 still present", file=sys.stderr)
    sys.exit(1)

bad_5082 = 0
spills_total = 0
for fn in funcs:
    if fn not in blocks:
        continue
    body = "\n".join(blocks[fn])
    hvx_spills = len(re.findall(r"vmem\(r29", body))
    qf32_cnt   = len(re.findall(r"\.qf32", body))
    c5082      = len(re.findall(r"#0x5082\b", body))
    spills_total += hvx_spills
    bad_5082 += c5082
    print(f"  [{arch}] {fn:<30} hvx_spills={hvx_spills} qf32_ops={qf32_cnt} #0x5082={c5082}")

if bad_5082 > 0:
    print(f"FAIL [{arch}]: found {bad_5082} occurrences of #0x5082", file=sys.stderr)
    sys.exit(1)
if spills_total > 0:
    print(f"WARN [{arch}]: found {spills_total} HVX stack spills", file=sys.stderr)
PYEOF
    fi
done
