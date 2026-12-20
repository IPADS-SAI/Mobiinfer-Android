#!/usr/bin/env bash
# Multi-arch Hexagon simulator parity, timing, and spill audit for
# op_ssm_conv_f32_direct() and op_ssm_conv_f32_direct_snap().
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

ARCHES=("$@")
if [ ${#ARCHES[@]} -eq 0 ]; then
    ARCHES=("${HVX_ARCH:-v81}")
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-ssm-conv-direct-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_mem.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_ps.h" << 'EOF'
#pragma once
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

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <hexagon_sim_timer.h>
#include <stdint.h>
struct htp_thread_trace {
    uint64_t comp_start;
    uint64_t comp_cycles;
};
extern uint64_t g_sim_hvx_comp_cycles;
extern int      g_sim_measure_comp;
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)info;
    if (g_sim_measure_comp && evt == 20 && tr) {
        tr->comp_start = hexagon_sim_read_pcycles();
    }
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void)info;
    if (g_sim_measure_comp && evt == 20 && tr) {
        g_sim_hvx_comp_cycles += hexagon_sim_read_pcycles() - tr->comp_start;
    }
}
#endif

#ifndef HTP_DMA_H
#define HTP_DMA_H
#include <stdint.h>
#include <string.h>
typedef uint64_t dma_addr_t;
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_desc_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline void dma_queue_push(dma_queue * q, dma_desc_t d, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t height) {
    (void)q;
    if (width == 0 || height == 0) {
        return;
    }
    uint8_t * dst_p = (uint8_t *)(uintptr_t)d.dst;
    const uint8_t * src_p = (const uint8_t *)(uintptr_t)d.src;
    for (uint32_t r = 0; r < height; ++r) {
        memcpy(dst_p + (size_t)r * dst_stride, src_p + (size_t)r * src_stride, width);
    }
}
static inline void dma_queue_pop(dma_queue * q) { (void)q; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
#endif

#ifndef HTP_CTX_H
#define HTP_CTX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hex-fastdiv.h"
#include "htp-tensor.h"

struct work_queue;
typedef struct work_queue * work_queue_t;
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers);

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_spad {
    uint8_t * data;
    size_t    size;
    size_t    size_per_hvx;
    const struct htp_tensor * src;
};

struct htp_context {
    uint8_t *             vtcm_base;
    size_t                vtcm_size;
    uint32_t              n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info  mdev;
    work_queue_t          hvx_queue;
    dma_queue *           dma[4];
};

struct htp_ops_context {
    struct htp_context *      ctx;
    const struct htp_tensor * src[10];
    const struct htp_tensor * dst;
    const struct htp_tensor * dsts[4];
    int32_t                   op_params[16];
    uint32_t                  n_hvx;
    struct fastdiv_values     n_hvx_div;
    uint32_t                  kernel_params[32];
    struct htp_spad           src0_spad;
    struct htp_spad           src1_spad;
    struct htp_spad           dst_spad;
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
#endif
EOF

AUDIT_STRICT="${SSM_CONV_AUDIT_STRICT:-1}"

for ARCH in "${ARCHES[@]}"; do
    echo "=== test-ssm-conv-direct-sim [$ARCH] ==="
    BIN="$TMP/test-ssm-conv-direct-sim_${ARCH}"
    "$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -mllvm -enable-xqf-gen=true -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-ssm-conv-direct-sim.c" -lhexagon -lm \
        -o "$BIN"

    "$HBIN/hexagon-llvm-objdump" -d "$BIN" | python3 -c "
import sys, re
strict = int('$AUDIT_STRICT')
cur = None
lines = []
bad = 0
seen_direct = False
def flush(name, ls):
    global bad, seen_direct
    if not name or not (name.startswith('ssm_conv_thread_f32_direct') or name.startswith('hvx_ssm_conv_direct_') or name == 'hvx_ssm_conv_silu_vtcm'):
        return
    if name == 'ssm_conv_thread_f32_direct':
        seen_direct = True
    spills = sum(1 for l in ls if 'vmem(r29' in l)
    pkts   = sum(1 for l in ls if '}' in l)
    h5082  = sum(1 for l in ls if '#0x5082' in l)
    af     = [re.search(r'allocframe\([^)]+\)', l).group(0) for l in ls if 'allocframe(' in l]
    print(f'  DISASM {name:38s} spills={spills:2d} pkts={pkts:4d} h5082={h5082} af={af}')
    if pkts == 0 or h5082 > 0 or (strict and spills > 0):
        bad += 1
for l in sys.stdin:
    m = re.match(r'^[0-9a-f]+ <([^>]+)>:', l)
    if m:
        flush(cur, lines)
        cur = m.group(1)
        lines = []
    else:
        lines.append(l)
flush(cur, lines)
if not seen_direct:
    print('ERROR: ssm_conv_thread_f32_direct missing from binary')
    sys.exit(1)
if bad > 0:
    print(f'ERROR: disassembly audit failed ({bad} symbol violation(s))')
    sys.exit(1)
"

    "$HBIN/hexagon-sim" "-m${ARCH}" "$BIN" | tee "$TMP/sim_${ARCH}.out"
    grep -q "test-ssm-conv-direct-sim: PASS" "$TMP/sim_${ARCH}.out"

    "$HBIN/hexagon-sim" "-m${ARCH}" --timing "$BIN" -- --bench-only | tee "$TMP/sim_${ARCH}_timing.out"
    grep -q "test-ssm-conv-direct-sim: PASS" "$TMP/sim_${ARCH}_timing.out"
done
