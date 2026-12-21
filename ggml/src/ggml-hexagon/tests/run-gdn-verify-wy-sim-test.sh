#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v75, v79, v81, v85) parity, ISA/spill audit,
# and real HW-VTCM timing benchmark for the multi-token FP32 WY GDN verify kernel.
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

ARCHS="${1:-v73 v75 v79 v81 v85}"
BENCH_ARCHS="${BENCH_ARCHS:-v79 v81 v85}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-gdn-wy-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF

cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum {
    QURT_PMUCNT0 = 0, QURT_PMUCNT1 = 1, QURT_PMUCNT2 = 2, QURT_PMUCNT3 = 3,
    QURT_PMUCNT4 = 4, QURT_PMUCNT5 = 5, QURT_PMUCNT6 = 6, QURT_PMUCNT7 = 7,
};
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0u; }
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
static inline void qurt_futex_wake(void * addr, int n) { (void) addr; (void) n; }
EOF

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#ifndef HTP_TRACE_H
#define HTP_TRACE_H
#include <stdint.h>
struct htp_thread_trace { int dummy; };
#define HTP_TRACE_EVT_DMA      0
#define HTP_TRACE_EVT_HVX_COMP 1
#define HTP_TRACE_EVT_FENCE    2
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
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
    (void) q;
    if (width == 0 || height == 0) {
        return;
    }
    uint8_t * dst_p = (uint8_t *) (uintptr_t) d.dst;
    const uint8_t * src_p = (const uint8_t *) (uintptr_t) d.src;
    for (uint32_t r = 0; r < height; ++r) {
        memcpy(dst_p + (size_t) r * dst_stride, src_p + (size_t) r * src_stride, width);
    }
}
static inline void dma_queue_pop(dma_queue * q) { (void) q; }
static inline void dma_queue_flush(dma_queue * q) { (void) q; }
#endif

#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
#include <stdint.h>
typedef struct hmx_queue_s { int dummy; } hmx_queue;
typedef hmx_queue * hmx_queue_t;
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*hmx_job_fn_t)(const htp_thread_t * th, void * arg);
typedef struct { hmx_job_fn_t fn; void * arg; } hmx_desc_t;
static inline hmx_desc_t hmx_queue_make_desc(hmx_job_fn_t fn, void * arg) {
    return (hmx_desc_t){ fn, arg };
}
static inline void hmx_queue_push(hmx_queue_t q, hmx_desc_t d) { (void) q; (void) d; }
static inline void hmx_queue_pop(hmx_queue_t q) { (void) q; }
static inline void hmx_queue_flush(hmx_queue_t q) { (void) q; }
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
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers);

struct htp_mdev_info {
    uint32_t idx;
    uint32_t count;
    struct fastdiv_values count_div;
};

struct htp_context {
    uint8_t *            vtcm_base;
    size_t               vtcm_size;
    uint32_t             n_hvx;
    struct fastdiv_values n_hvx_div;
    struct htp_mdev_info mdev;
    work_queue_t         hvx_queue;
    hmx_queue_t          hmx_queue;
    dma_queue *          dma[4];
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

for ARCH in $ARCHS; do
    echo "================ Testing GDN WY verify suite on Hexagon $ARCH ================"
    ELF="$TMP/test-gdn-verify-wy-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" != "v73" ] && [ "$ARCH" != "v75" ]; then
        EXTRA_FLAGS+=(-mllvm -enable-xqf-gen=true)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
        "${EXTRA_FLAGS[@]}" -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-gdn-verify-wy-sim.c" -lhexagon -lm \
        -o "$ELF"

    # Disassembly & ISA audit on every noinline WY kernel symbol
    python3 - "$ARCH" "$HBIN/hexagon-llvm-objdump" "$ELF" << 'EOF'
import re, subprocess, sys

arch, objdump, elf = sys.argv[1], sys.argv[2], sys.argv[3]
syms = [
    "gdn_wy_dot_2col_32rows",
    "gdn_wy_reduce_sum_32x32_f32",
    "gdn_wy_pass2_snap_b2",
    "gdn_wy_pass2_snap_b3",
    "gdn_wy_pass2_snap_b4",
    "gdn_wy_pass2_snap_b5",
    "gdn_wy_pass2_snap_b6",
    "gdn_wy_pass2_snap_b7",
    "gdn_wy_pass2_snap_b8",
    "gdn_wy_pass2_snap_generic_128",
    "gdn_wy_pass2_nosnap_b2",
    "gdn_wy_pass2_nosnap_b3",
    "gdn_wy_pass2_nosnap_b4",
    "gdn_wy_pass2_nosnap_b5",
    "gdn_wy_pass2_nosnap_b6",
    "gdn_wy_pass2_nosnap_b7",
    "gdn_wy_pass2_nosnap_b8",
]
for sym in syms:
    dis = subprocess.check_output([objdump, "-d", f"--disassemble-symbols={sym}", elf], text=True)
    if f"<{sym}>:" not in dis:
        raise SystemExit(f"ERROR [{arch}]: missing symbol {sym}")
    pkts = dis.count("}")
    if pkts == 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has 0 packets")
    if "#0x5082" in dis:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains forbidden #0x5082 qf16 literal")
    xqf = len(re.findall(r"xqf32", dis, re.I))
    if xqf != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains XQF32 ({xqf})")
    in_l = False
    pend = None
    loop_st = 0
    cur_qf32 = 0
    pkt = []
    for line in dis.splitlines():
        ma = re.match(r"\s*([0-9a-f]+):", line)
        addr = int(ma.group(1), 16) if ma else None
        if pend is not None and addr is not None and addr >= pend:
            in_l = True
            pend = None
        ml = re.search(r"loop0\(0x([0-9a-f]+),", line)
        if ml:
            pend = int(ml.group(1), 16)
        if in_l and re.search(r"vmem\(r29[^)]*\)\s*=", line):
            loop_st += 1
        if ":endloop0" in line:
            in_l = False
            pend = None
        if "{" in line:
            pkt = [line]
        elif pkt:
            pkt.append(line)
        if "}" in line and pkt:
            txt = "\n".join(pkt)
            mc = re.search(r"\b(v\d+)\.cur\s*=\s*vmem\(", txt)
            if mc and re.search(rf"\b{mc.group(1)}\.qf32\b", txt):
                cur_qf32 += 1
            pkt = []
    sp = len(re.findall(r"vmem\(r29", dis))
    af = next((m.group(1) for m in [re.search(r"allocframe\(#(0x[0-9a-f]+)\)", dis)] if m), "0x0")
    print(f"  AUDIT [{arch}] {sym:30s}: pkts={pkts:3d} frame={af:6s} sp={sp:2d} loop_st={loop_st} cur_qf32={cur_qf32} xqf={xqf}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if sp != 0 or loop_st != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has HVX stack spill sp={sp} loop_st={loop_st}")

# Audit stack frames of worker thread and WY block orchestrator (16 KiB QuRT stack budget)
stack_syms = [
    ("gdn_wy_step_block_128", 0x1800),
    ("gated_delta_net_f32_pp_thread", 0x1800),
]
for sym, max_frame in stack_syms:
    dis = subprocess.check_output([objdump, "-d", f"--disassemble-symbols={sym}", elf], text=True)
    if f"<{sym}>:" not in dis:
        raise SystemExit(f"ERROR [{arch}]: missing symbol {sym} (inlined?)")
    if "#0x5082" in dis:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains forbidden #0x5082 qf16 literal")
    xqf = len(re.findall(r"xqf32", dis, re.I))
    if xqf != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains XQF32 ({xqf})")
    cur_qf32 = 0
    pkt = []
    for line in dis.splitlines():
        if "{" in line:
            pkt = [line]
        elif pkt:
            pkt.append(line)
        if "}" in line and pkt:
            txt = "\n".join(pkt)
            mc = re.search(r"\b(v\d+)\.cur\s*=\s*vmem\(", txt)
            if mc and re.search(rf"\b{mc.group(1)}\.qf32\b", txt):
                cur_qf32 += 1
            pkt = []
    af_hex = next((m.group(1) for m in [re.search(r"allocframe\(#(0x[0-9a-f]+)\)", dis)] if m), "0x0")
    af_val = int(af_hex, 16)
    print(f"  STACK [{arch}] {sym:30s}: frame={af_hex:6s} (limit<=0x{max_frame:x}) cur_qf32={cur_qf32} xqf={xqf}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if af_val > max_frame:
        raise SystemExit(f"ERROR [{arch}]: {sym} allocframe {af_hex} exceeds 0x{max_frame:x}")
EOF

    # 1. Functional parity & edge-case suite (fast, non-timing)
    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all GDN WY verify tests passed on $ARCH$" "$SIM_LOG"; then
        echo "ERROR: functional parity failed on $ARCH" >&2
        exit 1
    fi

    # 2. Real HW-VTCM timing benchmark on requested bench architectures
    for BA in $BENCH_ARCHS; do
        if [ "$ARCH" = "$BA" ]; then
            BENCH_LOG="$TMP/bench-$ARCH.log"
            "$HBIN/hexagon-sim" "-m$ARCH" --timing "$ELF" -- --bench | tee "$BENCH_LOG"
            if ! grep -q "^PASS: bench complete on $ARCH$" "$BENCH_LOG"; then
                echo "ERROR: HW-VTCM bench failed on $ARCH" >&2
                exit 1
            fi
        fi
    done
done
