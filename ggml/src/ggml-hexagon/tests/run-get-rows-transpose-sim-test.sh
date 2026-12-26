#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v75, v79, v81, v85) parity, ISA/spill audit,
# and real HW-VTCM timing benchmark for GET_ROWS (flat/tiled/grouped/fused-transpose)
# and HVX 32x32 vshuff transpose CONT kernels.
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-get-rows-tr-sim.XXXXXX")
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
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef HTP_TRACE_H
#define HTP_TRACE_H
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
#endif

#ifndef HTP_DMA_H
#define HTP_DMA_H
typedef uint64_t dma_addr_t;
typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_desc_t;
typedef struct dma_queue_s {
    dma_desc_t ring[256];
    uint32_t   head;
    uint32_t   tail;
} dma_queue;
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
#define DMA_MAX_2D_STRIDE   0xFFFFu
#else
#define DMA_MAX_2D_ROW_SIZE 0x00FFFFFFu
#define DMA_MAX_2D_STRIDE   0x00FFFFFFu
#endif
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
extern uint64_t g_sim_dma_read_bytes;
extern uint64_t g_sim_dma_write_bytes;
extern uint8_t * g_sim_vtcm_lo;
extern uint8_t * g_sim_vtcm_hi;
static inline uint32_t dma_queue_depth(const dma_queue * q) {
    return q->tail - q->head;
}
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, uint32_t dst_stride, uint32_t src_stride, uint32_t width, uint32_t height) {
    if (q->tail - q->head >= 255u) {
        return false;
    }
    q->ring[q->tail++ & 255u] = d;
    if (width == 0 || height == 0) {
        return true;
    }
    uint8_t * dst_p = (uint8_t *) (uintptr_t) d.dst;
    const uint8_t * src_p = (const uint8_t *) (uintptr_t) d.src;
    const uint64_t nbytes = (uint64_t) width * (uint64_t) height;
    if (g_sim_vtcm_lo && dst_p >= g_sim_vtcm_lo && dst_p < g_sim_vtcm_hi) {
        g_sim_dma_read_bytes += nbytes;
    } else if (g_sim_vtcm_lo && src_p >= g_sim_vtcm_lo && src_p < g_sim_vtcm_hi) {
        g_sim_dma_write_bytes += nbytes;
    }
    for (uint32_t h = 0; h < height; ++h) {
        memcpy(dst_p + (size_t) h * dst_stride,
               src_p + (size_t) h * src_stride,
               width);
    }
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) {
    if (q->head == q->tail) {
        return (dma_desc_t){ 0, 0 };
    }
    return q->ring[q->head++ & 255u];
}
static inline void dma_queue_flush(dma_queue * q) { q->head = q->tail; }
#endif

#ifndef HTP_DMA_COPY_H
#define HTP_DMA_COPY_H
static inline void dma_cpy_sametype_reshape_contig(dma_queue * q, dma_addr_t dst, dma_addr_t src, size_t nbytes) {
    (void) q;
    memcpy((void *) (uintptr_t) dst, (const void *) (uintptr_t) src, nbytes);
}
static inline void dma_cpy_sametype_sameshape_range(dma_queue * q, const void * dst, const void * src, uint32_t ts, uint32_t r0, uint32_t nr) {
    (void) q; (void) dst; (void) src; (void) ts; (void) r0; (void) nr;
}
static inline void dma_cpy_push_2d_chunked(dma_queue * q, dma_addr_t dst, dma_addr_t src, uint32_t ds, uint32_t ss, uint32_t w, uint32_t h) {
    (void) dma_queue_push(q, dma_make_data(dst, src), ds, ss, w, h);
}
#endif

#ifndef HTP_FENCE_H
#define HTP_FENCE_H
static inline void htp_fence_write(void * f, uint32_t seq, int status) { (void) f; (void) seq; (void) status; }
#endif

#ifndef HTP_CTX_H
#define HTP_CTX_H
#include "hex-fastdiv.h"
#include "htp-tensor.h"

struct work_queue;
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers);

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
    struct work_queue *  hvx_queue;
    dma_queue *          dma[10];
    void *               ddr_spad_base;
    size_t               ddr_spad_size;
};

struct htp_ops_context {
    struct htp_context *      ctx;
    const struct htp_tensor * src[10];
    union {
        struct htp_tensor *   dsts[4];
        struct htp_tensor *   dst;
    };
    int32_t  op_params[16];
    int32_t  kernel_params[32];
    uint32_t flags;
    uint32_t op;
    int      status;
    uint32_t n_hvx;
    struct fastdiv_values n_hvx_div;
};

static inline bool htp_ops_context_set_n_hvx(struct htp_ops_context * octx, uint32_t n_hvx) {
    if (n_hvx == 0 || n_hvx > octx->ctx->n_hvx) return false;
    octx->n_hvx     = n_hvx;
    octx->n_hvx_div = init_fastdiv_values(n_hvx);
    return true;
}
static inline void htp_ops_context_set_status(struct htp_ops_context * octx, int status) {
    octx->status = status;
}
static inline void htp_mdev_group_barrier(struct htp_ops_context * octx) { (void) octx; }
#endif

#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#endif
EOF

cat > "$TMP/sim_globals.c" << 'EOF'
#include <stdint.h>
uint64_t  g_sim_dma_read_bytes  = 0;
uint64_t  g_sim_dma_write_bytes = 0;
uint8_t * g_sim_vtcm_lo         = 0;
uint8_t * g_sim_vtcm_hi         = 0;
int htp_gather_rows(void * octx, const void * src, const void * idx, const void * p, uint32_t nhvx) {
    (void) octx; (void) src; (void) idx; (void) p; (void) nhvx;
    return -1;
}
EOF

for ARCH in $ARCHS; do
    echo "================ Testing GET_ROWS & Transpose suite on Hexagon $ARCH ================"
    ELF="$TMP/test-get-rows-transpose-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" != "v73" ] && [ "$ARCH" != "v75" ]; then
        EXTRA_FLAGS+=(-mllvm -enable-xqf-gen=true)
    fi

    CFLAGS=(
        -mcpu="$ARCH" "-m$ARCH" "-mhvx=$ARCH" -mhvx-length=128B -mhmx
        "${EXTRA_FLAGS[@]}" -fvectorize -O2 -DNDEBUG
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare
        -include "$TMP/stubs/sim-stubs.h"
        -I "$TMP/stubs"
        -I "$HEX_DIR/htp"
        -I "$HEX_DIR"
        -I "$GGML_DIR/src"
        -I "$GGML_DIR/include"
    )

    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/get-rows-ops.c" -o "$TMP/get-rows-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HEX_DIR/htp/cpy-ops.c"      -o "$TMP/cpy-ops-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$TMP/sim_globals.c"          -o "$TMP/sim_globals-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-get-rows-transpose-sim.c" -o "$TMP/test-$ARCH.o"
    "$HBIN/hexagon-clang" "-m$ARCH" "-mhvx=$ARCH" -mhvx-length=128B \
        "$TMP/get-rows-$ARCH.o" "$TMP/cpy-ops-$ARCH.o" "$TMP/sim_globals-$ARCH.o" "$TMP/test-$ARCH.o" \
        -lhexagon -lm -o "$ELF"

    # Disassembly & ISA/spill audit on every new noinline HVX kernel
    python3 - "$ARCH" "$HBIN/hexagon-llvm-objdump" "$TMP/get-rows-$ARCH.o" "$TMP/cpy-ops-$ARCH.o" << 'EOF'
import re, subprocess, sys

arch, objdump, gr_obj, cpy_obj = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

def audit_sym(obj, sym, max_spills, max_frame, allow_qf_from_sf=False):
    dis = subprocess.check_output([objdump, "-d", f"--disassemble-symbols={sym}", obj], text=True)
    if f"<{sym}>:" not in dis:
        raise SystemExit(f"ERROR [{arch}]: missing symbol {sym} in {obj}")
    pkts = dis.count("}")
    if "#0x5082" in dis:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains forbidden #0x5082")
    xqf = len(re.findall(r"xqf32", dis, re.I))
    if xqf != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains XQF32 ({xqf})")
    qf_from_sf = len(re.findall(r"\.qf32\s*=\s*v\d+\.sf\b", dis))
    if not allow_qf_from_sf and qf_from_sf != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains suspicious qf32=sf conversion ({qf_from_sf})")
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
    sp = len(re.findall(r"vmem\(r29", dis))
    af_count = len(re.findall(r"\ballocframe\b", dis))
    df_count = len(re.findall(r"\bdeallocframe\b|\bdealloc_return\b", dis))
    af_hex = next((m.group(1) for m in [re.search(r"allocframe\(#(0x[0-9a-f]+)\)", dis)] if m), "0x0")
    af_val = int(af_hex, 16)
    print(f"  AUDIT [{arch}] {sym:40s}: pkts={pkts:3d} frame={af_hex:6s} sp={sp:2d} cur_qf32={cur_qf32} xqf={xqf}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if sp > max_spills:
        raise SystemExit(f"ERROR [{arch}]: {sym} has HVX stack spill sp={sp} > {max_spills}")
    if af_val > max_frame:
        raise SystemExit(f"ERROR [{arch}]: {sym} allocframe {af_hex} > 0x{max_frame:x}")
    if max_frame == 0 and (af_count != 0 or df_count != 0):
        raise SystemExit(f"ERROR [{arch}]: {sym} must have 0 allocframe/deallocframe (got af={af_count}, df={df_count})")

audit_sym(gr_obj,  "get_rows_read_index_vtcm",                 0, 0)
audit_sym(gr_obj,  "hvx_dequantize_q4_0_4blk_f32_loop",        0, 0x200)
audit_sym(gr_obj,  "hvx_dequantize_q8_0_4blk_f32_loop",        0, 0x200)
audit_sym(gr_obj,  "hvx_dequantize_row_flat_f16_f32_aligned",  0, 0x200)
audit_sym(gr_obj,  "hvx_dequantize_row_flat_f16_f32_unaligned",0, 0x200)
audit_sym(gr_obj,  "hvx_dequantize_row_tiled_q4_0_f32_4k",     0, 0x200)
audit_sym(gr_obj,  "hvx_transpose_32x32_f32_aa",             0, 0x200)
audit_sym(gr_obj,  "get_rows_thread_tiled_grouped",          0, 0x800)
audit_sym(gr_obj,  "get_rows_thread_transpose",              0, 0xf00)
audit_sym(gr_obj,  "get_rows_head_split_f16_chunk",          0, 0x200)
audit_sym(gr_obj,  "get_rows_head_split_f32_to_f16_row",     0, 0x200, allow_qf_from_sf=True)
audit_sym(gr_obj,  "get_rows_head_split_f32_chunk",          0, 0x200)
audit_sym(gr_obj,  "get_rows_head_split_q8_0_chunk",         0, 0x200)
audit_sym(gr_obj,  "get_rows_thread_head_split_f16",         0, 0x800)
audit_sym(cpy_obj, "cpy_thread_transpose",                   4, 0x800)
EOF

    # 1. Functional parity suite
    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all get-rows/transpose sim tests passed on $ARCH$" "$SIM_LOG"; then
        echo "ERROR: functional parity failed on $ARCH" >&2
        exit 1
    fi

    # 2. Real HW-VTCM timing benchmark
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
