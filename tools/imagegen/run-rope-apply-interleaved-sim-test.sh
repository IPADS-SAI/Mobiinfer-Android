#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v75 / v79 / v81) production -O2 parity,
# full-operation op_rope_apply() DMA/tiling/stride regression, sentinel,
# 0-spill disassembly audit, and scalar-vs-HVX cycle benchmark for
# interleaved ROPE_APPLY (patches/sdcpp/htp-core/overlays/ggml/src/ggml-hexagon/htp/rope-apply-ops.{c,h}).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)

SDCPP_DIR=""
ARCHS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --sdcpp-dir)
            SDCPP_DIR="$2"
            shift 2
            ;;
        *)
            ARCHS+=("$1")
            shift
            ;;
    esac
done

if [ ${#ARCHS[@]} -eq 0 ]; then
    ARCHS=(v73 v75 v79 v81)
fi

if [ -z "${HEXAGON_TOOLS_ROOT:-}" ]; then
    if [ -f "$HOME/android-build-env/env.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/android-build-env/env.sh"
    fi
fi
HBIN="${HEXAGON_TOOLS_ROOT:?HEXAGON_TOOLS_ROOT must be set}/Tools/bin"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-rope-apply-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [ -n "${HEXAGON_SIM_LIB_DIR:-}" ] && [ -d "$HEXAGON_SIM_LIB_DIR" ]; then
    export LD_LIBRARY_PATH="$HEXAGON_SIM_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if ldd "$HBIN/hexagon-sim" 2>/dev/null | grep -q "libncurses.so.5 => not found"; then
    for cand in /usr/lib/x86_64-linux-gnu/libncurses.so.6 /lib/x86_64-linux-gnu/libncurses.so.6; do
        if [ -r "$cand" ]; then
            mkdir -p "$TMP/simlib"
            ln -sf "$cand" "$TMP/simlib/libncurses.so.5"
            export LD_LIBRARY_PATH="$TMP/simlib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            break
        fi
    done
fi

if [ -z "$SDCPP_DIR" ]; then
    SDCPP_DIR="$("$HERE/prepare-sdcpp" --repo-root "$REPO_ROOT" --out-dir "$TMP/sdcpp" --format path)"
fi

HTP_DIR="$SDCPP_DIR/ggml/src/ggml-hexagon/htp"
HEX_DIR="$SDCPP_DIR/ggml/src/ggml-hexagon"
GGML_DIR="$SDCPP_DIR/ggml"

mkdir -p "$TMP/stubs" "$TMP/sut"
cp "$HTP_DIR/rope-apply-ops.h" "$HTP_DIR/rope-apply-ops.c" "$TMP/sut/"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef unsigned int qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0; }
static inline int qurt_futex_wake(void * addr, int n) { (void) addr; (void) n; return 0; }
static inline int qurt_futex_wait(void * addr, unsigned int val) { (void) addr; (void) val; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h qurt_futex.h HAP_perf.h HAP_compute_res.h; do
    echo '#pragma once' > "$TMP/stubs/$h"
    echo '#include "qurt.h"' >> "$TMP/stubs/$h"
done
printf "#pragma once\n#include <stdint.h>\ntypedef void * dspqueue_t;\n" > "$TMP/stubs/dspqueue.h"
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"

# Bounds- and FIFO-checked 2D strided DMA simulator preempting htp/dma-queue.h
# via HTP_DMA_H so op_rope_apply() executes end-to-end on hexagon-sim.
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#ifndef HTP_DMA_H
#define HTP_DMA_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint64_t dma_addr_t;

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

typedef struct dma_queue_s {
    dma_data   ring[64];
    uint32_t   head;
    uint32_t   tail;
    uint32_t   push_count;
    uint32_t   pop_count;
    uint32_t   oob_errors;
    uintptr_t  src_lo, src_hi;
    uintptr_t  dst_lo, dst_hi;
    uintptr_t  vtcm_lo, vtcm_hi;
} dma_queue;

typedef dma_queue * dma_queue_t;

static inline void sim_dma_init(dma_queue * q,
                                const void * src, size_t src_len,
                                const void * dst, size_t dst_len,
                                const void * vtcm, size_t vtcm_len) {
    memset(q, 0, sizeof(*q));
    q->src_lo  = (uintptr_t) src;  q->src_hi  = q->src_lo  + src_len;
    q->dst_lo  = (uintptr_t) dst;  q->dst_hi  = q->dst_lo  + dst_len;
    q->vtcm_lo = (uintptr_t) vtcm; q->vtcm_hi = q->vtcm_lo + vtcm_len;
}

static inline bool sim_dma_in_range(uintptr_t addr, size_t len, uintptr_t lo, uintptr_t hi) {
    return len == 0u || (addr >= lo && addr <= hi && len <= (hi - addr));
}

static inline dma_data dma_make_data_impl(dma_addr_t dst, dma_addr_t src) {
    dma_data d = { dst, src };
    return d;
}

#define dma_make_data(dst, src) \
    dma_make_data_impl((dma_addr_t) (uintptr_t) (dst), (dma_addr_t) (uintptr_t) (src))

static inline bool dma_queue_push(dma_queue * q, dma_data d,
                                  size_t dst_stride, size_t src_stride,
                                  size_t row_size, size_t nrows) {
    for (size_t r = 0; r < nrows; ++r) {
        const uintptr_t s_addr = (uintptr_t) d.src + r * src_stride;
        const uintptr_t d_addr = (uintptr_t) d.dst + r * dst_stride;
        const bool src_ok = sim_dma_in_range(s_addr, row_size, q->src_lo, q->src_hi) ||
                            sim_dma_in_range(s_addr, row_size, q->vtcm_lo, q->vtcm_hi);
        const bool dst_ok = sim_dma_in_range(d_addr, row_size, q->dst_lo, q->dst_hi) ||
                            sim_dma_in_range(d_addr, row_size, q->vtcm_lo, q->vtcm_hi);
        if (!src_ok || !dst_ok) {
            q->oob_errors++;
            return false;
        }
        if (row_size > 0u) {
            memcpy((void *) d_addr, (const void *) s_addr, row_size);
        }
    }
    q->ring[q->tail & 63u] = d;
    q->tail++;
    q->push_count++;
    return true;
}

static inline dma_data dma_queue_pop(dma_queue * q) {
    dma_data d = { 0, 0 };
    if (q->head != q->tail) {
        d = q->ring[q->head & 63u];
        q->head++;
        q->pop_count++;
    } else {
        q->oob_errors++;
    }
    return d;
}
#endif /* HTP_DMA_H */
EOF

# Multi-thread synchronous work_queue_run preempting htp/work-queue.h via HTP_WORK_QUEUE_H.
cat > "$TMP/stubs/work-queue.h" << 'EOF'
#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*work_queue_func_t)(unsigned int n, unsigned int i, void *);
struct work_queue_s;
typedef struct work_queue_s * work_queue_t;
#define WORK_QUEUE_MAX_N_THREADS 10

static inline bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    (void) q;
    for (unsigned int ith = 0; ith < n; ++ith) {
        func(n, ith, data);
    }
    return true;
}
#endif /* HTP_WORK_QUEUE_H */
EOF

for ARCH in "${ARCHS[@]}"; do
    ELF="$TMP/test-rope-apply-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ]; then
        EXTRA_FLAGS+=(-mhmx -mllvm -enable-xqf-gen=true)
    fi

    echo "================ Testing interleaved ROPE_APPLY on Hexagon $ARCH ================"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -fvectorize -O2 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
        -I "$TMP/sut" -I "$TMP/stubs" -I "$HTP_DIR" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test_rope_apply_interleaved_sim.c" -lhexagon -lm -o "$ELF"

    for sym in rope_pack_mat2x2 \
               rope_apply_row_interleaved_f32_hvx_a \
               rope_apply_row_interleaved_f32_hvx \
               rope_apply_row_interleaved_f16_hvx; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        pkts=$(echo "$d" | grep -c "}" || true)
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        cur_qf=$(echo "$d" | grep -c "\.cur.*qf32" || true)
        bad_const=$(echo "$d" | grep -c "#0x5082" || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed -E 's/.*allocframe\((#0x[0-9a-f]+)\).*/\1/' || true)
        [ -z "$alloc" ] && alloc="none"
        printf "  AUDIT [%s] %-38s: pkts=%3d frame=%-6s vmem=%2d cur_qf32=%d bad5082=%d\n" \
            "$ARCH" "$sym" "$pkts" "$alloc" "$spills" "$cur_qf" "$bad_const"
        if [ "$pkts" -eq 0 ]; then
            echo "ERROR: $sym missing in $ELF" >&2
            exit 1
        fi
        if [ "$spills" -ne 0 ]; then
            echo "ERROR: $sym has $spills HVX stack spills on $ARCH (expected 0)" >&2
            exit 1
        fi
        if [ "$bad_const" -ne 0 ]; then
            echo "ERROR: $sym contains #0x5082 on $ARCH" >&2
            exit 1
        fi
        if [ "${ARCH#v}" -lt 81 ] && [ "$cur_qf" -ne 0 ]; then
            echo "ERROR: $sym has $cur_qf .cur qf32 packets on $ARCH (<v81)" >&2
            exit 1
        fi
    done

    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF" | tee "$SIM_LOG"
    if ! grep -q "ROPE_APPLY_INTERLEAVED_SIM: ALL PASS" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim did not report ALL PASS on $ARCH" >&2
        exit 1
    fi
done
