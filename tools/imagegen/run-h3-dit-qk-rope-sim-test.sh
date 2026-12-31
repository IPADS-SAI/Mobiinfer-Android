#!/usr/bin/env bash
# Hexagon simulator parity, 40-bit DMA64 descriptor verification, and negative
# guard test for the fused DiT attention projection epilogue
# (HTP_MM_EPI_DIT_QK_ROPE_V_F16, matmul-ops.c).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)

SDCPP_DIR=""
SD_DIR=""
GGML_DIR_OVERRIDE=""
ARCHS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --sdcpp-dir)
            SDCPP_DIR="$2"
            shift 2
            ;;
        --sd-dir)
            SD_DIR="$2"
            shift 2
            ;;
        --ggml-dir)
            GGML_DIR_OVERRIDE="$2"
            shift 2
            ;;
        *)
            ARCHS+=("$1")
            shift
            ;;
    esac
done

if [ -z "${HEXAGON_TOOLS_ROOT:-}" ]; then
    if [ -f "$HOME/android-build-env/env.sh" ]; then
        # shellcheck disable=SC1091
        source "$HOME/android-build-env/env.sh"
    fi
fi
HBIN="${HEXAGON_TOOLS_ROOT:?HEXAGON_TOOLS_ROOT must be set}/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

if [ ${#ARCHS[@]} -eq 0 ]; then
    ARCHS=(v79 v81)
    if [ -d "$HEXAGON_TOOLS_ROOT/Tools/target/hexagon/lib/v85" ]; then
        ARCHS+=(v85)
    else
        echo "NOTE: Hexagon Tools at $HEXAGON_TOOLS_ROOT lacks v85 target libs; running sim on (v79 v81). v85 descriptor & host gating are verified by ggml/src/ggml-hexagon/tests/run-memory-policy-test.sh."
    fi
fi

for ARCH in "${ARCHS[@]}"; do
    if [ ! -d "$HEXAGON_TOOLS_ROOT/Tools/target/hexagon/lib/$ARCH" ]; then
        echo "ERROR: requested Hexagon arch $ARCH is not supported by $HEXAGON_TOOLS_ROOT" >&2
        exit 1
    fi
done

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-qk-norm-dma64-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# Ubuntu 24.04+ ships libncurses.so.6 while Hexagon Tools 19.x hexagon-sim links libncurses.so.5.
if ldd "$HBIN/hexagon-sim" 2>/dev/null | grep -q "libncurses.so.5 => not found"; then
    for cand in /usr/lib/x86_64-linux-gnu/libncurses.so.6 /lib/x86_64-linux-gnu/libncurses.so.6; do
        if [ -r "$cand" ]; then
            mkdir -p "$TMP/simlib"
            ln -s "$cand" "$TMP/simlib/libncurses.so.5"
            export LD_LIBRARY_PATH="$TMP/simlib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            break
        fi
    done
fi

if [ -z "$SDCPP_DIR" ]; then
    if [ -d "$REPO_ROOT/.sdcpp-src/ggml/src/ggml-hexagon/htp" ]; then
        SDCPP_DIR="$REPO_ROOT/.sdcpp-src"
    elif [ -d "$REPO_ROOT/../sdcpp-dev/src/ggml/src/ggml-hexagon/htp" ]; then
        SDCPP_DIR="$REPO_ROOT/../sdcpp-dev/src"
    fi
fi
if [ -z "$SDCPP_DIR" ]; then
    PREP_ARGS=(--repo-root "$REPO_ROOT" --out-dir "$TMP/sdcpp" --format path)
    if [ -n "$SD_DIR" ]; then
        PREP_ARGS+=(--sd-dir "$SD_DIR")
    fi
    if [ -n "$GGML_DIR_OVERRIDE" ]; then
        PREP_ARGS+=(--ggml-dir "$GGML_DIR_OVERRIDE")
    fi
    SDCPP_DIR="$("$HERE/prepare-sdcpp" "${PREP_ARGS[@]}")"
fi

HTP_DIR="$SDCPP_DIR/ggml/src/ggml-hexagon/htp"
HEX_DIR="$SDCPP_DIR/ggml/src/ggml-hexagon"
GGML_DIR="$SDCPP_DIR/ggml"

mkdir -p "$TMP/stubs"
cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_compute_res.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0 = 0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0u; }
static inline int qurt_futex_wake(void * addr, int n) { (void) addr; (void) n; return 0; }
static inline int qurt_futex_wait(void * addr, unsigned int val) { (void) addr; (void) val; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h qurt_futex.h; do
    printf '#pragma once\n#include "qurt.h"\n' > "$TMP/stubs/$h"
done
printf '#pragma once\ntypedef void * dspqueue_t;\n' > "$TMP/stubs/dspqueue.h"

cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

#include "hex-profile.h"

#ifndef HTP_DMA_H
#define HTP_DMA_H
#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif
#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_STRIDE   0xFFFFu
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
#else
#define DMA_MAX_2D_STRIDE   0x00FFFFFFu
#define DMA_MAX_2D_ROW_SIZE 0x00FFFFFFu
#endif
#define DMA_MAX_NROWS    0xFFFFu
#define DMA_MAX_SIZE_24B 0x00FFFFFFu

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

typedef struct dma_queue_s {
    dma_data ring[256];
    uint32_t head;
    uint32_t tail;
} dma_queue;
typedef dma_queue * dma_queue_t;
typedef int dma_cache_dm;
typedef int dma_cache_fa;

void sim_dma_record(size_t bytes);
void sim_dma_record_src(dma_addr_t src);

static inline dma_data dma_make_data_impl(dma_addr_t dst, dma_addr_t src) {
    dma_data d = { dst, src };
    return d;
}
#define dma_make_data(dst, src) dma_make_data_impl((dma_addr_t) (dst), (dma_addr_t) (src))

static inline bool dma_queue_empty(dma_queue * q) {
    return !q || q->head == q->tail;
}
static inline bool dma_queue_push(dma_queue * q, dma_data d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    sim_dma_record_src(d.src);
    const uintptr_t src_ptr = (uintptr_t) (d.src & 0xFFFFFFFFULL);
    const uintptr_t dst_ptr = (uintptr_t) (d.dst & 0xFFFFFFFFULL);
    for (size_t h = 0; h < height; ++h) {
        if (width > 0) {
            memcpy((uint8_t *) dst_ptr + h * dst_stride,
                   (const uint8_t *) src_ptr + h * src_stride,
                   width);
        }
    }
    sim_dma_record(width * height);
    if (q) {
        q->ring[q->tail & 255u] = d;
        q->tail++;
    }
    return true;
}
static inline dma_data dma_queue_pop(dma_queue * q) {
    dma_data d = { 0, 0 };
    if (q && q->head != q->tail) {
        d = q->ring[q->head & 255u];
        q->head++;
    }
    return d;
}
static inline dma_data dma_queue_pop_nowait(dma_queue * q) { return dma_queue_pop(q); }
static inline void dma_queue_flush(dma_queue * q) { if (q) q->head = q->tail; }
#endif

#ifndef HTP_THREAD_H
#define HTP_THREAD_H
typedef struct {
    dma_queue *               dma_q;
    struct htp_thread_trace * trace;
} htp_thread_t;
#endif

#include "work-queue.h"

#ifndef HMX_QUEUE_H
#define HMX_QUEUE_H
typedef void (*hmx_queue_func)(void *);
struct hmx_queue_desc {
    hmx_queue_func func;
    void *         data;
    atomic_uint    done;
};
struct hmx_queue_s { int dummy; };
typedef struct hmx_queue_s * hmx_queue_t;
static inline struct hmx_queue_desc hmx_queue_make_desc(hmx_queue_func func, void * data) {
    struct hmx_queue_desc d = { func, data, 0 };
    return d;
}
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d);
void hmx_queue_pop(hmx_queue_t q);
void hmx_queue_flush(hmx_queue_t q);
#endif
EOF

# Companion test verifying real sdcpp dma-queue.h 40-bit vs 32-bit 2D descriptor
# encoding for all 4 (w_q, w_k) pairs matching matmul-ops.c (w_q/w_k = 512 B).
cat > "$TMP/test_dma_desc.c" << 'EOF'
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "dma-queue.h"

static struct htp_thread_trace g_tr;

// Unused fallback symbols only linked if >16MB contiguous/2D fallback is called
bool dma_queue_push_fallback_contig(dma_queue * q, dma_data ddata, size_t size) {
    (void) q; (void) ddata; (void) size; return false;
}
bool dma_queue_push_fallback_2d(dma_queue * q, dma_data ddata, size_t ds, size_t ss, size_t rs, size_t nr) {
    (void) q; (void) ddata; (void) ds; (void) ss; (void) rs; (void) nr; return false;
}

static dma_descriptor_2d g_descs[16] __attribute__((aligned(64)));
static dma_data          g_data[16];
static uint8_t           g_vtcm_dummy[1024] __attribute__((aligned(128)));
static uint8_t           g_src_wq[512]      __attribute__((aligned(128)));
static uint8_t           g_src_wk[512]      __attribute__((aligned(128)));

static void reset_ring(dma_ring * r, dma_queue * q) {
    memset(g_descs, 0, sizeof(g_descs));
    memset(r, 0, sizeof(*r));
    r->desc     = g_descs;
    r->tail     = &g_descs[15];
    r->data     = g_data;
    r->capacity = 16;
    r->idx_mask = 15;
    r->trace    = &g_tr;
    memset(q, 0, sizeof(*q));
    q->ring0    = r;
}

int main(void) {
    dma_ring r;
    dma_queue q;
    reset_ring(&r, &q);

    const size_t w_bytes = 128u * sizeof(float); // 512 B (MOSS head_dim=128)
    const uint32_t wq_lo = (uint32_t) (uintptr_t) g_src_wq;
    const uint32_t wk_lo = (uint32_t) (uintptr_t) g_src_wk;
    const uint32_t dst_q = (uint32_t) (uintptr_t) g_vtcm_dummy;
    const uint32_t dst_k = (uint32_t) (uintptr_t) (g_vtcm_dummy + 512);

#if __HVX_ARCH__ > 79
    const struct {
        const char * name;
        dma_addr_t   wq;
        dma_addr_t   wk;
        uint32_t     wq_type;
        uint32_t     wq_hi;
        uint32_t     wk_type;
        uint32_t     wk_hi;
    } cases[4] = {
        { "both-high",   (0x2AULL << 32) | wq_lo, (0x3CULL << 32) | wk_lo, 10u, 0x2Au, 10u, 0x3Cu },
        { "only-Q-high", (0x2AULL << 32) | wq_lo, (uint64_t) wk_lo,        10u, 0x2Au,  9u, 0x00u },
        { "only-K-high", (uint64_t) wq_lo,        (0x3CULL << 32) | wk_lo,  9u, 0x00u, 10u, 0x3Cu },
        { "both-low",    (uint64_t) wq_lo,        (uint64_t) wk_lo,         9u, 0x00u,  9u, 0x00u },
    };
    for (int i = 0; i < 4; ++i) {
        reset_ring(&r, &q);
        if (!dma_queue_push(&q, dma_make_data(g_vtcm_dummy, cases[i].wq), 512, 0, w_bytes, 1) ||
            !dma_queue_push(&q, dma_make_data(g_vtcm_dummy + 512, cases[i].wk), 512, 0, w_bytes, 1)) {
            printf("FAIL [v%d %s]: dma_queue_push returned false\n", __HVX_ARCH__, cases[i].name);
            return 1;
        }
        const dma_descriptor_2d * dq = &g_descs[0];
        const dma_descriptor_2d * dk = &g_descs[1];
        if (dq->desc_size != 1 || dq->desc_type != cases[i].wq_type ||
            dq->src != wq_lo || dq->src_upper != cases[i].wq_hi ||
            dq->dst != dst_q || dq->dst_upper != 0u ||
            dq->row_size != w_bytes || dq->nrows_lo != 1u || dq->nrows_hi != 0u) {
            printf("FAIL [v%d %s w_q]: size=%u type=%u src=0x%x hi=0x%x dst=0x%x dhi=0x%x row=%u\n",
                   __HVX_ARCH__, cases[i].name, (unsigned) dq->desc_size, (unsigned) dq->desc_type,
                   (unsigned) dq->src, (unsigned) dq->src_upper, (unsigned) dq->dst,
                   (unsigned) dq->dst_upper, (unsigned) dq->row_size);
            return 1;
        }
        if (dk->desc_size != 1 || dk->desc_type != cases[i].wk_type ||
            dk->src != wk_lo || dk->src_upper != cases[i].wk_hi ||
            dk->dst != dst_k || dk->dst_upper != 0u ||
            dk->row_size != w_bytes || dk->nrows_lo != 1u || dk->nrows_hi != 0u) {
            printf("FAIL [v%d %s w_k]: size=%u type=%u src=0x%x hi=0x%x dst=0x%x dhi=0x%x row=%u\n",
                   __HVX_ARCH__, cases[i].name, (unsigned) dk->desc_size, (unsigned) dk->desc_type,
                   (unsigned) dk->src, (unsigned) dk->src_upper, (unsigned) dk->dst,
                   (unsigned) dk->dst_upper, (unsigned) dk->row_size);
            return 1;
        }
    }
    printf("PASS [v%d real dma-queue.h]: all 4 (w_q, w_k) combos (both-high/only-Q/only-K/both-low) verified\n",
           __HVX_ARCH__);
#else
    if (!dma_queue_push(&q, dma_make_data(g_vtcm_dummy, (dma_addr_t) wq_lo), 512, 0, w_bytes, 1) ||
        !dma_queue_push(&q, dma_make_data(g_vtcm_dummy + 512, (dma_addr_t) wk_lo), 512, 0, w_bytes, 1)) {
        printf("FAIL [v%d]: dma_queue_push returned false\n", __HVX_ARCH__);
        return 1;
    }
    if (g_descs[0].desc_size != 1 || g_descs[0].desc_type != 9 ||
        g_descs[0].src != wq_lo || g_descs[0].dst != dst_q || g_descs[0].row_size != w_bytes ||
        g_descs[1].desc_size != 1 || g_descs[1].desc_type != 9 ||
        g_descs[1].src != wk_lo || g_descs[1].dst != dst_k || g_descs[1].row_size != w_bytes) {
        printf("FAIL [v%d desc]: unexpected 32-bit descriptor\n", __HVX_ARCH__);
        return 1;
    }
    printf("PASS [v%d real dma-queue.h]: 32-bit desc_type=9 (w_q=0x%x w_k=0x%x row_size=%u)\n",
           __HVX_ARCH__, (unsigned) wq_lo, (unsigned) wk_lo, (unsigned) w_bytes);
#endif
    return 0;
}
EOF

for ARCH in "${ARCHS[@]}"; do
    echo "================ Testing MUL_MAT_QK_NORM DMA64 on Hexagon $ARCH ================"

    # 1. Real dma-queue.h descriptor test (replace only asm dmlink in temp header copy so sim doesn't require real HW DMA engine)
    DESC_HDR="$TMP/desc_hdr_$ARCH"
    mkdir -p "$DESC_HDR"
    python3 - "$HTP_DIR/dma-queue.h" "$DESC_HDR/dma-queue.h" << 'PYEOF'
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_text(encoding="utf-8")
old = '    asm volatile(" release(%0):at" : : "r"(next));\n    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));'
assert old in src, "expected dmlink asm in dma-queue.h"
Path(sys.argv[2]).write_text(src.replace(old, '    (void)(cur); (void)(next);', 1), encoding="utf-8")
PYEOF

    DESC_ELF="$TMP/test-dma-desc-$ARCH"
    "$HBIN/hexagon-clang" "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -O2 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$DESC_HDR" -I "$TMP/stubs" -I "$HTP_DIR" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$TMP/test_dma_desc.c" -lhexagon -o "$DESC_ELF"
    "$HBIN/hexagon-sim" "-m${ARCH}" "$DESC_ELF" 2>&1 | tee "$TMP/desc-$ARCH.out"
    if grep -q "^FAIL" "$TMP/desc-$ARCH.out" || ! grep -q "^PASS " "$TMP/desc-$ARCH.out"; then
        echo "ERROR: dma-queue.h descriptor test failed on $ARCH" >&2
        exit 1
    fi

    # 2. Full op_matmul_qk_norm parity & negative guard test across head widths.
    # hd=128 (DiT main), hd=64 (nvec=2, non-32-aligned tail=16), hd=32 (nvec=1
    # odd vector store path, tail=0).
    SHAPE_VARIANTS=(
        "hd128:"
        "hd64:-DDIT_HD=64 -DDIT_HALF=24 -DDIT_FORCE_NC_A=128 -DDIT_FORCE_NC_B=64"
        "hd32:-DDIT_HD=32 -DDIT_HALF=16 -DDIT_FORCE_NC_A=64 -DDIT_FORCE_NC_B=32"
    )
    for VAR in "${SHAPE_VARIANTS[@]}"; do
        VNAME="${VAR%%:*}"
        VFLAGS="${VAR#*:}"
        if [ -n "${SIM_VARIANT:-}" ] && [ "${SIM_VARIANT}" != "${VNAME}" ]; then
            continue
        fi
        SIM_ELF="$TMP/test-dit-qk-rope-$VNAME-$ARCH"
        # shellcheck disable=SC2086
        "$HBIN/hexagon-clang" "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -mhmx -O2 -DNDEBUG -fvectorize -flto -mllvm -enable-xqf-gen=true -ffp-contract=off \
            -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
            -I "$TMP/stubs" -I "$HTP_DIR" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
            $VFLAGS "$HERE/h3-v2b-sim-stubs.c" "$HERE/test_h3_dit_qk_rope_sim.c" -lhexagon -lm -o "$SIM_ELF"

        "$HBIN/hexagon-sim" "-m${ARCH}" "$SIM_ELF" 2>&1 | tee "$TMP/sim-$VNAME-$ARCH.out"
        if grep -q "^FAIL" "$TMP/sim-$VNAME-$ARCH.out" || ! grep -q "^PASS: test_h3_dit_qk_rope_sim" "$TMP/sim-$VNAME-$ARCH.out"; then
            if grep -q "CRASH" "$TMP/sim-$VNAME-$ARCH.out"; then
                ADDR=$(grep -m1 "elr=" "$TMP/sim-$VNAME-$ARCH.out" | sed -E 's/.*elr=([0-9a-f]+).*/0x\1/')
                echo "ADDR2LINE elr=$ADDR"; "$HBIN/hexagon-addr2line" -f -e "$SIM_ELF" "$ADDR" || true
                ADDR2=$(grep -m1 " pc=" "$TMP/sim-$VNAME-$ARCH.out" | sed -E 's/.* pc=([0-9a-f]+).*/0x\1/')
                echo "ADDR2LINE pc=$ADDR2"; "$HBIN/hexagon-addr2line" -f -e "$SIM_ELF" "$ADDR2" || true
            fi
            echo "ERROR: test_h3_dit_qk_rope_sim ($VNAME) failed on $ARCH" >&2
            exit 1
        fi
    done
done
