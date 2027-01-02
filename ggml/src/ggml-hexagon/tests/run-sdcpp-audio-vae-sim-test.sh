#!/usr/bin/env bash
# Multi-arch Hexagon simulator regression test for vendored sdcpp Audio VAE / 1D-conv
# HTP kernels:
#   - HTP_IM2COL_KERNEL_1D_SINGLE_DMA and HTP_IM2COL_KERNEL_1D_CONV_DMA (vs BLOCKED_DMA)
#   - HTP_MM_KERNEL_HVX_F16_SMALLK (vs HVX_F16_F16_VTCM) + DSP entry rejection checks
#   - HTP_OP_CONV1D (Mode 1/2, non-64B dst_oc_stride, odd OC/OW, dilation) + rejection checks
#   - HTP_OP_DWCONV1D (pad_mode 0/1, stride 1/2, odd ow, x1_mode 0..2, filter_preload 0/1,
#     shared/per-channel filter, non-64B nb[1]) + rejection checks
#   - audit-htp-safety.py --elf (0 ERROR, 0 WARN) on every arch
# Usage: ./run-sdcpp-audio-vae-sim-test.sh [v73 v75 v79 v81]   (default: v81)
set -euo pipefail

ARCHS="${*:-${HVX_ARCH:-v81}}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/android-build-env/hexagon/6.6.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-sdcpp-audio-vae-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    PREP_ARGS=(--repo-root "$REPO_ROOT" --out-dir "$CACHE_DIR" --format path)
    if [[ -n "${SDCPP_SD_DIR:-}" ]]; then
        PREP_ARGS+=(--sd-dir "$SDCPP_SD_DIR")
    fi
    if [[ -n "${SDCPP_GGML_DIR:-}" ]]; then
        PREP_ARGS+=(--ggml-dir "$SDCPP_GGML_DIR")
    fi
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" "${PREP_ARGS[@]}")
fi

SD_HEX_DIR="$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon"
SD_GGML_DIR="$SDCPP_SOURCE_DIR/ggml"
for req in conv1d-ops.c conv1d-ops.h dwconv1d-ops.c dwconv1d-ops.h im2col-ops.c matmul-ops.c; do
    if [[ ! -f "$SD_HEX_DIR/htp/$req" ]]; then
        echo "ERROR: missing $req under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
        exit 1
    fi
done

mkdir -p "$TMP/stubs"
for h in HAP_perf.h HAP_mem.h HAP_ps.h HAP_compute_res.h \
         work-queue.h hmx-queue.h dma-queue.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"
printf "#pragma once\ntypedef void * dspqueue_t;\n" > "$TMP/stubs/dspqueue.h"

cat > "$TMP/stubs/qurt_memory.h" << 'EOF'
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef uintptr_t qurt_addr_t;
enum { QURT_MEM_CACHE_FLUSH = 0, QURT_MEM_CACHE_INVALIDATE = 1, QURT_MEM_CACHE_FLUSH_INVALIDATE = 2, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL = 3 };
enum { QURT_MEM_ICACHE = 0, QURT_MEM_DCACHE = 1 };
static inline int qurt_mem_cache_clean(qurt_addr_t a, size_t s, int op, int t) { (void)a; (void)s; (void)op; (void)t; return 0; }
EOF

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0u; }
EOF
cat > "$TMP/stubs/qurt_thread.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
EOF
cat > "$TMP/stubs/qurt_futex.h" << 'EOF'
#pragma once
static inline void qurt_futex_wake(void * a, int n) { (void)a; (void)n; }
EOF
cat > "$TMP/stubs/sim-stubs.h" << 'EOF'
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void * memalign(size_t alignment, size_t size);
#define HTP_WORK_QUEUE_H
#define HMX_QUEUE_H
#define HTP_DMA_H
#define WORK_QUEUE_MAX_N_THREADS 10
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst; dma_addr_t src; } dma_desc_t;
typedef struct dma_queue_s { dma_desc_t r[256]; uint32_t h, t; } dma_queue;
typedef dma_queue * dma_queue_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
#define dma_make_ptr(dst, src) dma_make_data(dst, src)
static inline uint32_t dma_queue_capacity(dma_queue * q) { (void)q; return 256u; }
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t ds, size_t ss, size_t w, size_t h) {
    for (size_t row = 0; row < h; ++row) {
        if (w > 0) {
            memcpy((uint8_t *)(uintptr_t)d.dst + row * ds,
                   (const uint8_t *)(uintptr_t)d.src + row * ss,
                   w);
        }
    }
    if (q) {
        q->r[q->t & 255u] = d;
        q->t++;
    }
    return true;
}
static inline bool dma_queue_push_ddr_to_vtcm(dma_queue * q, dma_desc_t d, size_t ds, size_t ss, size_t w, size_t h) {
    return dma_queue_push(q, d, ds, ss, w, h);
}
static inline bool dma_queue_push_vtcm_to_ddr(dma_queue * q, dma_desc_t d, size_t ds, size_t ss, size_t w, size_t h) {
    return dma_queue_push(q, d, ds, ss, w, h);
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) {
    dma_desc_t d = { 0, 0 };
    if (q && q->h != q->t) {
        d = q->r[q->h & 255u];
        q->h++;
    }
    return d;
}
static inline dma_desc_t dma_queue_pop_nowait(dma_queue * q) {
    return dma_queue_pop(q);
}
static inline void dma_queue_flush(dma_queue * q) {
    if (q) { q->h = q->t; }
}
typedef struct { uint8_t * base; size_t slot; uint32_t sz; uint32_t idx; } dma_cache_fa;
typedef struct { uint8_t * base; size_t slot; uint32_t sz; } dma_cache_dm;
static inline void dma_cache_fa_init(dma_cache_fa * c, uint8_t * b, size_t s, uint32_t n) { c->base = b; c->slot = s; c->sz = n; c->idx = 0; }
static inline void dma_cache_fa_push(dma_queue * q, dma_cache_fa * c, dma_addr_t src, size_t ds, size_t ss, size_t w, size_t h) { (void)q; (void)c; (void)src; (void)ds; (void)ss; (void)w; (void)h; }
static inline void dma_cache_dm_init(dma_cache_dm * c, uint8_t * b, size_t s, uint32_t n) { c->base = b; c->slot = s; c->sz = n; }
static inline void dma_cache_dm_push(dma_queue * q, dma_cache_dm * c, uint32_t k, dma_addr_t src, size_t ds, size_t ss, size_t w, size_t h) { (void)q; (void)c; (void)k; (void)src; (void)ds; (void)ss; (void)w; (void)h; }
typedef void (*work_queue_func_t)(unsigned int n, unsigned int i, void *);
typedef work_queue_func_t worker_callback_t;
typedef struct work_queue_s * work_queue_t;
static inline bool work_queue_run(work_queue_t q, work_queue_func_t fn, void * d, unsigned int n) {
    (void)q;
    for (unsigned int i = 0; i < n; ++i) {
        fn(n, i, d);
    }
    return true;
}
#define worker_pool work_queue
#define worker_pool_run_func(q, fn, d, n) work_queue_run((q), (fn), (d), (n))
typedef struct hmx_queue_s * hmx_queue_t;
typedef void (*hmx_queue_func_t)(void * data);
typedef struct { hmx_queue_func_t fn; void * data; } hmx_queue_desc_t;
static inline hmx_queue_desc_t hmx_queue_make_desc(hmx_queue_func_t fn, void * d) { return (hmx_queue_desc_t){fn, d}; }
static inline void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void)q; (void)d; }
static inline void hmx_queue_pop(hmx_queue_t q) { (void)q; }
static inline void hmx_queue_flush(hmx_queue_t q) { (void)q; }
EOF

for ARCH in $ARCHS; do
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    CFLAGS=(
        -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}"
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-undefined-optimized
        -include "$TMP/stubs/sim-stubs.h"
        -I "$TMP/stubs"
        -I "$SD_HEX_DIR/htp"
        -I "$SD_HEX_DIR"
        -I "$SD_GGML_DIR/src"
        -I "$SD_GGML_DIR/include"
    )
    ELF="$TMP/test-sdcpp-audio-vae-sim-$ARCH"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$SD_HEX_DIR/htp/conv1d-ops.c"   -o "$TMP/conv1d-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$SD_HEX_DIR/htp/dwconv1d-ops.c" -o "$TMP/dwconv1d-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$SD_HEX_DIR/htp/im2col-ops.c"   -o "$TMP/im2col-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$SD_HEX_DIR/htp/matmul-ops.c"   -o "$TMP/matmul-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$SD_HEX_DIR/htp/htp-tensor.c"   -o "$TMP/tensor-$ARCH.o"
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test-sdcpp-audio-vae-sim.c" -o "$TMP/test-$ARCH.o"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" -O3 \
        "$TMP/conv1d-$ARCH.o" "$TMP/dwconv1d-$ARCH.o" "$TMP/im2col-$ARCH.o" \
        "$TMP/matmul-$ARCH.o" "$TMP/tensor-$ARCH.o" "$TMP/test-$ARCH.o" \
        -lhexagon -lm -o "$ELF"

    echo "=== test-sdcpp-audio-vae-sim ($ARCH) ==="
    python3 -B "$HERE/audit-htp-safety.py" --elf "$ELF" --objdump "$HBIN/hexagon-llvm-objdump"

    "$HBIN/hexagon-sim" -m"$ARCH" "$ELF" | tee "$TMP/sim-$ARCH.out"
    grep -q "test-sdcpp-audio-vae-sim (arch=$ARCH): PASS" "$TMP/sim-$ARCH.out"
done
