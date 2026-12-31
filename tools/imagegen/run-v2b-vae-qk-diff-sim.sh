#!/usr/bin/env bash
# Differential Hexagon simulator test: fused VAE QKV epilogue (mode 5) vs the
# unfused production op chain (op_matmul+ADD, op_unary RMS_NORM, op_rope_apply,
# op_cpy casts), compiled with the production DSP flags.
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
    ARCHS=(v79)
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
    if [ -z "$SD_DIR" ] && [ -d "$HOME/env/sdcpp-submodules/stable-diffusion.cpp" ]; then
        SD_DIR="$HOME/env/sdcpp-submodules/stable-diffusion.cpp"
    fi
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
#include <stdio.h>
#include <stdlib.h>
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
#define DMA_SAFE_CHUNK_SIZE 0x00F00000u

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
static inline uint32_t dma_queue_depth(dma_queue * q) { return q ? (uint32_t) (q->tail - q->head) : 0u; }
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

for ARCH in "${ARCHS[@]}"; do
    echo "================ VAE QKV fused-vs-unfused differential on Hexagon $ARCH ================"
    OBJ="$TMP/obj-$ARCH"
    mkdir -p "$OBJ"
    CFLAGS=("-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -mhmx -O2 -DNDEBUG -g
            -fvectorize -flto -mllvm -enable-xqf-gen=true
            -I "$TMP/stubs" -I "$HTP_DIR" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include")
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test_v2b_vae_qk_diff_mm_wrap.c" -o "$OBJ/mm_wrap.o" || exit 1
    "$HBIN/hexagon-clang" "${CFLAGS[@]}" -c "$HERE/test_v2b_vae_qk_diff_sim.c"     -o "$OBJ/main.o"    || exit 1
    PCFLAGS=("${CFLAGS[@]}" -include "$TMP/stubs/sim-stubs.h")
    "$HBIN/hexagon-clang" "${PCFLAGS[@]}" -c "$HTP_DIR/unary-ops.c"                -o "$OBJ/unary.o"   || exit 1
    "$HBIN/hexagon-clang" "${PCFLAGS[@]}" -c "$HTP_DIR/cpy-ops.c"                  -o "$OBJ/cpy.o"     || exit 1
    "$HBIN/hexagon-clang" "${PCFLAGS[@]}" -c "$HTP_DIR/rope-apply-ops.c"           -o "$OBJ/rope.o"    || exit 1
    "$HBIN/hexagon-clang" "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -mhmx -O2 -flto -fvectorize -mllvm -enable-xqf-gen=true \
        "$OBJ/mm_wrap.o" "$OBJ/main.o" "$OBJ/unary.o" "$OBJ/cpy.o" "$OBJ/rope.o" -lhexagon -lm -o "$TMP/test-diff-$ARCH" || exit 1
    "$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test-diff-$ARCH" > "$TMP/sim-$ARCH.out" 2>&1 || true
    grep -E "^(RUN|NOTE|PASS|FAIL|FAILED|ERROR)" "$TMP/sim-$ARCH.out" || true
    if grep -q "^FAIL" "$TMP/sim-$ARCH.out" || ! grep -q "^PASS: test_v2b_vae_qk_diff_sim" "$TMP/sim-$ARCH.out"; then
        echo "ERROR: test_v2b_vae_qk_diff_sim failed on $ARCH" >&2
        exit 1
    fi
done
