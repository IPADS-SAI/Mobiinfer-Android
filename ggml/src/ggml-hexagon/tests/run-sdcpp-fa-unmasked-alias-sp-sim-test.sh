#!/usr/bin/env bash
# Multi-arch Hexagon simulator regression test for vendored sdcpp HMX FlashAttention
# AliasSP (in-place S===P), direct interleaved 4-way exact poly6 Softmax, pair-parallel
# multi-thread merge, Clang-19 XQF CFG PHI safety, and PR #631 tail-masking compatibility.
# Usage: ./run-sdcpp-fa-unmasked-alias-sp-sim-test.sh [v73 v75 v79 v81]   (default: v81)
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

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-sdcpp-fa-alias-sim.XXXXXX")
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
if [[ ! -f "$SD_HEX_DIR/htp/flash-attn-ops.c" || ! -f "$SD_HEX_DIR/htp/hvx-exp.h" ]]; then
    echo "ERROR: missing sdcpp HTP sources under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

if grep -n "c + 64 < kv_rows" "$SD_HEX_DIR/htp/flash-attn-ops.c"; then
    echo "ERROR: stale 'c + 64 < kv_rows' loop remains in sdcpp flash-attn-ops.c" >&2
    exit 1
fi
if grep -n "0x5082" "$SD_HEX_DIR/htp/hvx-exp.h" | grep -v '^[0-9]*:[[:space:]]*//'; then
    echo "ERROR: raw qf16 0x5082 constant remains in sdcpp hvx-exp.h" >&2
    exit 1
fi

mkdir -p "$TMP/stubs"
for h in HAP_perf.h HAP_mem.h HAP_ps.h HAP_compute_res.h qurt_memory.h \
         work-queue.h hmx-queue.h dma-queue.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"
printf "#pragma once\ntypedef void * dspqueue_t;\n" > "$TMP/stubs/dspqueue.h"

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
#include <string.h>
#define HTP_WORK_QUEUE_H
#define HMX_QUEUE_H
#define HTP_DMA_H
#define DMA_MAX_2D_ROW_SIZE 0xFFFFu
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst; dma_addr_t src; } dma_desc_t;
typedef struct dma_queue_s { dma_desc_t r[256]; uint32_t h, t; } dma_queue;
typedef dma_queue * dma_queue_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline uint32_t dma_queue_capacity(dma_queue * q) { (void)q; return 256u; }
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t ds, size_t ss, size_t w, size_t h) {
    (void)q; (void)d; (void)ds; (void)ss; (void)w; (void)h;
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) { (void)q; return (dma_desc_t){0, 0}; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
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
    (void)q; (void)fn; (void)d; (void)n;
    return true;
}
typedef struct hmx_queue_s * hmx_queue_t;
typedef void (*hmx_queue_func_t)(void * data);
typedef struct { hmx_queue_func_t fn; void * data; } hmx_queue_desc_t;
static inline hmx_queue_desc_t hmx_queue_make_desc(hmx_queue_func_t fn, void * d) { return (hmx_queue_desc_t){fn, d}; }
static inline void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void)q; (void)d; }
static inline void hmx_queue_pop(hmx_queue_t q) { (void)q; }
EOF

for ARCH in $ARCHS; do
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    ELF="$TMP/test-sdcpp-fa-unmasked-alias-sp-sim-$ARCH"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-undefined-optimized \
        -I "$TMP/stubs" \
        -I "$SD_HEX_DIR/htp" \
        -I "$SD_HEX_DIR" \
        -I "$SD_GGML_DIR/src" \
        -I "$SD_GGML_DIR/include" \
        "$HERE/test-sdcpp-fa-unmasked-alias-sp-sim.c" -lhexagon -lm \
        -o "$ELF"

    vq=$("$HBIN/hexagon-llvm-objdump" -d "$ELF" | grep -c "##\?0x5082\b" || true)
    vspills=$("$HBIN/hexagon-llvm-objdump" -d "$ELF" | awk '/<fa_sfm_nomask_direct_rows>:/,/^$/' | grep -cE 'vmem\((r29|r30)' || true)
    echo "=== test-sdcpp-fa-unmasked-alias-sp-sim ($ARCH) [disasm #0x5082=$vq vspills=$vspills] ==="
    if [ "$vq" -gt 0 ]; then
        echo "ERROR ($ARCH): found $vq raw qf16 #0x5082 loads in $ELF" >&2
        exit 1
    fi
    if [ "$vspills" -gt 0 ]; then
        echo "ERROR ($ARCH): found $vspills HVX stack spills in fa_sfm_nomask_direct_rows" >&2
        exit 1
    fi
    python3 -B "$HERE/audit-htp-safety.py" --elf "$ELF" --objdump "$HBIN/hexagon-llvm-objdump"

    "$HBIN/hexagon-sim" -m"$ARCH" "$ELF" | tee "$TMP/sim-$ARCH.out"
    grep -q "test-sdcpp-fa-unmasked-alias-sp-sim (arch=$ARCH): PASS" "$TMP/sim-$ARCH.out"
done
