#!/usr/bin/env bash
# Host-only unit test runner for ggml-hexagon-mem-policy.h (vendored sdcpp ggml).
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-mem-policy.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" \
        --repo-root "$REPO_ROOT" \
        --out-dir "$CACHE_DIR" \
        --format path)
fi

if [[ ! -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-mem-policy.h" || \
      ! -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h" || \
      ! -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-wait.h" ]]; then
    echo "run-memory-policy-test: missing policy/config/wait headers under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
    -I "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon" \
    "$HERE/test-memory-policy.cpp" \
    -o "$TMP/test-memory-policy"

"$TMP/test-memory-policy"

# Also verify real patched sdcpp dma-queue.h 40-bit vs 32-bit 2D descriptor
# encoding on host across v79, v81, and v85 (both-high, only-Q-high,
# only-K-high, and DMA64-off/both-low) with zero Hexagon SDK dependency.
DMA_HDR_SRC="$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/htp/dma-queue.h"
if [[ ! -f "$DMA_HDR_SRC" ]]; then
    echo "run-memory-policy-test: missing dma-queue.h under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

CC=${CC:-cc}
mkdir -p "$TMP/dma_stubs" "$TMP/dma_hdr"
printf '#pragma once\n#define FARF(level, ...) ((void)0)\n' > "$TMP/dma_stubs/HAP_farf.h"
printf '#pragma once\n' > "$TMP/dma_stubs/hexagon_types.h"
printf '#pragma once\n#define HEX_UTILS_H\n' > "$TMP/dma_stubs/hex-utils.h"
cat > "$TMP/dma_stubs/hex-profile.h" << 'EOF'
#pragma once
#define HEX_PROFILE_H
#define HTP_TRACE_EVT_DMA 0
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, int info) {
    (void) tr; (void) evt; (void) info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, int info) {
    (void) tr; (void) evt; (void) info;
}
EOF

python3 - "$DMA_HDR_SRC" "$TMP/dma_hdr/dma-queue.h" << 'PYEOF'
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_text(encoding="utf-8")
repls = [
    ('    asm volatile(" release(%0):at" : : "r"(next));\n    asm volatile(" dmstart(%0)" : : "r"(next));',
     '    (void)(next);'),
    ('    asm volatile(" release(%0):at" : : "r"(next));\n    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));',
     '    (void)(cur); (void)(next);'),
    ('    asm volatile(" %0 = dmpoll" : "=r"(ret) : : "memory");',
     '    ret = 0;'),
    ('    asm volatile(" %0 = dmwait" : "=r"(ret) : : "memory");',
     '    ret = 0;'),
]
for old, new in repls:
    assert old in src, f"expected asm block in dma-queue.h: {old}"
    src = src.replace(old, new, 1)
Path(sys.argv[2]).write_text(src, encoding="utf-8")
PYEOF

cat > "$TMP/test_dma_desc_host.c" << 'EOF'
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "dma-queue.h"

static struct htp_thread_trace g_tr;

bool dma_queue_push_fallback_contig(dma_queue * q, dma_data ddata, size_t size) {
    (void) q; (void) ddata; (void) size; return false;
}
bool dma_queue_push_fallback_2d(dma_queue * q, dma_data ddata, size_t ds, size_t ss, size_t rs, size_t nr) {
    (void) q; (void) ddata; (void) ds; (void) ss; (void) rs; (void) nr; return false;
}

static dma_descriptor_2d g_descs[16];
static dma_data          g_data[16];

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
    const size_t   w_bytes = 128u * sizeof(float); // 512 B (MOSS head_dim=128)
    const uint32_t dst_wq  = 0x08000000u;
    const uint32_t dst_wk  = 0x08000200u;
    const uint32_t wq_lo32 = 0x10001000u;
    const uint32_t wk_lo32 = 0x20002000u;

    dma_ring r;
    dma_queue q;
    reset_ring(&r, &q);

#if __HVX_ARCH__ > 79
    if (sizeof(dma_addr_t) != 8) {
        fprintf(stderr, "FAIL [v%d]: sizeof(dma_addr_t)=%zu expected 8\n", __HVX_ARCH__, sizeof(dma_addr_t));
        return 1;
    }
    const struct {
        const char * name;
        dma_addr_t   wq;
        dma_addr_t   wk;
        uint32_t     wq_type;
        uint32_t     wq_hi;
        uint32_t     wk_type;
        uint32_t     wk_hi;
    } cases[4] = {
        { "both-high",   (0x2AULL << 32) | wq_lo32, (0x3CULL << 32) | wk_lo32, 10u, 0x2Au, 10u, 0x3Cu },
        { "only-Q-high", (0x2AULL << 32) | wq_lo32, (uint64_t) wk_lo32,        10u, 0x2Au,  9u, 0x00u },
        { "only-K-high", (uint64_t) wq_lo32,        (0x3CULL << 32) | wk_lo32,  9u, 0x00u, 10u, 0x3Cu },
        { "both-low",    (uint64_t) wq_lo32,        (uint64_t) wk_lo32,         9u, 0x00u,  9u, 0x00u },
    };
    for (int i = 0; i < 4; ++i) {
        reset_ring(&r, &q);
        if (!dma_queue_push(&q, dma_make_data((dma_addr_t) dst_wq, cases[i].wq), 512, 0, w_bytes, 1) ||
            !dma_queue_push(&q, dma_make_data((dma_addr_t) dst_wk, cases[i].wk), 512, 0, w_bytes, 1)) {
            fprintf(stderr, "FAIL [v%d %s]: dma_queue_push returned false\n", __HVX_ARCH__, cases[i].name);
            return 1;
        }
        const dma_descriptor_2d * dq = &g_descs[0];
        const dma_descriptor_2d * dk = &g_descs[1];
        if (dq->desc_size != 1 || dq->desc_type != cases[i].wq_type ||
            dq->src != wq_lo32 || dq->src_upper != cases[i].wq_hi ||
            dq->dst != dst_wq  || dq->dst_upper != 0u ||
            dq->row_size != w_bytes || dq->nrows_lo != 1u || dq->nrows_hi != 0u) {
            fprintf(stderr, "FAIL [v%d %s w_q]: type=%u hi=0x%x src=0x%x dst=0x%x\n",
                    __HVX_ARCH__, cases[i].name, (unsigned) dq->desc_type, (unsigned) dq->src_upper,
                    (unsigned) dq->src, (unsigned) dq->dst);
            return 1;
        }
        if (dk->desc_size != 1 || dk->desc_type != cases[i].wk_type ||
            dk->src != wk_lo32 || dk->src_upper != cases[i].wk_hi ||
            dk->dst != dst_wk  || dk->dst_upper != 0u ||
            dk->row_size != w_bytes || dk->nrows_lo != 1u || dk->nrows_hi != 0u) {
            fprintf(stderr, "FAIL [v%d %s w_k]: type=%u hi=0x%x src=0x%x dst=0x%x\n",
                    __HVX_ARCH__, cases[i].name, (unsigned) dk->desc_type, (unsigned) dk->src_upper,
                    (unsigned) dk->src, (unsigned) dk->dst);
            return 1;
        }
    }
    printf("test-dma-desc-host (v%d): all 4 (w_q, w_k) descriptor combinations passed\n", __HVX_ARCH__);
#else
    if (sizeof(dma_addr_t) != 4) {
        fprintf(stderr, "FAIL [v%d]: sizeof(dma_addr_t)=%zu expected 4\n", __HVX_ARCH__, sizeof(dma_addr_t));
        return 1;
    }
    if (!dma_queue_push(&q, dma_make_data((dma_addr_t) dst_wq, (dma_addr_t) wq_lo32), 512, 0, w_bytes, 1) ||
        !dma_queue_push(&q, dma_make_data((dma_addr_t) dst_wk, (dma_addr_t) wk_lo32), 512, 0, w_bytes, 1)) {
        fprintf(stderr, "FAIL [v%d]: dma_queue_push returned false\n", __HVX_ARCH__);
        return 1;
    }
    if (g_descs[0].desc_size != 1 || g_descs[0].desc_type != 9 || g_descs[0].src != wq_lo32 ||
        g_descs[1].desc_size != 1 || g_descs[1].desc_type != 9 || g_descs[1].src != wk_lo32) {
        fprintf(stderr, "FAIL [v%d]: unexpected 32-bit descriptor\n", __HVX_ARCH__);
        return 1;
    }
    printf("test-dma-desc-host (v%d): 32-bit desc_type=9 passed\n", __HVX_ARCH__);
#endif
    return 0;
}
EOF

for ARCH_NUM in 79 81 85; do
    "$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wno-pointer-to-int-cast -D__HVX_ARCH__="$ARCH_NUM" \
        -I "$TMP/dma_hdr" -I "$TMP/dma_stubs" \
        "$TMP/test_dma_desc_host.c" \
        -o "$TMP/test-dma-desc-host-v${ARCH_NUM}"
    "$TMP/test-dma-desc-host-v${ARCH_NUM}"
done

if [[ -f "$REPO_ROOT/tools/imagegen/test_sd_graph_cache.cpp" &&       -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-sd-graph-cache.h" ]]; then
    "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror         -I "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon"         "$REPO_ROOT/tools/imagegen/test_sd_graph_cache.cpp"         -o "$TMP/test-sd-graph-cache"
    "$TMP/test-sd-graph-cache"
fi
