#!/usr/bin/env bash
# Host-only unit test runner for vendored sdcpp Hexagon HTP 64B dcache range,
# dirty-overlap helpers, and htp-tensor.c multi-thread flush / eviction paths.
# No Hexagon SDK, DSP, or device is touched; only host C/C++ compilers are needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-sdcpp-dcache.XXXXXX")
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

SD_HTP_DIR="$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/htp"
for req in htp-dcache.h htp-ctx.h htp-tensor.c hex-common.h; do
    if [[ ! -f "$SD_HTP_DIR/$req" ]]; then
        echo "run-sdcpp-htp-dcache-test: missing $req under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
        exit 1
    fi
done

mkdir -p "$TMP/stubs" "$TMP/sut"
cp "$SD_HTP_DIR/htp-tensor.c" "$SD_HTP_DIR/htp-ctx.h" "$TMP/sut/"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
typedef uintptr_t qurt_addr_t;
EOF

cat > "$TMP/stubs/qurt_memory.h" << 'EOF'
#pragma once
#include <stddef.h>
#include "qurt.h"
#define QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL 1
#define QURT_MEM_DCACHE 1
void host_dcache_on_flush_all(void);
static inline int qurt_mem_cache_clean(qurt_addr_t addr, size_t size, int opcode, int type) {
    (void) addr; (void) size; (void) opcode; (void) type;
    host_dcache_on_flush_all();
    return 0;
}
EOF

cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void) 0)
EOF

cat > "$TMP/stubs/dspqueue.h" << 'EOF'
#pragma once
typedef void * dspqueue_t;
EOF

cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
typedef void * dma_queue_t;
EOF

cat > "$TMP/stubs/hmx-queue.h" << 'EOF'
#pragma once
typedef void * hmx_queue_t;
EOF

cat > "$TMP/stubs/hex-profile.h" << 'EOF'
#pragma once
#include <stdint.h>
#define HTP_TRACE_EVT_L2FLUSH 1
struct htp_thread_trace { int dummy; };
static inline void htp_trace_event_start(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
static inline void htp_trace_event_stop(struct htp_thread_trace * tr, int evt, uint16_t info) {
    (void) tr; (void) evt; (void) info;
}
EOF

cat > "$TMP/stubs/work-queue.h" << 'EOF'
#pragma once
#include <stdbool.h>
typedef void (*work_queue_func_t)(unsigned int n, unsigned int i, void *);
typedef void * work_queue_t;
static inline bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    (void) q;
    for (unsigned int ith = 0; ith < n; ++ith) {
        func(n, ith, data);
    }
    return true;
}
EOF

cat > "$TMP/stubs/hex-utils.h" << 'EOF'
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "hex-common.h"

#define HEX_L2_BLOCK_SIZE          (HEX_L2_LINE_SIZE * 4)
#define HEX_L2_FLUSH_WQ_THRESHOLD  (4 * 1024)
#define HEX_L2_FLUSH_ALL_THRESHOLD (4 * 1024 * 1024)

void host_dcache_on_flush_line(uint32_t line_addr);

static inline void hex_l2fetch_block(const void * addr, size_t size) {
    (void) addr; (void) size;
}

static inline void hex_l2flush(void * addr, size_t size) {
    if (size == 0) {
        return;
    }
    uint32_t s = 0;
    uint32_t n_lines = 0;
    hex_dcache_line_range((uint32_t) (uintptr_t) addr, (uint32_t) size, &s, &n_lines);
    for (uint32_t k = 0; k < n_lines; ++k) {
        host_dcache_on_flush_line(s + k * HEX_DCACHE_LINE_SIZE);
    }
}
EOF

cat > "$TMP/sut/host-driver.c" << 'EOF'
#include <string.h>
#include <qurt.h>
#include "htp-tensor.h"
#include "htp-dcache.h"
#include "htp-ctx.h"

static struct htp_context g_host_ctx;

void host_htp_ctx_init(uint32_t n_threads) {
    memset(&g_host_ctx, 0, sizeof(g_host_ctx));
    g_host_ctx.n_threads     = n_threads;
    g_host_ctx.n_threads_div = init_fastdiv_values(n_threads);
}

void host_htp_ctx_set_dirty_slot(uint32_t idx, uint32_t start, uint32_t end) {
    if (idx < HTP_MAX_DIRTY_RANGES) {
        g_host_ctx.dirty_ranges[idx].start = start;
        g_host_ctx.dirty_ranges[idx].end   = end;
    }
}

void host_htp_ctx_get_dirty_slot(uint32_t idx, uint32_t * start_out, uint32_t * end_out) {
    if (idx < HTP_MAX_DIRTY_RANGES) {
        *start_out = g_host_ctx.dirty_ranges[idx].start;
        *end_out   = g_host_ctx.dirty_ranges[idx].end;
    } else {
        *start_out = 0;
        *end_out   = 0;
    }
}

void host_htp_flush_dirty_ranges(void) {
    htp_flush_dirty_ranges(&g_host_ctx);
}

void host_htp_tensor_dirty_all(const struct htp_tensor * const * tensors, uint32_t n) {
    htp_tensor_dirty_all(&g_host_ctx, tensors, n);
}

void host_htp_tensor_flush_all(const struct htp_tensor * const * tensors, uint32_t n) {
    htp_tensor_flush_all(&g_host_ctx, tensors, n);
}
EOF

"$CC" -std=c11 -O2 -Wall -Wextra -Werror ${CFLAGS:-} \
    -I "$TMP/stubs" -I "$TMP/sut" -I "$SD_HTP_DIR" \
    -c "$TMP/sut/htp-tensor.c" -o "$TMP/htp-tensor.o"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror ${CFLAGS:-} \
    -I "$TMP/stubs" -I "$TMP/sut" -I "$SD_HTP_DIR" \
    -c "$TMP/sut/host-driver.c" -o "$TMP/host-driver.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror ${CXXFLAGS:-} \
    -I "$SD_HTP_DIR" \
    -c "$HERE/test-sdcpp-htp-dcache.cpp" -o "$TMP/test-sdcpp-htp-dcache.o"

"$CXX" -std=c++17 -O2 ${CXXFLAGS:-} ${LDFLAGS:-} \
    "$TMP/test-sdcpp-htp-dcache.o" "$TMP/htp-tensor.o" "$TMP/host-driver.o" \
    -o "$TMP/test-sdcpp-htp-dcache"

"$TMP/test-sdcpp-htp-dcache"
