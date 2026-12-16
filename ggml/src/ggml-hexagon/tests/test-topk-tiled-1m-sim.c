// Multi-arch Hexagon simulator (v73 / v79 / v81) 0-ULP / bit-exact parity test for
// 2-stage tiled exact HTP_OP_TOP_K (>512K / >VTCM ceiling lift in argsort-ops.c).
//
// Verifies:
//   1. Single-row tiled TOP_K (decode path): aligned multi-tile (ne00=32768, k=128)
//   2. Single-row tiled TOP_K with short unaligned tail tile (tail_n < k),
//      heavy tie clusters, -INF, +INF, -0.0f/+0.0f, and NaNs (ne00=24611, k=128)
//   3. Single-row Qwen4 QSA k=2051 tiled TOP_K (ne00=65536, k=2051)
//   4. Multi-row tiled TOP_K (prefill path, rows=3, ne00=24611, k=128)
//   5. All-equal / all -INF / mixed NaN degenerate rows (zero duplicate indices)
//   6. Exact index-set + smallest-index tie-breaking parity against scalar reference.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "argsort-ops.h"

extern int op_top_k(struct htp_ops_context * octx);

static uint8_t * g_vtcm = NULL;
static dma_queue g_dma[8];
static struct htp_context g_ctx;
static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);           \
            g_failures++;                                                                   \
        }                                                                                   \
    } while (0)

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        htp_thread_t th = { &g_dma[i], &g_ctx.trace[i] };
        fn(&th, n_workers, i, data);
    }
}

static void init_ctx(uint32_t n_hvx, size_t vtcm_budget) {
    if (g_vtcm == NULL) {
        const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
        const uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
        g_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
    }
    memset(&g_ctx, 0, sizeof(g_ctx));
    g_ctx.vtcm_base  = g_vtcm;
    g_ctx.vtcm_size  = vtcm_budget;
    g_ctx.n_hvx      = n_hvx;
    g_ctx.n_hvx_div  = init_fastdiv_values(n_hvx);
    g_ctx.mdev.count = 0;
    g_ctx.mdev.idx   = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        g_dma[i].head = 0;
        g_dma[i].tail = 0;
        g_ctx.dma[i]  = &g_dma[i];
    }
}

static uint32_t g_rng = 0x51a7c3d9u;
static uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static uint32_t ref_f32_to_key(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if (u == 0x80000000u) u = 0u; // -0.0f -> +0.0f
    if ((u & 0x7fffffffu) > 0x7f800000u) return 1u; // NaN < -INF
    uint32_t mask = (uint32_t) (((int32_t) u) >> 31) | 0x80000000u;
    return u ^ mask;
}

typedef struct {
    uint32_t key;
    int32_t  idx;
} ref_pair_t;

static int cmp_ref_pair_desc(const void * a, const void * b) {
    const ref_pair_t * pa = (const ref_pair_t *) a;
    const ref_pair_t * pb = (const ref_pair_t *) b;
    if (pa->key != pb->key) {
        return (pa->key > pb->key) ? -1 : 1;
    }
    return (pa->idx < pb->idx) ? -1 : (pa->idx > pb->idx ? 1 : 0);
}

static int cmp_i32_asc(const void * a, const void * b) {
    const int32_t ia = *(const int32_t *) a;
    const int32_t ib = *(const int32_t *) b;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

static void fill_row_pattern(float * dst, uint32_t ne00, int pattern, uint32_t row_idx) {
    for (uint32_t i = 0; i < ne00; ++i) {
        uint32_t r = next_u32();
        if (pattern == 0) {
            // Smooth random distribution
            dst[i] = ((float) ((int32_t) (r >> 8) - 0x00800000)) * 1e-4f;
        } else if (pattern == 1) {
            // Stress ties, -INF, +INF, -0.0f/+0.0f, NaN, and strong values in the tail tile
            uint32_t mod = r % 37u;
            if (mod == 0u) {
                dst[i] = -INFINITY;
            } else if (mod == 1u) {
                dst[i] = NAN;
            } else if (mod == 2u) {
                dst[i] = -0.0f;
            } else if (mod == 3u) {
                dst[i] = +0.0f;
            } else if (mod == 4u) {
                dst[i] = 7.5f; // heavy tie cluster near boundary
            } else if (mod == 5u && i + 64u >= ne00) {
                dst[i] = 1e9f; // ensure short tail tile wins top slots!
            } else {
                dst[i] = (float) ((int32_t) (r % 23u) - 11);
            }
        } else {
            // Degenerate: all -INF except a handful of NaNs and +0.0f
            if (i % 1009u == row_idx) {
                dst[i] = NAN;
            } else if (i % 4093u == row_idx) {
                dst[i] = 0.0f;
            } else {
                dst[i] = -INFINITY;
            }
        }
    }
}

static void run_tiled_case(
        const char * name,
        uint32_t     ne00,
        uint32_t     nrows,
        uint32_t     k,
        uint32_t     n_hvx_max,
        size_t       vtcm_budget,
        int          pattern) {
    struct htp_sort_vtcm_layout L;
    const bool solved = htp_sort_solve_layout(&L, ne00, nrows, k, n_hvx_max, vtcm_budget, /*is_top_k=*/true);
    CHECK(solved, "%s: htp_sort_solve_layout failed", name);
    CHECK(L.tiled_mode == 1u, "%s: expected tiled_mode=1 got %u", name, (unsigned) L.tiled_mode);
    CHECK(L.total_bytes <= vtcm_budget, "%s: layout %zu > vtcm %zu", name, L.total_bytes, vtcm_budget);
    if (!solved || !L.tiled_mode) {
        return;
    }

    init_ctx(n_hvx_max, vtcm_budget);

    const size_t src_bytes = (size_t) ne00 * nrows * sizeof(float);
    const size_t dst_bytes = (size_t) k * nrows * sizeof(int32_t);
    float *   src_buf = (float *)   memalign(128, (src_bytes + 127u) & ~(size_t) 127u);
    int32_t * dst_buf = (int32_t *) memalign(128, (dst_bytes + 127u) & ~(size_t) 127u);
    CHECK(src_buf != NULL && dst_buf != NULL, "%s: OOM allocating buffers", name);
    if (!src_buf || !dst_buf) {
        free(src_buf);
        free(dst_buf);
        return;
    }
    memset(dst_buf, 0xCC, dst_bytes);

    for (uint32_t r = 0; r < nrows; ++r) {
        fill_row_pattern(src_buf + (size_t) r * ne00, ne00, pattern, r);
    }

    struct htp_tensor src0;
    struct htp_tensor dst;
    memset(&src0, 0, sizeof(src0));
    memset(&dst,  0, sizeof(dst));
    src0.data  = (uint64_t) (uintptr_t) src_buf;
    src0.type  = HTP_TYPE_F32;
    src0.ne[0] = ne00;
    src0.ne[1] = nrows;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = sizeof(float);
    src0.nb[1] = ne00 * sizeof(float);
    src0.nb[2] = nrows * src0.nb[1];
    src0.nb[3] = src0.nb[2];

    dst.data  = (uint64_t) (uintptr_t) dst_buf;
    dst.type  = HTP_TYPE_I32;
    dst.ne[0] = k;
    dst.ne[1] = nrows;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(int32_t);
    dst.nb[1] = k * sizeof(int32_t);
    dst.nb[2] = nrows * dst.nb[1];
    dst.nb[3] = dst.nb[2];

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &g_ctx;
    octx.src[0] = &src0;
    octx.dst    = &dst;
    octx.op_params[0] = (int32_t) k;

    struct htp_sort_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx         = L.n_hvx;
    kp.order         = 1u; // DESC
    kp.is_top_k      = 1u;
    kp.chunk_elems   = L.chunk_elems;
    kp.n_chunks      = L.n_chunks;
    kp.vtcm_size     = (uint32_t) L.total_bytes;
    kp.merge_elems   = L.merge_elems;
    kp.n_slots       = L.n_slots;
    kp.div_ne01      = init_fastdiv_values(nrows);
    kp.div_ne01_ne02 = init_fastdiv_values(nrows);
    kp.tiled_mode    = L.tiled_mode;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    uint64_t c0 = hexagon_sim_read_pcycles();
    const int rc = op_top_k(&octx);
    uint64_t c1 = hexagon_sim_read_pcycles();

    CHECK(rc == HTP_STATUS_OK, "%s: op_top_k returned %d", name, rc);
    for (uint32_t i = 0; i < 8; ++i) {
        CHECK(g_dma[i].head == g_dma[i].tail, "%s: DMA queue %u unbalanced", name, (unsigned) i);
    }

    // Scalar exact reference verification per row
    ref_pair_t * ref = (ref_pair_t *) malloc((size_t) ne00 * sizeof(ref_pair_t));
    int32_t * ref_set = (int32_t *) malloc((size_t) k * sizeof(int32_t));
    int32_t * got_set = (int32_t *) malloc((size_t) k * sizeof(int32_t));
    CHECK(ref && ref_set && got_set, "%s: OOM allocating ref buffers", name);

    uint32_t mismatches = 0;
    if (ref && ref_set && got_set && rc == HTP_STATUS_OK) {
        for (uint32_t r = 0; r < nrows; ++r) {
            const float *   row_src = src_buf + (size_t) r * ne00;
            const int32_t * row_dst = dst_buf + (size_t) r * k;
            for (uint32_t i = 0; i < ne00; ++i) {
                ref[i].key = ref_f32_to_key(row_src[i]);
                ref[i].idx = (int32_t) i;
            }
            qsort(ref, ne00, sizeof(ref_pair_t), cmp_ref_pair_desc);
            for (uint32_t j = 0; j < k; ++j) {
                ref_set[j] = ref[j].idx;
                got_set[j] = row_dst[j];
                if (row_dst[j] < 0 || (uint32_t) row_dst[j] >= ne00) {
                    mismatches++;
                }
            }
            qsort(ref_set, k, sizeof(int32_t), cmp_i32_asc);
            qsort(got_set, k, sizeof(int32_t), cmp_i32_asc);
            for (uint32_t j = 0; j < k; ++j) {
                if (got_set[j] != ref_set[j]) {
                    if (mismatches < 5u) {
                        printf("  mismatch %s row=%u pos=%u got=%d (key=%08x) exp=%d (key=%08x)\n",
                               name, (unsigned) r, (unsigned) j,
                               (int) got_set[j],
                               (unsigned) ((got_set[j] >= 0 && (uint32_t) got_set[j] < ne00) ? ref_f32_to_key(row_src[got_set[j]]) : 0u),
                               (int) ref_set[j], (unsigned) ref_f32_to_key(row_src[ref_set[j]]));
                    }
                    mismatches++;
                }
            }
        }
    }
    CHECK(mismatches == 0u, "%s: %u exact index-set mismatches", name, (unsigned) mismatches);
    printf("TiledTopK [%s]: ne00=%u rows=%u k=%u tiles=%ux%u nhvx=%u vtcm=%zuB pcycles=%llu mismatches=%u\n",
           name, (unsigned) ne00, (unsigned) nrows, (unsigned) k,
           (unsigned) L.n_chunks, (unsigned) L.chunk_elems, (unsigned) L.n_hvx,
           L.total_bytes, (unsigned long long) (c1 - c0), (unsigned) mismatches);

    free(ref);
    free(ref_set);
    free(got_set);
    free(src_buf);
    free(dst_buf);
}

int main(void) {
    printf("=== 2-Stage Tiled Exact HTP_OP_TOP_K Sim Suite (HVX_ARCH=v%d, HW 4MiB VTCM) ===\n", __HVX_ARCH__);

    run_tiled_case("SingleRow_32K_k128_smooth",      32768u, 1u,  128u, 4u, 192u << 10, 0);
    run_tiled_case("SingleRow_24611_shortTail_ties", 24611u, 1u,  128u, 4u, 192u << 10, 1);
    run_tiled_case("SingleRow_64K_k2051_QSA",        65536u, 1u, 2051u, 4u, 384u << 10, 1);
    run_tiled_case("MultiRow_r3_24611_shortTail",    24611u, 3u,  128u, 4u, 192u << 10, 1);
    run_tiled_case("SingleRow_16400_allNegInf_NaN",  16400u, 1u,  128u, 4u, 192u << 10, 2);

    if (g_failures > 0) {
        printf("FAILED: %d simulator assertions failed\n", g_failures);
        return 1;
    }
    printf("ALL TILED TOP_K SIM TESTS PASSED on v%d (0 failures)\n", __HVX_ARCH__);
    return 0;
}
