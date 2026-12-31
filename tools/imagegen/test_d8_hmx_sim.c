// Hexagon simulator parity test for H3-D8: two-bank double-buffered HMX
// core_dot_chunk_fp16_short using clearing cvt.hf + mxswapacc.
// Runs the real patched kernel asm and compares bit-for-bit against the
// previous single-accumulator :after.hf = acc sequence over many tile shapes
// and value patterns, on v79/v81/v85.

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_types.h>
#include <hexagon_standalone.h>

#include "sim-stubs.h"
#include "hvx-utils.h"

bool work_queue_run_async(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q; (void) fn; (void) data; (void) n_workers;
    return true;
}
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) { (void) q; (void) d; return true; }
void hmx_queue_pop(hmx_queue_t q) { (void) q; }
void hmx_queue_flush(hmx_queue_t q) { (void) q; }
void sim_dma_record(size_t bytes) { (void) bytes; }
void sim_dma_record_src(dma_addr_t src) { (void) src; }

#include "matmul-ops.c"

static __fp16 *g_act, *g_wt, *g_out_ref, *g_out, *g_scales;

static void ref_core_short(__fp16 *restrict output, const __fp16 *restrict activation,
                           const __fp16 *restrict weight, const __fp16 *restrict scales,
                           uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));
    const size_t dot_stride = n_dot_tiles * 1024u;
    const uint32_t range = 2048u * n_dot_tiles - 1u;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * 1024u;
        for (size_t c = 0; c < n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_base), "r"(col_base));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += 1024u;
        }
    }
}

static uint32_t g_rng = 0x2468ace1u;
static inline uint32_t xs32(void) { uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x; return x; }

static void init_vtcm(void) {
    uint32_t ssrv = 0;
    asm volatile(" %0 = ssr\n" : "=r"(ssrv));
    ssrv |= 0x04000000u; /* SSR.XE2: attach HMX coprocessor in standalone sim */
    asm volatile("ssr = %0\n" :: "r"(ssrv));
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *)(uintptr_t)vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t *vt = (uint8_t *)(uintptr_t)vtcm_va;
    memset(vt, 0, 1024 * 1024);
    g_act     = (__fp16 *)(vt + 0);
    g_wt      = (__fp16 *)(vt + 512 * 1024);
    g_out_ref = (__fp16 *)(vt + 768 * 1024);
    g_out     = (__fp16 *)(vt + 840 * 1024);
    g_scales  = (__fp16 *)(vt + 900 * 1024);
    /* hmx_init_column_scales: one v_scale (0x3c00 words) + zero vector */
    uint32_t *sw = (uint32_t *)g_scales;
    for (int i = 0; i < 32; ++i) sw[i] = 0x3c00u;
    for (int i = 32; i < 64; ++i) sw[i] = 0u;
}

static int run_shape(uint32_t nrt, uint32_t nct, uint32_t ndot, int edge_vals) {
    const size_t n_act = (size_t)nrt * ndot * 1024u;
    const size_t n_wt  = (size_t)nct * ndot * 1024u;
    const size_t n_out = (size_t)nrt * nct * 1024u;
    if (n_act > 256u * 1024u || n_wt > 256u * 1024u || n_out > 64u * 1024u) {
        printf("FAIL [shape skip %ux%ux%u]\n", nrt, nct, ndot);
        return 1;
    }
    for (size_t i = 0; i < n_act; ++i) {
        if (edge_vals) {
            const uint16_t specials[] = { 0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xbc00,
                                          0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x3555, 0xb555 };
            uint32_t r = xs32();
            if ((r & 3u) == 0) g_act[i] = *(__fp16 *)&specials[(r >> 2) % (sizeof(specials)/2)];
            else g_act[i] = (__fp16)(((int)(r & 0xffu) - 128) / 256.0f);
        } else {
            g_act[i] = (__fp16)(((int)(xs32() & 0xffu) - 128) / 512.0f);
        }
    }
    for (size_t i = 0; i < n_wt; ++i) {
        if (edge_vals) {
            const uint16_t specials[] = { 0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xbc00,
                                          0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x3555, 0xb555 };
            uint32_t r = xs32();
            if ((r & 3u) == 0) g_wt[i] = *(__fp16 *)&specials[(r >> 2) % (sizeof(specials)/2)];
            else g_wt[i] = (__fp16)(((int)(r & 0xffu) - 128) / 256.0f);
        } else {
            g_wt[i] = (__fp16)(((int)(xs32() & 0xffu) - 128) / 512.0f);
        }
    }
    memset(g_out_ref, 0xA5, n_out * sizeof(__fp16));
    memset(g_out, 0x5A, n_out * sizeof(__fp16));

    ref_core_short(g_out_ref, g_act, g_wt, g_scales, nrt, nct, ndot);
    core_dot_chunk_fp16(g_out, g_act, g_wt, g_scales, nrt, nct, ndot);
    asm volatile("" ::: "memory");

    int bad = 0;
    for (size_t i = 0; i < n_out; ++i) {
        if (*(uint16_t *)&g_out_ref[i] != *(uint16_t *)&g_out[i]) {
            if (bad < 4) {
                printf("  mismatch i=%zu ref=%04x got=%04x\n", i,
                       (unsigned)*(uint16_t *)&g_out_ref[i], (unsigned)*(uint16_t *)&g_out[i]);
            }
            bad++;
        }
    }
    printf("%s v%d shape r=%u c=%u d=%u edge=%d bad=%d/%zu\n",
           bad ? "FAIL" : "PASS", __HVX_ARCH__, nrt, nct, ndot, edge_vals, bad, n_out);
    return bad;
}

int main(void) {
    init_vtcm();
    int failures = 0;
    const struct { uint32_t r, c, d; } shapes[] = {
        { 1, 1, 2 }, { 2, 2, 2 }, { 2, 7, 2 }, { 3, 4, 2 },
        { 1, 3, 1 }, { 2, 1, 1 }, { 3, 5, 3 }, { 1, 2, 4 },
        { 2, 3, 8 }, { 1, 2, 16 }, { 1, 1, 32 }, { 5, 2, 2 },
        { 1, 5, 2 }, { 4, 1, 2 }, { 2, 2, 32 },
    };
    for (size_t i = 0; i < sizeof(shapes)/sizeof(shapes[0]); ++i) {
        failures += run_shape(shapes[i].r, shapes[i].c, shapes[i].d, 0);
    }
    /* edge / special value patterns */
    const struct { uint32_t r, c, d; } edge_shapes[] = {
        { 1, 1, 2 }, { 2, 3, 2 }, { 1, 2, 1 }, { 1, 2, 8 }, { 1, 1, 32 },
    };
    for (size_t i = 0; i < sizeof(edge_shapes)/sizeof(edge_shapes[0]); ++i) {
        failures += run_shape(edge_shapes[i].r, edge_shapes[i].c, edge_shapes[i].d, 1);
    }
    printf("RESULT: %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
