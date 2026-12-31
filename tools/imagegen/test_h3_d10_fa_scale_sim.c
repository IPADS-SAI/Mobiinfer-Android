// Hexagon simulator bit-exactness test for the fused FLASH_ATTN_EXT output
// post-SCALE (HTP_FA_FLAG_O_SCALE stored in the m1 slot). Exercises the
// production HMX F32 output store (fa_o_store_thread_f32) from
// flash-attn-ops.c: fused store-with-scale must equal the unfused store
// followed by the standalone SCALE kernel helper (hvx_scale_offset_f32).

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sim-stubs.h"
#include "flash-attn-ops.c"

void sim_dma_record(size_t bytes) { (void) bytes; }
void sim_dma_record_src(dma_addr_t src) { (void) src; }

#define MAX_ROWS 48
#define MAX_DV   128
#define GUARD_FLOATS 32

static __fp16 g_tile[4 * 32 * 128] __attribute__((aligned(4096)));
static float  g_dst[GUARD_FLOATS + MAX_ROWS * MAX_DV + GUARD_FLOATS] __attribute__((aligned(128)));
static float  g_ref[GUARD_FLOATS + MAX_ROWS * MAX_DV + GUARD_FLOATS] __attribute__((aligned(128)));

static uint32_t g_rng = 0x9e3779b9u;
static inline uint32_t xorshift32(void) { uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x; return x; }
static inline uint16_t f16_bits_from_float(float f) { __fp16 h = (__fp16) f; uint16_t b; memcpy(&b, &h, 2); return b; }

static void init_tile(int rows, int dv, int dv_pad) {
    memset(g_tile, 0, sizeof(g_tile));
    const int n_col_groups = (dv + 31) / 32;
    for (int r = 0; r < rows; ++r) {
        const int r0 = r / 32;
        const int r1 = r % 32;
        const int p  = r1 / 2;
        const int lane_row = r1 % 2;
        for (int c = 0; c < dv_pad; ++c) {
            uint16_t bits = 0;
            if (c < dv) {
                const int cg = c / 32;
                const int cc = c % 32;
                float v;
                if (c < 6) {
                    static const uint32_t spbits[6] = { 0x0000u, 0x8000u, 0x7c00u, 0xfc00u, 0x7e01u, 0x7c01u };
                    uint16_t b = (uint16_t) spbits[c];
                    bits = b;
                    (void) v;
                } else {
                    v = ((float) ((int) (xorshift32() % 2001) - 1000)) * 0.03125f;
                    bits = f16_bits_from_float(v);
                }
                (void) cg;
                // Store into the HMX tile buffer: per 32-col group 1024 f16,
                // row pair p has 64 f16 interleaved [row0 c0, row1 c0, ...].
                __fp16 * base = g_tile + (size_t) cg * 1024u + (size_t) p * 64u;
                base[2 * cc + lane_row] = (__fp16) 0; // placeholder; overwritten below via bits
                uint16_t * ub = (uint16_t *) base;
                ub[2 * cc + lane_row] = bits;
            }
        }
    }
    (void) n_col_groups;
}

static void run_store(struct hmx_fa_context * factx, float * dstbuf, int rows, int dv, bool with_scale, float scale) {
    struct htp_ops_context octx;
    struct htp_context ctx;
    memset(&octx, 0, sizeof(octx));
    memset(&ctx, 0, sizeof(ctx));
    octx.ctx = &ctx;
    factx->octx = &octx;
    factx->G = 1;
    factx->DV = (uint32_t) dv;
    factx->DV_pad = (uint32_t) ((dv + 63) / 64 * 64);
    factx->div_G = init_fastdiv_values(1);
    factx->has_o_scale = with_scale;
    factx->o_scale = scale;

    struct htp_tensor dst;
    memset(&dst, 0, sizeof(dst));
    dst.type = HTP_TYPE_F32;
    dst.data = (uint64_t) (uintptr_t) dstbuf;
    dst.ne[0] = (uint32_t) dv; dst.ne[1] = 1; dst.ne[2] = (uint32_t) rows; dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = (uint32_t) (dv * sizeof(float));
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2] * (uint32_t) rows;

    fa_o_store_args_t args;
    memset(&args, 0, sizeof(args));
    args.factx = factx;
    args.dst = &dst;
    args.o_tile_src = g_tile;
    args.q_start = 0;
    args.kv_head = 0;
    args.ib3 = 0;
    args.n_rows_g = (size_t) rows;
    args.rows_per_t = (size_t) rows;
    fa_o_store_thread_f32(1, 0, &args);
}

static int check_case(int rows, int dv, float scale, bool special) {
    (void) special;
    const int dv_pad = (dv + 63) / 64 * 64;
    init_tile(rows, dv, dv_pad);
    for (size_t i = 0; i < sizeof(g_dst) / sizeof(float); ++i) { g_dst[i] = -1234.5f; g_ref[i] = 555.25f; }

    struct hmx_fa_context factx;
    run_store(&factx, g_ref + GUARD_FLOATS, rows, dv, false, 1.0f);
    // Unfused SCALE: production scale helper per row (same qf32 sequence as
    // the standalone SCALE kernel).
    for (int r = 0; r < rows; ++r) {
        float * row = g_ref + GUARD_FLOATS + (size_t) r * (size_t) dv;
        hvx_scale_offset_f32((uint8_t *) row, (const uint8_t *) row, dv, scale, 0.0f);
    }
    run_store(&factx, g_dst + GUARD_FLOATS, rows, dv, true, scale);

    const size_t used = (size_t) rows * (size_t) dv;
    if (memcmp(g_dst + GUARD_FLOATS, g_ref + GUARD_FLOATS, used * sizeof(float)) != 0) {
        for (size_t i = 0; i < used; ++i) {
            if (memcmp(&g_dst[GUARD_FLOATS + i], &g_ref[GUARD_FLOATS + i], 4) != 0) {
                uint32_t a, b; memcpy(&a, &g_dst[GUARD_FLOATS + i], 4); memcpy(&b, &g_ref[GUARD_FLOATS + i], 4);
                printf("FAIL: rows=%d dv=%d scale=%g r=%zu c=%zu got=%08lx exp=%08lx\n",
                       rows, dv, scale, i / (size_t) dv, i % (size_t) dv, (unsigned long) a, (unsigned long) b);
                break;
            }
        }
        return 1;
    }
    for (int i = 0; i < GUARD_FLOATS; ++i) {
        if (g_dst[i] != -1234.5f || g_dst[GUARD_FLOATS + used + i] != -1234.5f) {
            printf("FAIL: canary rows=%d dv=%d\n", rows, dv);
            return 1;
        }
    }
    printf("PASS [v%d] FA store post-scale rows=%d dv=%d scale=%g (bit-exact)\n", __HVX_ARCH__, rows, dv, scale);
    return 0;
}

int main(void) {
    int failures = 0;
    failures += check_case(17, 128, 128.0f, false);
    failures += check_case(37, 128, 32.0f, false);
    failures += check_case(33, 128, 1.7f, false);
    failures += check_case(37, 128, 0.33f, false);
    failures += check_case(17, 72, 128.0f, false);
    failures += check_case(37, 72, 0.33f, false);
    failures += check_case(3, 8, 128.0f, false);
    failures += check_case(37, 64, 128.0f, false);
    if (failures) {
        printf("FAIL: test_h3_d10_fa_scale_sim failures=%d\n", failures);
        return 1;
    }
    printf("PASS: test_h3_d10_fa_scale_sim all cases bit-exact\n");
    return 0;
}
