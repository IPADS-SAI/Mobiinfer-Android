#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <qurt.h>

#include "dma-queue.h"
#include "htp-trace.h"
#include "work-queue.h"
#include "hmx-queue.h"
#include "upscale-ops.c"

static uint32_t g_rng = 0x2468ace1u;

static float rand_f32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float) (int32_t) (g_rng >> 8) / 8388608.0f) - 1.0f;
}

static double ref_bicubic_w1(double x) {
    const double a = -0.75;
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
}

static double ref_bicubic_w2(double x) {
    const double a = -0.75;
    return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
}

static void ref_bicubic_weights(double x, double w[4]) {
    w[0] = ref_bicubic_w2(x + 1.0);
    w[1] = ref_bicubic_w1(x);
    w[2] = ref_bicubic_w1(1.0 - x);
    w[3] = ref_bicubic_w2(2.0 - x);
}

static void ref_upscale_bicubic_f64(
    const float * src,
    float * dst,
    uint32_t src_x,
    uint32_t src_y,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t channels,
    float inv_sf0_f,
    float inv_sf1_f,
    float pixel_offset_f
) {
    const double inv_sf0      = (double) inv_sf0_f;
    const double inv_sf1      = (double) inv_sf1_f;
    const double pixel_offset = (double) pixel_offset_f;

    static double  wx_lut[256][4];
    static int32_t ix_lut[256][4];
    for (uint32_t ox = 0; ox < dst_x; ++ox) {
        const float xf = ((float) ox + pixel_offset_f) * inv_sf0_f - pixel_offset_f;
        const int32_t x0 = (int32_t) floorf(xf);
        ref_bicubic_weights((double) (xf - (float) x0), wx_lut[ox]);
        for (int k = 0; k < 4; ++k) {
            ix_lut[ox][k] = clamp_i32(x0 - 1 + k, 0, (int32_t) src_x - 1);
        }
    }
    static double  wy_lut[256][4];
    static int32_t iy_lut[256][4];
    for (uint32_t oy = 0; oy < dst_y; ++oy) {
        const float yf = ((float) oy + pixel_offset_f) * inv_sf1_f - pixel_offset_f;
        const int32_t y0 = (int32_t) floorf(yf);
        ref_bicubic_weights((double) (yf - (float) y0), wy_lut[oy]);
        for (int k = 0; k < 4; ++k) {
            iy_lut[oy][k] = clamp_i32(y0 - 1 + k, 0, (int32_t) src_y - 1);
        }
    }

    for (uint32_t c = 0; c < channels; ++c) {
        const float * s_plane = src + (size_t) c * src_x * src_y;
        float * d_plane       = dst + (size_t) c * dst_x * dst_y;
        for (uint32_t oy = 0; oy < dst_y; ++oy) {
            const float * r0 = s_plane + (size_t) iy_lut[oy][0] * src_x;
            const float * r1 = s_plane + (size_t) iy_lut[oy][1] * src_x;
            const float * r2 = s_plane + (size_t) iy_lut[oy][2] * src_x;
            const float * r3 = s_plane + (size_t) iy_lut[oy][3] * src_x;
            const double wy0 = wy_lut[oy][0];
            const double wy1 = wy_lut[oy][1];
            const double wy2 = wy_lut[oy][2];
            const double wy3 = wy_lut[oy][3];
            for (uint32_t ox = 0; ox < dst_x; ++ox) {
                const int32_t * ix = ix_lut[ox];
                const double  * wx = wx_lut[ox];
                const double v0 = (double) r0[ix[0]] * wx[0] + (double) r0[ix[1]] * wx[1] +
                                  (double) r0[ix[2]] * wx[2] + (double) r0[ix[3]] * wx[3];
                const double v1 = (double) r1[ix[0]] * wx[0] + (double) r1[ix[1]] * wx[1] +
                                  (double) r1[ix[2]] * wx[2] + (double) r1[ix[3]] * wx[3];
                const double v2 = (double) r2[ix[0]] * wx[0] + (double) r2[ix[1]] * wx[1] +
                                  (double) r2[ix[2]] * wx[2] + (double) r2[ix[3]] * wx[3];
                const double v3 = (double) r3[ix[0]] * wx[0] + (double) r3[ix[1]] * wx[1] +
                                  (double) r3[ix[2]] * wx[2] + (double) r3[ix[3]] * wx[3];
                d_plane[(size_t) oy * dst_x + ox] = (float) (v0 * wy0 + v1 * wy1 + v2 * wy2 + v3 * wy3);
            }
        }
    }
}

#define MAX_ELEMS     (4u * 128u * 128u + 256u)
#define VTCM_BUF_SIZE (2u * 1024u * 1024u)
#define DDR_SPAD_SIZE (512u * 1024u)

static float g_src_buf[MAX_ELEMS] __attribute__((aligned(128)));
static float g_dst_buf[MAX_ELEMS] __attribute__((aligned(128)));
static float g_ref_buf[MAX_ELEMS] __attribute__((aligned(128)));
static uint8_t g_ddr_spad[DDR_SPAD_SIZE] __attribute__((aligned(128)));

static uint8_t * map_hw_vtcm(void) {
    static uint8_t * s_vtcm = NULL;
    if (!s_vtcm) {
        const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
        const uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
        s_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
    }
    return s_vtcm;
}

static int run_bicubic_case(
    uint32_t src_x,
    uint32_t src_y,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t channels,
    bool align_corners,
    uint32_t force_chunk_rows,
    int bench_iters,
    float * out_max_diff,
    double * out_avg_comp_cycles
) {
    const size_t src_n = (size_t) src_x * src_y * channels;
    const size_t dst_n = (size_t) dst_x * dst_y * channels;

    for (size_t i = 0; i < src_n; ++i) {
        g_src_buf[i] = rand_f32() * 4.0f;
    }
    for (size_t i = src_n; i < src_n + 128u; ++i) {
        g_src_buf[i] = NAN;
    }

    const float sentinel = -98765.4321f;
    for (size_t i = 0; i < dst_n; ++i) {
        g_dst_buf[i] = -1.0f;
    }
    for (size_t i = dst_n; i < dst_n + 128u; ++i) {
        g_dst_buf[i] = sentinel;
    }

    uint8_t * vtcm_buf = map_hw_vtcm();

    float sf0 = (float) dst_x / (float) src_x;
    float sf1 = (float) dst_y / (float) src_y;
    float pixel_offset = 0.5f;
    if (align_corners) {
        pixel_offset = 0.0f;
        if (dst_x > 1 && src_x > 1) {
            sf0 = (float) (dst_x - 1) / (float) (src_x - 1);
        }
        if (dst_y > 1 && src_y > 1) {
            sf1 = (float) (dst_y - 1) / (float) (src_y - 1);
        }
    }

    const float inv_sf0 = 1.0f / sf0;
    const float inv_sf1 = 1.0f / sf1;

    if (bench_iters == 0) {
        ref_upscale_bicubic_f64(g_src_buf, g_ref_buf, src_x, src_y, dst_x, dst_y, channels,
                                inv_sf0, inv_sf1, pixel_offset);
    }

    struct htp_upscale_vtcm_layout layout;
    uint32_t dst_nrows_per_chunk = 0;
    if (!htp_upscale_solve_layout(&layout, src_x, src_y, dst_x, dst_y, inv_sf1, 0.0f, 1u,
                                  VTCM_BUF_SIZE, &dst_nrows_per_chunk)) {
        printf("FAIL solve_layout %ux%u -> %ux%u\n",
               (unsigned) src_x, (unsigned) src_y, (unsigned) dst_x, (unsigned) dst_y);
        return 1;
    }
    if (force_chunk_rows > 0 && force_chunk_rows < dst_nrows_per_chunk) {
        dst_nrows_per_chunk = force_chunk_rows;
        htp_upscale_vtcm_layout_build(&layout, src_x, src_y, dst_x, dst_y,
                                      dst_nrows_per_chunk, inv_sf1, 0.0f, 1u);
    }

    // Poison active VTCM layout (plus 4 KiB guard) with NaN bytes to catch uninitialized slack reads.
    if (bench_iters == 0) {
        const size_t poison_bytes = (layout.total_bytes + 4096u < VTCM_BUF_SIZE)
            ? (layout.total_bytes + 4096u) : VTCM_BUF_SIZE;
        memset(vtcm_buf, 0xFF, poison_bytes);
    }

    const uint32_t chunks_per_slice = (dst_y + dst_nrows_per_chunk - 1u) / dst_nrows_per_chunk;
    const uint32_t total_chunks     = channels * chunks_per_slice;

    struct htp_tensor src0 = { 0 };
    src0.data  = (uint64_t) (uintptr_t) g_src_buf;
    src0.type  = HTP_TYPE_F32;
    src0.ne[0] = src_x;
    src0.ne[1] = src_y;
    src0.ne[2] = channels;
    src0.ne[3] = 1u;
    src0.nb[0] = sizeof(float);
    src0.nb[1] = src_x * sizeof(float);
    src0.nb[2] = src_x * src_y * sizeof(float);
    src0.nb[3] = src0.nb[2] * channels;

    struct htp_tensor dst = { 0 };
    dst.data  = (uint64_t) (uintptr_t) g_dst_buf;
    dst.type  = HTP_TYPE_F32;
    dst.ne[0] = dst_x;
    dst.ne[1] = dst_y;
    dst.ne[2] = channels;
    dst.ne[3] = 1u;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = dst_x * sizeof(float);
    dst.nb[2] = dst_x * dst_y * sizeof(float);
    dst.nb[3] = dst.nb[2] * channels;

    struct htp_upscale_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type          = HTP_UPSCALE_KERNEL_BICUBIC;
    kp.mode                 = HTP_UPSCALE_MODE_BICUBIC;
    kp.align_corners        = align_corners ? 1u : 0u;
    kp.antialias            = 0u;
    kp.inv_sf0              = inv_sf0;
    kp.inv_sf1              = inv_sf1;
    kp.inv_sf2              = 1.0f;
    kp.inv_sf3              = 1.0f;
    kp.pixel_offset         = pixel_offset;
    kp.n_hvx                = 1u;
    kp.dst_nrows_per_chunk  = dst_nrows_per_chunk;
    kp.chunks_per_slice     = chunks_per_slice;
    kp.total_chunks         = total_chunks;
    kp.vtcm_size            = (uint32_t) layout.total_bytes;
    kp.div_chunks_per_slice = init_fastdiv_values(chunks_per_slice);
    kp.div_dst_z            = init_fastdiv_values(channels);

    static struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.n_hvx         = 1u;
    hctx.n_hvx_div     = init_fastdiv_values(1u);
    hctx.vtcm_base     = vtcm_buf;
    hctx.vtcm_size     = VTCM_BUF_SIZE;
    hctx.ddr_spad_base = g_ddr_spad;
    hctx.ddr_spad_size = sizeof(g_ddr_spad);
    hctx.mdev.count    = 1u;

    struct htp_ops_context octx;
    htp_ops_context_reset(&octx, &hctx);
    octx.src[0] = &src0;
    octx.dst    = &dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    g_sim_comp_cycles = 0;
    const int st = op_upscale(&octx);
    if (st != HTP_STATUS_OK) {
        printf("FAIL op_upscale status=%d on %ux%u -> %ux%u\n",
               st, (unsigned) src_x, (unsigned) src_y, (unsigned) dst_x, (unsigned) dst_y);
        return 1;
    }

    if (bench_iters == 0) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < dst_n; ++i) {
            if (isnan(g_dst_buf[i]) || isinf(g_dst_buf[i])) {
                printf("FAIL NaN/Inf at idx=%zu (%ux%u -> %ux%u ac=%d)\n",
                       i, (unsigned) src_x, (unsigned) src_y, (unsigned) dst_x, (unsigned) dst_y, (int) align_corners);
                return 1;
            }
            const float d = fabsf(g_dst_buf[i] - g_ref_buf[i]);
            if (d > max_diff) {
                max_diff = d;
            }
        }
        for (size_t i = dst_n; i < dst_n + 128u; ++i) {
            if (g_dst_buf[i] != sentinel) {
                printf("FAIL sentinel clobbered at idx=%zu (%ux%u -> %ux%u)\n",
                       i, (unsigned) src_x, (unsigned) src_y, (unsigned) dst_x, (unsigned) dst_y);
                return 1;
            }
        }
        if (max_diff > 1e-5f) {
            printf("FAIL parity max_diff=%.3e > 1e-5 (%ux%u -> %ux%u ac=%d)\n",
                   max_diff, (unsigned) src_x, (unsigned) src_y, (unsigned) dst_x, (unsigned) dst_y, (int) align_corners);
            return 1;
        }

        if (out_max_diff) {
            *out_max_diff = max_diff;
        }
    } else if (out_avg_comp_cycles) {
        uint64_t total_cyc = 0;
        for (int it = 0; it < bench_iters; ++it) {
            g_sim_comp_cycles = 0;
            if (op_upscale(&octx) != HTP_STATUS_OK) {
                return 1;
            }
            total_cyc += g_sim_comp_cycles;
        }
        *out_avg_comp_cycles = (double) total_cyc / (double) bench_iters;
    }
    return 0;
}

int main(int argc, char ** argv) {
    const bool bench_mode = (argc > 1 && strcmp(argv[1], "--bench") == 0);

    struct test_case {
        uint32_t sx, sy, dx, dy, c;
        bool     ac;
        uint32_t chunk_rows;
        bool     bench;
    };

    const struct test_case cases[] = {
        { 24u, 24u,  48u,  48u, 2u, false, 0u, true  },
        { 24u, 24u,  48u,  48u, 1u, true,  0u, false },
        { 32u, 32u,  64u,  64u, 2u, false, 0u, true  },
        { 32u, 32u,  64u,  64u, 1u, true,  0u, false },
        { 37u, 37u,  75u,  75u, 2u, false, 0u, true  },
        { 37u, 37u,  75u,  75u, 1u, true,  0u, false },
        { 64u, 64u, 128u, 128u, 1u, false, 0u, true  },
        { 16u, 16u,  64u,  64u, 2u, false, 0u, true  },
        { 64u, 64u,  32u,  32u, 1u, false, 0u, false },
        { 17u, 13u,  53u,  29u, 2u, false, 0u, false },
        { 17u, 13u,  53u,  29u, 1u, true,  0u, false },
        { 33u, 19u,  67u,  41u, 2u, false, 8u, false },
        {  1u,  1u,  35u,   5u, 1u, false, 0u, false },
        {  5u,  3u,   1u,   1u, 1u, false, 0u, false },
    };

    float global_max_diff = 0.0f;
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);

    for (size_t i = 0; i < n_cases; ++i) {
        const struct test_case * tc = &cases[i];
        if (bench_mode && !tc->bench) {
            continue;
        }
        float md = 0.0f;
        double avg_cyc = 0.0;
        if (run_bicubic_case(tc->sx, tc->sy, tc->dx, tc->dy, tc->c, tc->ac, tc->chunk_rows,
                             bench_mode ? 3 : 0, &md, &avg_cyc) != 0) {
            return 1;
        }
        if (md > global_max_diff) {
            global_max_diff = md;
        }

        if (bench_mode) {
            const double pixels = (double) tc->dx * tc->dy * tc->c;
            printf("  BENCH %2ux%-2u -> %3ux%-3u (C=%u): %10.1f pcycles | %5.2f cyc/px\n",
                   (unsigned) tc->sx, (unsigned) tc->sy, (unsigned) tc->dx, (unsigned) tc->dy,
                   (unsigned) tc->c, avg_cyc, avg_cyc / pixels);
        }
    }

    if (bench_mode) {
        printf("PASS: bench complete on v%d\n", __HVX_ARCH__);
    } else {
        printf("ALL %zu bicubic upscale cases PASSED (0 NaN/Inf, sentinel intact, max_diff=%.2e)\n",
               n_cases, global_max_diff);
    }
    return 0;
}
