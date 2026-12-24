// Multi-arch Hexagon simulator (v73 / v79 / v81 / v85) bit-exact parity & cycle
// benchmark for Q4_0 / Q4_1(Q4_K) HMX FP16 dequantizers and Q4_0 HVX decode kernels.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "q3k-compact.h"

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"

static uint32_t g_rng = 0x51A7C3E9u;
static inline uint32_t rng_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}

// Reference Q4_0 HMX dequantizer (original vsub + vshuff(-1) + vunpack + Vhf_equals_Vh + Vqf16 path)
__attribute__((noinline))
static void ref_dequantize_tiled_q4_0(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8      = Q6_Vb_vsplat_R(8);
    const uint32_t   stride  = state->aligned_tile_size;
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint8_t * restrict src = state->src + (size_t) t * stride;
        HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector v_sc    = hvx_vmem(src + 512);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        for (int half = 0; half < 2; ++half) {
            const uint8_t * p = src + half * 256;
            HVX_Vector vq0 = hvx_vmem(p + 0);
            HVX_Vector vq1 = hvx_vmem(p + 128);
            HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), i8),
                                                 Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, mask_h4), i8), -1);
            HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), i8),
                                                 Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, mask_h4), i8), -1);
            HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
            HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
            HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
            HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
            hmx_dq_staged_scale_store_8v(dst + half * 8, v_scale, p0, p1, p2, p3);
        }
    }
}

// Reference Q4_1/Q4_K HMX dequantizer (original vshuff(-1) + vunpack + Vhf_equals_Vh + Vqf16 path)
__attribute__((noinline))
static void ref_dequantize_tiled_q4_1(
        const tiled_dequantize_state_t * restrict state,
        uint32_t start_tile, uint32_t end_tile) {
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const uint32_t   stride  = state->aligned_tile_size;
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint8_t * restrict src = state->src + (size_t) t * stride;
        HVX_Vector * restrict    dst = (HVX_Vector *) (state->dst + (size_t) t * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector vso     = hvx_vmem(src + 512);
        HVX_Vector v_scale = Q6_Vh_vshuffe_VhVh(vso, vso);
        HVX_Vector v_off   = Q6_Vh_vshuffo_VhVh(vso, vso);
        for (int half = 0; half < 2; ++half) {
            const uint8_t * p = src + half * 256;
            HVX_Vector vq0 = hvx_vmem(p + 0);
            HVX_Vector vq1 = hvx_vmem(p + 128);
            HVX_VectorPair sh0 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq0, 4), Q6_V_vand_VV(vq0, mask_h4), -1);
            HVX_VectorPair sh1 = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(vq1, 4), Q6_V_vand_VV(vq1, mask_h4), -1);
            HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh0));
            HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh0));
            HVX_VectorPair p2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh1));
            HVX_VectorPair p3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh1));
            hmx_dq_staged_scale_off_store_8v(dst + half * 8, v_scale, v_off, p0, p1, p2, p3);
        }
    }
}

// Keep target functions visible for objdump spill audit & accurate timing
__attribute__((noinline))
static void wrap_hmx_q4_0(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q4_0(st, s, e);
}
__attribute__((noinline))
static void wrap_hmx_q4_1(const tiled_dequantize_state_t * restrict st, uint32_t s, uint32_t e) {
    dequantize_tiled_weight_to_fp16_task_q4_1(st, s, e);
}
__attribute__((noinline))
static void wrap_hvx_q4_0_32x1(const uint32_t n, float * restrict s, const void * restrict vx,
                               const void * restrict vy, uint32_t vr, const float * restrict sz) {
    tiled_vec_dot_q4_0_32x1(n, s, vx, vy, vr, sz);
}
__attribute__((noinline))
static void wrap_hvx_q4_0_32x2(const uint32_t n, float * restrict s0, float * restrict s1,
                               const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
                               uint32_t vr, const float * restrict sz0, const float * restrict sz1) {
    tiled_vec_dot_q4_0_32x2(n, s0, s1, vx, vy0, vy1, vr, sz0, sz1);
}
__attribute__((noinline))
static void wrap_hvx_q4_0_32x4(const uint32_t n, float * restrict s0, float * restrict s1,
                               float * restrict s2, float * restrict s3,
                               const void * restrict vx,
                               const void * restrict vy0, const void * restrict vy1,
                               const void * restrict vy2, const void * restrict vy3,
                               uint32_t vr,
                               const float * restrict sz0, const float * restrict sz1,
                               const float * restrict sz2, const float * restrict sz3) {
    tiled_vec_dot_q4_0_32x4(n, s0, s1, s2, s3, vx, vy0, vy1, vy2, vy3, vr, sz0, sz1, sz2, sz3);
}

#define MAX_TILES 64
#define STRIDE    640

static uint8_t g_src[MAX_TILES * STRIDE] __attribute__((aligned(128)));
static __fp16  g_dst_ref[MAX_TILES * 1024] __attribute__((aligned(128)));
static __fp16  g_dst_opt[MAX_TILES * 1024] __attribute__((aligned(128)));
static uint8_t g_act[4][MAX_TILES * 1152] __attribute__((aligned(128)));
static float   g_bias[4][32] __attribute__((aligned(128)));
static float   g_o1[4][32] __attribute__((aligned(128)));
static float   g_o2[4][32] __attribute__((aligned(128)));
static float   g_o4[4][32] __attribute__((aligned(128)));

int main(void) {
    for (uint32_t t = 0; t < MAX_TILES; ++t) {
        uint8_t * p = g_src + t * STRIDE;
        for (int i = 0; i < 512; ++i) {
            p[i] = (uint8_t) (rng_u32() & 0xFFu);
        }
        __fp16 * sc = (__fp16 *) (p + 512);
        for (int i = 0; i < 64; ++i) {
            // Mix normal negative, zero, and positive FP16 scales/offsets
            float v = (i == 7) ? 0.0f : (-0.25f + 0.50f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f));
            if (v != 0.0f && fabsf(v) < 1.0e-3f) v = 1.0e-3f;
            sc[i] = (__fp16) v;
        }
    }

    for (int r = 0; r < 4; ++r) {
        float tmp[MAX_TILES * 32] __attribute__((aligned(128)));
        for (uint32_t k = 0; k < MAX_TILES * 32; ++k) {
            tmp[k] = -1.5f + 3.0f * ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
        quantize_row_f32_q8_compact_tiled(tmp, g_act[r], MAX_TILES * 32);
        for (int j = 0; j < 32; ++j) {
            g_bias[r][j] = -0.5f + ((float) (rng_u32() & 0xFFFFu) / 65536.0f);
        }
    }

    tiled_dequantize_state_t st_ref = {0}, st_opt = {0};
    st_ref.src = g_src; st_ref.dst = g_dst_ref; st_ref.aligned_tile_size = STRIDE;
    st_opt.src = g_src; st_opt.dst = g_dst_opt; st_opt.aligned_tile_size = STRIDE;

    int fail = 0;
    const uint32_t tile_counts[4] = { 0, 1, 7, MAX_TILES };
    for (int ci = 0; ci < 4; ++ci) {
        const uint32_t nt = tile_counts[ci];
        memset(g_dst_ref, 0xA5, sizeof(g_dst_ref));
        memset(g_dst_opt, 0xA5, sizeof(g_dst_opt));
        ref_dequantize_tiled_q4_0(&st_ref, 0, nt);
        wrap_hmx_q4_0(&st_opt, 0, nt);
        if (memcmp(g_dst_ref, g_dst_opt, sizeof(g_dst_ref)) != 0) {
            printf("FAIL: HMX Q4_0 bit mismatch at nt=%lu\n", (unsigned long) nt);
            fail = 1;
        }

        memset(g_dst_ref, 0x5A, sizeof(g_dst_ref));
        memset(g_dst_opt, 0x5A, sizeof(g_dst_opt));
        ref_dequantize_tiled_q4_1(&st_ref, 0, nt);
        wrap_hmx_q4_1(&st_opt, 0, nt);
        if (memcmp(g_dst_ref, g_dst_opt, sizeof(g_dst_ref)) != 0) {
            printf("FAIL: HMX Q4_1 bit mismatch at nt=%lu\n", (unsigned long) nt);
            fail = 1;
        }
    }

    // Verify HVX Q4_0 32x1 == 32x2 == 32x4 bit-exact for full & partial valid_rows, with & without bias
    const uint32_t vrs[2] = { 32, 17 };
    for (int vi = 0; vi < 2; ++vi) {
        const uint32_t vr = vrs[vi];
        for (int use_sz = 0; use_sz < 2; ++use_sz) {
            memset(g_o1, 0xCC, sizeof(g_o1));
            memset(g_o2, 0xCC, sizeof(g_o2));
            memset(g_o4, 0xCC, sizeof(g_o4));
            for (int r = 0; r < 4; ++r) {
                wrap_hvx_q4_0_32x1(MAX_TILES * 32, g_o1[r], g_src, g_act[r], vr, use_sz ? g_bias[r] : NULL);
            }
            wrap_hvx_q4_0_32x2(MAX_TILES * 32, g_o2[0], g_o2[1], g_src, g_act[0], g_act[1], vr,
                               use_sz ? g_bias[0] : NULL, use_sz ? g_bias[1] : NULL);
            wrap_hvx_q4_0_32x2(MAX_TILES * 32, g_o2[2], g_o2[3], g_src, g_act[2], g_act[3], vr,
                               use_sz ? g_bias[2] : NULL, use_sz ? g_bias[3] : NULL);
            wrap_hvx_q4_0_32x4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
                               g_src, g_act[0], g_act[1], g_act[2], g_act[3], vr,
                               use_sz ? g_bias[0] : NULL, use_sz ? g_bias[1] : NULL,
                               use_sz ? g_bias[2] : NULL, use_sz ? g_bias[3] : NULL);
            for (int r = 0; r < 4; ++r) {
                for (uint32_t c = 0; c < vr; ++c) {
                    if (!isfinite(g_o1[r][c]) || !isfinite(g_o2[r][c]) || !isfinite(g_o4[r][c])) {
                        printf("FAIL: HVX Q4_0 non-finite output (vr=%lu use_sz=%d r=%d c=%lu)\n",
                               (unsigned long) vr, use_sz, r, (unsigned long) c);
                        fail = 1;
                    }
                }
            }
            if (memcmp(g_o1, g_o2, sizeof(g_o1)) != 0 || memcmp(g_o1, g_o4, sizeof(g_o1)) != 0) {
                printf("FAIL: HVX Q4_0 mismatch (vr=%lu use_sz=%d)\n", (unsigned long) vr, use_sz);
                fail = 1;
            }
        }
    }

    // Cycle benchmarks (warmed)
    wrap_hmx_q4_0(&st_opt, 0, MAX_TILES);
    uint64_t t0 = hexagon_sim_read_pcycles();
    wrap_hmx_q4_0(&st_opt, 0, MAX_TILES);
    uint64_t t1 = hexagon_sim_read_pcycles();

    ref_dequantize_tiled_q4_0(&st_ref, 0, MAX_TILES);
    uint64_t t2 = hexagon_sim_read_pcycles();
    ref_dequantize_tiled_q4_0(&st_ref, 0, MAX_TILES);
    uint64_t t3 = hexagon_sim_read_pcycles();

    wrap_hmx_q4_1(&st_opt, 0, MAX_TILES);
    uint64_t t4 = hexagon_sim_read_pcycles();
    wrap_hmx_q4_1(&st_opt, 0, MAX_TILES);
    uint64_t t5 = hexagon_sim_read_pcycles();

    ref_dequantize_tiled_q4_1(&st_ref, 0, MAX_TILES);
    uint64_t t6 = hexagon_sim_read_pcycles();
    ref_dequantize_tiled_q4_1(&st_ref, 0, MAX_TILES);
    uint64_t t7 = hexagon_sim_read_pcycles();

    uint64_t h0 = hexagon_sim_read_pcycles();
    wrap_hvx_q4_0_32x1(MAX_TILES * 32, g_o1[0], g_src, g_act[0], 32, NULL);
    uint64_t h1 = hexagon_sim_read_pcycles();
    wrap_hvx_q4_0_32x2(MAX_TILES * 32, g_o2[0], g_o2[1], g_src, g_act[0], g_act[1], 32, NULL, NULL);
    uint64_t h2 = hexagon_sim_read_pcycles();
    wrap_hvx_q4_0_32x4(MAX_TILES * 32, g_o4[0], g_o4[1], g_o4[2], g_o4[3],
                       g_src, g_act[0], g_act[1], g_act[2], g_act[3], 32, NULL, NULL, NULL, NULL);
    uint64_t h3 = hexagon_sim_read_pcycles();

    printf("HMX Q4_0 (64t): ref=%.2f/t | opt=%.2f/t | speedup=%.3fx\n",
           (double) (t3 - t2) / MAX_TILES, (double) (t1 - t0) / MAX_TILES,
           (double) (t3 - t2) / (double) (t1 - t0));
    printf("HMX Q4_1 (64t): ref=%.2f/t | opt=%.2f/t | speedup=%.3fx\n",
           (double) (t7 - t6) / MAX_TILES, (double) (t5 - t4) / MAX_TILES,
           (double) (t7 - t6) / (double) (t5 - t4));
    printf("HVX Q4_0 (64t): 32x1=%.2f/t | 32x2=%.2f/t | 32x4=%.2f/t\n",
           (double) (h1 - h0) / MAX_TILES, (double) (h2 - h1) / MAX_TILES,
           (double) (h3 - h2) / MAX_TILES);
    printf("RESULT: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
