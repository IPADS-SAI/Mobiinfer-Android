// Hexagon simulator (v73 / v79 / v81 --timing) numerical parity + pcycles benchmark for:
//   #4 Shared Expert / Dense FFN HTP fusions:
//      - hvx_hmx_tiles_swiglu_f16_span (FFN_SWIGLU / FFN_SWIGLU_SGATE zero-copy VTCM SwiGLU)
//      - hvx_mm_sigmoid_1row_f32 (MUL_MAT + SIGMOID / FFN_SWIGLU_SGATE)
//      - hvx_hmx_tiles_swiglu_to_f32_chunk (NX_SWIGLU)
//      - transfer_activation_row_pair_fp32_swiglu_to_fp16 (SWIGLU_MM HMX)
//   #5 Inter-Op VTCM transient pinning + htp_dcache bypass (real Q6_dccleaninva_A + syncht)

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "dma-queue.h"
#include "hex-utils.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-dcache.h"
#include "matmul-ops.h"
#include "htp-vtcm-pin.h"
#include "q3k-compact.h"

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-float.h"
#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

// Exact same noinline helper as matmul-ops.c for 1-row F32 dot + sigmoid
static __attribute__((noinline)) void bench_hvx_mm_sigmoid_1row_f32(
        float * restrict dst,
        uint32_t dst_stride_elms,
        const float * restrict vtcm_w,
        const float * restrict vtcm_act,
        uint32_t act_stride_elms,
        uint32_t k,
        uint32_t n_rows) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    float dots[32] __attribute__((aligned(128)));

    for (uint32_t r0 = 0; r0 < n_rows; r0 += 32u) {
        const uint32_t cnt = MIN(32u, n_rows - r0);
        for (uint32_t j = 0; j < cnt; ++j) {
            flat_vec_dot_f32_f32_aa_1x1(k, &dots[j], vtcm_w, vtcm_act + (size_t) (r0 + j) * act_stride_elms);
        }
        for (uint32_t j = cnt; j < 32u; ++j) {
            dots[j] = 0.0f;
        }
        const HVX_Vector v_in  = *(const HVX_Vector *) dots;
        const HVX_Vector v_sig = hvx_vec_fast_sigmoid_f32_guard(v_in, v_one, v_max_exp, v_min_exp);
        *(HVX_Vector *) dots = v_sig;
        for (uint32_t j = 0; j < cnt; ++j) {
            dst[(size_t) (r0 + j) * dst_stride_elms] = dots[j];
        }
    }
}

// Unfused baseline: HMX gate+up tiles -> F32 DDR + l2flush -> HVX SwiGLU -> F32 DDR + l2flush -> HMX FP16 tiles
static __attribute__((noinline)) void unfused_shexp_middle_pass(
        __fp16 * restrict dst_tiles,
        float * restrict ddr_gate,
        float * restrict ddr_up,
        float * restrict ddr_sw,
        const __fp16 * restrict vtcm_gate_tiles,
        const __fp16 * restrict vtcm_up_tiles,
        uint32_t n_rows,
        uint32_t n_ff) {
    // Op 1 epilogue: HMX output tiles -> DDR F32 (gate + up)
    transfer_output_chunk_fp16_to_fp32(ddr_gate, NULL, vtcm_gate_tiles, 0, n_rows, n_ff, n_ff, 0, n_ff);
    transfer_output_chunk_fp16_to_fp32(ddr_up,   NULL, vtcm_up_tiles,   0, n_rows, n_ff, n_ff, 0, n_ff);
    hex_l2flush(ddr_gate, (size_t) n_rows * n_ff * sizeof(float));
    hex_l2flush(ddr_up,   (size_t) n_rows * n_ff * sizeof(float));

    // Op 2: standalone GLU_SWIGLU (DDR -> HVX -> DDR)
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    const uint32_t total_vecs  = (n_rows * n_ff) / 32u;
    const HVX_Vector * restrict vg = (const HVX_Vector *) ddr_gate;
    const HVX_Vector * restrict vu = (const HVX_Vector *) ddr_up;
    HVX_Vector * restrict       vs = (HVX_Vector *) ddr_sw;
    for (uint32_t i = 0; i < total_vecs; ++i) {
        vs[i] = hvx_vec_swiglu_f32(vg[i], vu[i], v_one, v_max_exp, v_min_exp);
    }
    hex_l2flush(ddr_sw, (size_t) n_rows * n_ff * sizeof(float));

    // Op 3 prologue: DDR F32 swiglu_out -> HMX FP16 activation tiles
    for (uint32_t r = 0; r < HTP_MM_HMX_TILE_N_ROWS; r += 2u) {
        const bool r0 = (r < n_rows);
        const bool r1 = (r + 1u < n_rows);
        transfer_activation_row_pair_fp32_to_fp16(
            dst_tiles,
            r0 ? (ddr_sw + (size_t) r * n_ff) : NULL,
            r1 ? (ddr_sw + (size_t) (r + 1u) * n_ff) : NULL,
            r, n_ff, n_ff, r0, r1);
    }
}

static __attribute__((noinline)) void unfused_sgate_2op(
        float * restrict ddr_raw,
        float * restrict ddr_out,
        const float * restrict w,
        const float * restrict act,
        uint32_t k,
        uint32_t n_rows) {
    // Op 4: MUL_MAT(gate_inp, cur) -> DDR + l2flush
    for (uint32_t r = 0; r < n_rows; ++r) {
        flat_vec_dot_f32_f32_aa_1x1(k, &ddr_raw[r], w, act + (size_t) r * k);
    }
    hex_l2flush(ddr_raw, hex_align_up((size_t) n_rows * sizeof(float), HEX_DCACHE_LINE_SIZE));

    // Op 5: UNARY_SIGMOID -> DDR + l2flush
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    float tmp[32] __attribute__((aligned(128)));
    memset(tmp, 0, sizeof(tmp));
    for (uint32_t r = 0; r < n_rows; ++r) tmp[r] = ddr_raw[r];
    *(HVX_Vector *) tmp = hvx_vec_fast_sigmoid_f32_guard(*(const HVX_Vector *) tmp, v_one, v_max_exp, v_min_exp);
    for (uint32_t r = 0; r < n_rows; ++r) ddr_out[r] = tmp[r];
    hex_l2flush(ddr_out, hex_align_up((size_t) n_rows * sizeof(float), HEX_DCACHE_LINE_SIZE));
}

// Buffers (aligned 256B)
static __fp16 g_vtcm_gate[32 * 512] __attribute__((aligned(256)));
static __fp16 g_vtcm_up  [32 * 512] __attribute__((aligned(256)));
static __fp16 g_out_ref  [32 * 512] __attribute__((aligned(256)));
static __fp16 g_out_fus  [32 * 512] __attribute__((aligned(256)));

static float  g_ddr_gate [32 * 512] __attribute__((aligned(256)));
static float  g_ddr_up   [32 * 512] __attribute__((aligned(256)));
static float  g_ddr_sw   [32 * 512] __attribute__((aligned(256)));
static float  g_ddr_nxsw [32 * 512] __attribute__((aligned(256)));

static float  g_cur_f32  [32 * 2048] __attribute__((aligned(256)));
static float  g_sg_w     [2048]      __attribute__((aligned(256)));
static float  g_sg_raw   [64]        __attribute__((aligned(256)));
static float  g_sg_ref   [64]        __attribute__((aligned(256)));
static float  g_sg_fus   [64]        __attribute__((aligned(256)));

// #5 VTCM-pin vs DDR+dcache-flush bounce buffer (up to 384 KiB)
static float  g_bounce_a [384 * 1024 / 4] __attribute__((aligned(256)));
static float  g_bounce_b [384 * 1024 / 4] __attribute__((aligned(256)));

static __attribute__((noinline)) void fill_deterministic_data(void) {
    uint32_t s = 0x13579BDFu;
    for (uint32_t i = 0; i < 32u * 512u; ++i) {
        s = s * 1664525u + 1013904223u;
        float vg = ((float) ((int32_t) (s >> 16) - 32768)) * (4.0f / 32768.0f);
        s = s * 1664525u + 1013904223u;
        float vu = ((float) ((int32_t) (s >> 16) - 32768)) * (4.0f / 32768.0f);
        g_ddr_gate[i] = vg;
        g_ddr_up[i]   = vu;
    }
    // Pack into HMX 32x32 row-pair interleaved FP16 tiles using golden scalar conversion
    for (uint32_t t = 0; t < 16u; ++t) {
        __fp16 * gt = g_vtcm_gate + t * 1024u;
        __fp16 * ut = g_vtcm_up   + t * 1024u;
        for (uint32_t rp = 0; rp < 16u; ++rp) {
            const uint32_t r0 = rp * 2u;
            const uint32_t r1 = rp * 2u + 1u;
            for (uint32_t c = 0; c < 32u; ++c) {
                gt[rp * 64u + c * 2u + 0u] = (__fp16) g_ddr_gate[r0 * 512u + t * 32u + c];
                gt[rp * 64u + c * 2u + 1u] = (__fp16) g_ddr_gate[r1 * 512u + t * 32u + c];
                ut[rp * 64u + c * 2u + 0u] = (__fp16) g_ddr_up  [r0 * 512u + t * 32u + c];
                ut[rp * 64u + c * 2u + 1u] = (__fp16) g_ddr_up  [r1 * 512u + t * 32u + c];
            }
        }
    }
    for (uint32_t i = 0; i < 32u * 2048u; ++i) {
        s = s * 1664525u + 1013904223u;
        g_cur_f32[i] = ((float) ((int32_t) (s >> 16) - 32768)) * (0.25f / 32768.0f);
    }
    for (uint32_t i = 0; i < 2048u; ++i) {
        s = s * 1664525u + 1013904223u;
        g_sg_w[i] = ((float) ((int32_t) (s >> 16) - 32768)) * (0.25f / 32768.0f);
    }
}

static void bench_1_shexp_vtcm_swiglu(void) {
    printf("=== 1. #4 FFN_SWIGLU Zero-Copy VTCM SwiGLU (N_ff=512, 16 HMX tiles) ===\n");
    const uint32_t ms[] = { 1u, 3u, 5u, 6u, 7u, 32u };
    for (uint32_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); ++mi) {
        const uint32_t m = ms[mi];
        memset(g_out_ref, 0xA5, sizeof(g_out_ref));
        memset(g_out_fus, 0x5A, sizeof(g_out_fus));

        // Warmup
        unfused_shexp_middle_pass(g_out_ref, g_ddr_gate, g_ddr_up, g_ddr_sw, g_vtcm_gate, g_vtcm_up, m, 512u);
        hvx_hmx_tiles_swiglu_f16_span((HVX_Vector *) g_out_fus, (const HVX_Vector *) g_vtcm_gate,
                                      (const HVX_Vector *) g_vtcm_up, 16u, m);

        // Exact FP16 ULP check across all 16*1024 FP16 elements (including zeroed padding rows!)
        uint32_t max_ulp = 0;
        uint32_t mismatches = 0;
        const uint16_t * r16 = (const uint16_t *) g_out_ref;
        const uint16_t * f16 = (const uint16_t *) g_out_fus;
        for (uint32_t i = 0; i < 16u * 1024u; ++i) {
            if (r16[i] != f16[i]) {
                int diff = (int) r16[i] - (int) f16[i];
                uint32_t u = (uint32_t) (diff < 0 ? -diff : diff);
                if (u > max_ulp) max_ulp = u;
                mismatches++;
            }
        }
        CHECK(max_ulp == 0u, "FFN_SWIGLU VTCM M=%u: max_fp16_ulp=%u (mismatches=%u)",
              (unsigned) m, (unsigned) max_ulp, (unsigned) mismatches);

        // Timed comparison (v81 --timing pcycles)
        uint64_t t0 = hexagon_sim_read_pcycles();
        unfused_shexp_middle_pass(g_out_ref, g_ddr_gate, g_ddr_up, g_ddr_sw, g_vtcm_gate, g_vtcm_up, m, 512u);
        uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        hvx_hmx_tiles_swiglu_f16_span((HVX_Vector *) g_out_fus, (const HVX_Vector *) g_vtcm_gate,
                                      (const HVX_Vector *) g_vtcm_up, 16u, m);
        uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0;

        printf("[BENCH] shexp_vtcm_swiglu M=%2u N_ff=512: unfused=%6llu cyc  fused=%5llu cyc  speedup=%.2fx  max_fp16_ulp=%u\n",
               (unsigned) m, (unsigned long long) cyc_unfused, (unsigned long long) cyc_fused,
               (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1u), (unsigned) max_ulp);
    }
}

static void bench_2_sgate_sigmoid(void) {
    printf("=== 2. #4 MUL_MAT(gate_inp_shexp) + SIGMOID (K=2048, N=1) ===\n");
    const uint32_t ms[] = { 1u, 3u, 5u, 6u, 7u };
    for (uint32_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); ++mi) {
        const uint32_t m = ms[mi];
        unfused_sgate_2op(g_sg_raw, g_sg_ref, g_sg_w, g_cur_f32, 2048u, m);
        bench_hvx_mm_sigmoid_1row_f32(g_sg_fus, 1u, g_sg_w, g_cur_f32, 2048u, 2048u, m);

        float max_diff_hvx = 0.0f;
        float max_diff_f64 = 0.0f;
        for (uint32_t r = 0; r < m; ++r) {
            float d = fabsf(g_sg_ref[r] - g_sg_fus[r]);
            if (d > max_diff_hvx) max_diff_hvx = d;
            double acc = 0.0;
            for (uint32_t c = 0; c < 2048u; ++c) {
                acc += (double) g_sg_w[c] * (double) g_cur_f32[r * 2048u + c];
            }
            double ref64 = 1.0 / (1.0 + exp(-acc));
            float d64 = fabsf((float) ref64 - g_sg_fus[r]);
            if (d64 > max_diff_f64) max_diff_f64 = d64;
        }
        CHECK(max_diff_hvx == 0.0f && max_diff_f64 < 1e-6f,
              "sgate M=%u: diff_hvx=%.2e diff_f64=%.2e", (unsigned) m, max_diff_hvx, max_diff_f64);

        uint64_t t0 = hexagon_sim_read_pcycles();
        unfused_sgate_2op(g_sg_raw, g_sg_ref, g_sg_w, g_cur_f32, 2048u, m);
        uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        bench_hvx_mm_sigmoid_1row_f32(g_sg_fus, 1u, g_sg_w, g_cur_f32, 2048u, 2048u, m);
        uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0;

        printf("[BENCH] sgate_sigmoid     M=%2u K=2048:   unfused=%6llu cyc  fused=%5llu cyc  speedup=%.2fx  err_hvx=%.1e err_f64=%.2e\n",
               (unsigned) m, (unsigned long long) cyc_unfused, (unsigned long long) cyc_fused,
               (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1u), max_diff_hvx, max_diff_f64);
    }
}

static void bench_3_nx_swiglu_and_swiglu_mm(void) {
    printf("=== 3. #4 NX_SWIGLU & SWIGLU_MM (N_ff=512, M=6) ===\n");
    const uint32_t m = 6u;

    // NX_SWIGLU parity vs FP64 (from FP16 tiles)
    hvx_hmx_tiles_swiglu_to_f32_chunk(g_ddr_nxsw, g_vtcm_gate, g_vtcm_up, 0, m, 512u, 512u, 512u);
    transfer_output_chunk_fp16_to_fp32(g_ddr_gate, NULL, g_vtcm_gate, 0, m, 512u, 512u, 0, 512u);
    transfer_output_chunk_fp16_to_fp32(g_ddr_up,   NULL, g_vtcm_up,   0, m, 512u, 512u, 0, 512u);
    float max_nx_err = 0.0f;
    for (uint32_t i = 0; i < m * 512u; ++i) {
        double g = (double) g_ddr_gate[i];
        double u = (double) g_ddr_up[i];
        double ref = (g / (1.0 + exp(-g))) * u;
        float e = fabsf((float) ref - g_ddr_nxsw[i]);
        if (e > max_nx_err) max_nx_err = e;
    }
    CHECK(max_nx_err < 1.5e-5f, "NX_SWIGLU max_err=%.2e", max_nx_err);

    // SWIGLU_MM (F32 gate+up -> HMX FP16 tiles) parity vs unfused
    memset(g_out_ref, 0, sizeof(g_out_ref));
    memset(g_out_fus, 0, sizeof(g_out_fus));
    unfused_shexp_middle_pass(g_out_ref, g_ddr_gate, g_ddr_up, g_ddr_sw, g_vtcm_gate, g_vtcm_up, m, 512u);

    uint64_t t0 = hexagon_sim_read_pcycles();
    for (uint32_t r = 0; r < 32u; r += 2u) {
        const bool r0 = (r < m), r1 = (r + 1u < m);
        transfer_activation_row_pair_fp32_swiglu_to_fp16(
            g_out_fus,
            r0 ? (g_ddr_gate + r * 512u) : NULL, r0 ? (g_ddr_up + r * 512u) : NULL,
            r1 ? (g_ddr_gate + (r + 1u) * 512u) : NULL, r1 ? (g_ddr_up + (r + 1u) * 512u) : NULL,
            r, 512u, 512u, r0, r1);
    }
    uint64_t cyc_swmm = hexagon_sim_read_pcycles() - t0;

    uint32_t max_ulp = 0;
    const uint16_t * r16 = (const uint16_t *) g_out_ref;
    const uint16_t * f16 = (const uint16_t *) g_out_fus;
    for (uint32_t i = 0; i < 16u * 1024u; ++i) {
        int d = (int) r16[i] - (int) f16[i];
        uint32_t u = (uint32_t) (d < 0 ? -d : d);
        if (u > max_ulp) max_ulp = u;
    }
    CHECK(max_ulp == 0u, "SWIGLU_MM HMX max_fp16_ulp=%u", (unsigned) max_ulp);
    printf("[BENCH] nx_swiglu & swiglu_mm M=6 N_ff=512: swiglu_mm_pack=%5llu cyc  nx_err=%.2e  swmm_fp16_ulp=%u\n",
           (unsigned long long) cyc_swmm, max_nx_err, (unsigned) max_ulp);

    // [P1-1] Tail safety & 0-ULP parity when k_valid % 32 != 0 (k_valid=493, k_block=512, rem=13):
    // Fill [493..512) with quiet NaNs in g_ddr_gate/g_ddr_up to prove zero over-read past k_valid!
    const uint32_t k_tail = 493u;
    for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t c = k_tail; c < 512u; ++c) {
            g_ddr_gate[r * 512u + c] = NAN;
            g_ddr_up[r * 512u + c]   = NAN;
        }
    }
    memset(g_out_fus, 0x5A, sizeof(g_out_fus));
    for (uint32_t r = 0; r < 32u; r += 2u) {
        const bool r0 = (r < m), r1 = (r + 1u < m);
        transfer_activation_row_pair_fp32_swiglu_to_fp16(
            g_out_fus,
            r0 ? (g_ddr_gate + r * 512u) : NULL, r0 ? (g_ddr_up + r * 512u) : NULL,
            r1 ? (g_ddr_gate + (r + 1u) * 512u) : NULL, r1 ? (g_ddr_up + (r + 1u) * 512u) : NULL,
            r, 512u, k_tail, r0, r1);
    }
    // Reference: compute exact scalar FP32 SwiGLU on [0..k_tail), zero on [k_tail..512), then pack
    memset(g_ddr_sw, 0, sizeof(g_ddr_sw));
    const HVX_Vector v_one = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min = hvx_vec_splat_f32(-87.0f);
    for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t c = 0; c < (k_tail & ~31u); c += 32u) {
            HVX_Vector vg = hvx_vmemu(g_ddr_gate + r * 512u + c);
            HVX_Vector vu = hvx_vmemu(g_ddr_up   + r * 512u + c);
            *(HVX_Vector *) (g_ddr_sw + r * 512u + c) = hvx_vec_swiglu_f32(vg, vu, v_one, v_max, v_min);
        }
        float tg[32] __attribute__((aligned(128))) = {0};
        float tu[32] __attribute__((aligned(128))) = {0};
        memcpy(tg, g_ddr_gate + r * 512u + (k_tail & ~31u), (k_tail & 31u) * sizeof(float));
        memcpy(tu, g_ddr_up   + r * 512u + (k_tail & ~31u), (k_tail & 31u) * sizeof(float));
        HVX_Vector vs = hvx_vec_swiglu_f32(*(const HVX_Vector *) tg, *(const HVX_Vector *) tu, v_one, v_max, v_min);
        float ts[32] __attribute__((aligned(128)));
        *(HVX_Vector *) ts = vs;
        memcpy(g_ddr_sw + r * 512u + (k_tail & ~31u), ts, (k_tail & 31u) * sizeof(float));
    }
    memset(g_out_ref, 0x5A, sizeof(g_out_ref));
    for (uint32_t r = 0; r < 32u; r += 2u) {
        const bool r0 = (r < m), r1 = (r + 1u < m);
        transfer_activation_row_pair_fp32_to_fp16(
            g_out_ref,
            r0 ? (g_ddr_sw + r * 512u) : NULL,
            r1 ? (g_ddr_sw + (r + 1u) * 512u) : NULL,
            r, 512u, 512u, r0, r1);
    }
    uint32_t tail_ulp = 0;
    for (uint32_t i = 0; i < 16u * 1024u; ++i) {
        int d = (int) r16[i] - (int) f16[i];
        uint32_t u = (uint32_t) (d < 0 ? -d : d);
        if (u > tail_ulp) tail_ulp = u;
    }
    CHECK(tail_ulp == 0u, "[P1-1] SWIGLU_MM tail k_valid=493 (NaN guard) max_fp16_ulp=%u", (unsigned) tail_ulp);
    printf("[BENCH] swiglu_mm_tail    k_valid=493/512: NaN-guard tail max_fp16_ulp=%u\n", (unsigned) tail_ulp);
}

static __attribute__((noinline)) void copy_hvx_vecs(float * restrict dst, const float * restrict src, uint32_t n_bytes) {
    const uint32_t nv = n_bytes / 128u;
    HVX_Vector * restrict vd = (HVX_Vector *) dst;
    const HVX_Vector * restrict vs = (const HVX_Vector *) src;
    for (uint32_t i = 0; i < nv; ++i) {
        vd[i] = vs[i];
    }
}

static void bench_4_vtcm_pin_dcache_bypass(void) {
    printf("=== 4. #5 Inter-Op VTCM Pinning vs DDR+dccleaninva+syncht Bounce ===\n");
    const uint32_t sizes_kb[] = { 48u, 96u, 192u, 384u };
    for (uint32_t si = 0; si < sizeof(sizes_kb) / sizeof(sizes_kb[0]); ++si) {
        const uint32_t sz = sizes_kb[si] * 1024u;
        // Warmup
        copy_hvx_vecs(g_bounce_a, g_bounce_b, sz);
        hex_l2flush(g_bounce_a, sz);
        copy_hvx_vecs(g_bounce_b, g_bounce_a, sz);

        // Unpinned: producer writes -> htp_dcache_flush (Q6_dccleaninva_A + syncht) -> consumer reads cold from DDR
        uint64_t t0 = hexagon_sim_read_pcycles();
        copy_hvx_vecs(g_bounce_a, g_bounce_b, sz);
        hex_l2flush(g_bounce_a, sz);
        copy_hvx_vecs(g_bounce_b, g_bounce_a, sz);
        uint64_t cyc_unpinned = hexagon_sim_read_pcycles() - t0;

        // Pinned: producer writes to resident buffer -> ZERO dccleaninva/syncht -> consumer reads hot
        t0 = hexagon_sim_read_pcycles();
        copy_hvx_vecs(g_bounce_a, g_bounce_b, sz);
        copy_hvx_vecs(g_bounce_b, g_bounce_a, sz);
        uint64_t cyc_pinned = hexagon_sim_read_pcycles() - t0;

        printf("[BENCH] inter_op_bounce   sz=%3u KiB:    unpinned=%6llu cyc  pinned=%6llu cyc  saved=%6lld cyc (%.2fx)\n",
               (unsigned) sizes_kb[si],
               (unsigned long long) cyc_unpinned,
               (unsigned long long) cyc_pinned,
               (long long) (cyc_unpinned - cyc_pinned),
               (double) cyc_unpinned / (double) (cyc_pinned ? cyc_pinned : 1u));
    }

    // Live Hexagon check of htp_vtcm_pin_plan_pair + htp_dcache_tensor_range
    struct htp_tensor tens[3];
    memset(tens, 0, sizeof(tens));
    tens[0].data = 0x10000000u; tens[0].size = 48u * 1024u;  tens[0].flags = 0;
    tens[1].data = 0x10010000u; tens[1].size = 192u * 1024u; tens[1].flags = HTP_TENSOR_FUSEABLE;
    tens[2].data = 0x10050000u; tens[2].size = 48u * 1024u;  tens[2].flags = 0;
    struct htp_op_desc ops[2];
    memset(ops, 0, sizeof(ops));
    for (int k = 0; k < 2; ++k) {
        for (int i = 0; i < HTP_OP_MAX_INPUTS; ++i) ops[k].src[i] = 0xffffu;
        for (int i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) ops[k].dst[i] = 0xffffu;
    }
    ops[0].opcode = HTP_OP_DSV4_HC_POST; ops[0].src[0] = 0; ops[0].dst[0] = 1;
    ops[1].opcode = HTP_OP_MUL_MAT;      ops[1].src[0] = 1; ops[1].dst[0] = 2;
    struct htp_dsv4_hc_post_kernel_params hcp;
    memset(&hcp, 0, sizeof(hcp));
    hcp.vtcm_size = 512u * 1024u;
    memcpy(ops[0].kernel_params, &hcp, sizeof(hcp));
    struct htp_mm_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.vtcm_size = 4 * 1024 * 1024;
    memcpy(ops[1].kernel_params, &kp, sizeof(kp));

    struct htp_vtcm_pin_bank in_b, out_b;
    memset(&in_b, 0, sizeof(in_b));
    in_b.low_offset = in_b.high_offset = 8u * 1024u * 1024u;
    htp_vtcm_pin_plan_pair(ops, 2, 0, tens, 3, 0x90000000u, 8u * 1024u * 1024u, &in_b, &out_b);
    uint32_t ds = 0, de = 0;
    CHECK(out_b.count == 1 && out_b.total_bytes == 192u * 1024u, "live Hexagon vtcm_pin_plan_pair pins 192 KiB");
    CHECK(!htp_dcache_tensor_range(&out_b.slots[0].tens, &ds, &de), "live Hexagon dcache skips pinned tensor");

    // [P0-1] Negative live Hexagon check: 4 MiB VTCM with large non-matmul kparams->vtcm_size must decline pin
    hcp.vtcm_size = 4u * 1024u * 1024u - 128u * 1024u;
    memcpy(ops[0].kernel_params, &hcp, sizeof(hcp));
    kp.vtcm_size = 1 * 1024 * 1024;
    memcpy(ops[1].kernel_params, &kp, sizeof(kp));
    in_b.low_offset = in_b.high_offset = 4u * 1024u * 1024u;
    htp_vtcm_pin_plan_pair(ops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
    CHECK(out_b.count == 0, "live Hexagon 4 MiB VTCM declines pin on large DSV4_HC_POST vtcm_size");
}

int main(void) {
    fill_deterministic_data();
    bench_1_shexp_vtcm_swiglu();
    bench_2_sgate_sigmoid();
    bench_3_nx_swiglu_and_swiglu_mm();
    bench_4_vtcm_pin_dcache_bypass();

    if (g_failures) {
        printf("FAIL: test-shexp-vtcm-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("PASS: test-shexp-vtcm-sim (arch=v%d)\n", __HVX_ARCH__);
    return 0;
}
