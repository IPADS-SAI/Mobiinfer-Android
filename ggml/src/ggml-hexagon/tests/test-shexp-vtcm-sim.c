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

    // Multi-thread column-split NX_SWIGLU parity (0-ULP bit-exact vs single-thread full chunk)
    {
        static float g_ddr_col[6u * 512u] __attribute__((aligned(128)));
        const uint32_t split_tasks[] = { 2u, 3u, 6u, 8u };
        const uint32_t n_blocks = 512u / HTP_MM_HMX_TILE_N_COLS;
        for (uint32_t si = 0; si < sizeof(split_tasks) / sizeof(split_tasks[0]); ++si) {
            const uint32_t nt   = split_tasks[si];
            const uint32_t base = n_blocks / nt;
            const uint32_t rem  = n_blocks % nt;
            memset(g_ddr_col, 0x5A, sizeof(g_ddr_col));
            for (uint32_t ti = 0; ti < nt; ++ti) {
                const uint32_t b0      = (ti < rem) ? ti * (base + 1u) : rem * (base + 1u) + (ti - rem) * base;
                const uint32_t b_cnt   = base + (ti < rem ? 1u : 0u);
                if (b_cnt == 0u) continue;
                const uint32_t c_first = b0 * HTP_MM_HMX_TILE_N_COLS;
                const uint32_t c_len   = b_cnt * HTP_MM_HMX_TILE_N_COLS;
                hvx_hmx_tiles_swiglu_to_f32_col_chunk(
                    g_ddr_col + c_first,
                    g_vtcm_gate + (size_t) b0 * HTP_MM_HMX_TILE_N_ELMS,
                    g_vtcm_up   + (size_t) b0 * HTP_MM_HMX_TILE_N_ELMS,
                    0u, m, c_len, 512u, 512u, 512u - c_first);
            }
            CHECK(memcmp(g_ddr_col, g_ddr_nxsw, sizeof(g_ddr_col)) == 0,
                  "NX_SWIGLU col_split nt=%u 0-ULP bit-exact vs full chunk", (unsigned) nt);
        }
    }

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

    // Live Hexagon check: HTP_GLU_VARIANT_RMS_SIGMOID + HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP on 4 MiB VTCM
    {
        struct htp_op_desc gops[2];
        memset(gops, 0, sizeof(gops));
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < HTP_OP_MAX_INPUTS; ++i) gops[k].src[i] = 0xffffu;
            for (int i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) gops[k].dst[i] = 0xffffu;
        }
        gops[0].opcode = HTP_OP_GATED_DELTA_NET; gops[0].src[0] = 0; gops[0].dst[0] = 1;
        gops[1].opcode = HTP_OP_GLU_SWIGLU;      gops[1].src[0] = 1; gops[1].dst[0] = 2;
        gops[1].params[15] = HTP_GLU_VARIANT_RMS_SIGMOID;
        struct htp_gdn_kernel_params gkp;
        memset(&gkp, 0, sizeof(gkp));
        gkp.vtcm_size = 512u * 1024u;
        memcpy(gops[0].kernel_params, &gkp, sizeof(gkp));
        struct htp_glu_kernel_params glukp;
        memset(&glukp, 0, sizeof(glukp));
        glukp.vtcm_size = 256u * 1024u;
        memcpy(gops[1].kernel_params, &glukp, sizeof(glukp));

        in_b.low_offset = in_b.high_offset = 4u * 1024u * 1024u;
        htp_vtcm_pin_plan_pair(gops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
        CHECK(out_b.count == 1 && out_b.total_bytes == 192u * 1024u,
              "live Hexagon 4 MiB VTCM pins GDN -> RMS_SIGMOID (192 KiB)");
        CHECK(!htp_dcache_tensor_range(&out_b.slots[0].tens, &ds, &de),
              "live Hexagon dcache skips RMS_SIGMOID pinned tensor");

        // Zero vtcm_size or tight 4 MiB MUST decline
        glukp.vtcm_size = 0;
        memcpy(gops[1].kernel_params, &glukp, sizeof(glukp));
        htp_vtcm_pin_plan_pair(gops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
        CHECK(out_b.count == 0, "live Hexagon declines RMS_SIGMOID pin when vtcm_size == 0");

        glukp.vtcm_size = 4u * 1024u * 1024u - 128u * 1024u;
        memcpy(gops[1].kernel_params, &glukp, sizeof(glukp));
        htp_vtcm_pin_plan_pair(gops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
        CHECK(out_b.count == 0, "live Hexagon 4 MiB VTCM declines RMS_SIGMOID pin when tight");

        // WEIGHTED_SUM_SHEXP -> DSV4_HC_POST on 4 MiB VTCM
        struct htp_op_desc wops[2];
        memset(wops, 0, sizeof(wops));
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < HTP_OP_MAX_INPUTS; ++i) wops[k].src[i] = 0xffffu;
            for (int i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) wops[k].dst[i] = 0xffffu;
        }
        wops[0].opcode = HTP_OP_ADD;          wops[0].src[0] = 0; wops[0].dst[0] = 1;
        wops[0].params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
        wops[1].opcode = HTP_OP_DSV4_HC_POST; wops[1].src[0] = 1; wops[1].dst[0] = 2;
        struct htp_binary_kernel_params bkp;
        memset(&bkp, 0, sizeof(bkp));
        bkp.vtcm_size = 1024u * 1024u;
        memcpy(wops[0].kernel_params, &bkp, sizeof(bkp));
        hcp.vtcm_size = 512u * 1024u;
        memcpy(wops[1].kernel_params, &hcp, sizeof(hcp));

        htp_vtcm_pin_plan_pair(wops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
        CHECK(out_b.count == 1 && out_b.total_bytes == 192u * 1024u,
              "live Hexagon 4 MiB VTCM pins WEIGHTED_SUM_SHEXP -> HC_POST (192 KiB)");

        bkp.vtcm_size = 0;
        memcpy(wops[0].kernel_params, &bkp, sizeof(bkp));
        htp_vtcm_pin_plan_pair(wops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
        CHECK(out_b.count == 0, "live Hexagon declines WEIGHTED_SUM_SHEXP pin when vtcm_size == 0");

        bkp.vtcm_size = 4u * 1024u * 1024u - 128u * 1024u;
        memcpy(wops[0].kernel_params, &bkp, sizeof(bkp));
        htp_vtcm_pin_plan_pair(wops, 2, 0, tens, 3, 0x90000000u, 4u * 1024u * 1024u, &in_b, &out_b);
        CHECK(out_b.count == 0, "live Hexagon 4 MiB VTCM declines WEIGHTED_SUM_SHEXP pin when tight");
    }
}

// Exact copy of binary-ops.c hvx_wsum_shexp_tok_f32 (with optional res) for Hexagon sim parity + timing
static __attribute__((noinline)) void sim_hvx_wsum_shexp_tok_f32(
        float * restrict out,
        const float * restrict in,
        const float * restrict w,
        const float * restrict sh,
        const float * restrict res,
        const float sg,
        uint32_t D,
        uint32_t K) {
    const uint32_t n_vecs      = D / 32u;
    HVX_Vector * restrict vout = (HVX_Vector *) out;
    const HVX_Vector * restrict xsh  = (const HVX_Vector *) sh;
    const HVX_Vector * restrict xres = (const HVX_Vector *) res;
    const HVX_Vector v_sg      = hvx_vec_splat_f32(sg);

    if (K == 8) {
        const HVX_Vector * restrict x0 = (const HVX_Vector *) (in + (size_t) 0 * D);
        const HVX_Vector * restrict x1 = (const HVX_Vector *) (in + (size_t) 1 * D);
        const HVX_Vector * restrict x2 = (const HVX_Vector *) (in + (size_t) 2 * D);
        const HVX_Vector * restrict x3 = (const HVX_Vector *) (in + (size_t) 3 * D);
        const HVX_Vector * restrict x4 = (const HVX_Vector *) (in + (size_t) 4 * D);
        const HVX_Vector * restrict x5 = (const HVX_Vector *) (in + (size_t) 5 * D);
        const HVX_Vector * restrict x6 = (const HVX_Vector *) (in + (size_t) 6 * D);
        const HVX_Vector * restrict x7 = (const HVX_Vector *) (in + (size_t) 7 * D);
        const HVX_Vector w0 = hvx_vec_splat_f32(w[0]);
        const HVX_Vector w1 = hvx_vec_splat_f32(w[1]);
        const HVX_Vector w2 = hvx_vec_splat_f32(w[2]);
        const HVX_Vector w3 = hvx_vec_splat_f32(w[3]);
        const HVX_Vector w4 = hvx_vec_splat_f32(w[4]);
        const HVX_Vector w5 = hvx_vec_splat_f32(w[5]);
        const HVX_Vector w6 = hvx_vec_splat_f32(w[6]);
        const HVX_Vector w7 = hvx_vec_splat_f32(w[7]);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector a0   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0[v], w0), Q6_Vqf32_vmpy_VsfVsf(x1[v], w1));
            HVX_Vector a1   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2[v], w2), Q6_Vqf32_vmpy_VsfVsf(x3[v], w3));
            HVX_Vector a2   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x4[v], w4), Q6_Vqf32_vmpy_VsfVsf(x5[v], w5));
            HVX_Vector a3   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x6[v], w6), Q6_Vqf32_vmpy_VsfVsf(x7[v], w7));
            HVX_Vector s0   = Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1);
            HVX_Vector s1   = Q6_Vqf32_vadd_Vqf32Vqf32(a2, a3);
            HVX_Vector moe  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
            HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xsh[v], v_sg));
            HVX_Vector sum  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(moe, prod));
            if (xres) {
                sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum, xres[v]));
            }
            vout[v] = sum;
        }
    } else {
        HVX_Vector wv[16];
        for (uint32_t e = 0; e < K; ++e) wv[e] = hvx_vec_splat_f32(w[e]);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (in + (size_t) v * 32), wv[0]);
            for (uint32_t e = 1; e < K; ++e) {
                const HVX_Vector xe = *(const HVX_Vector *) (in + (size_t) e * D + (size_t) v * 32);
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(xe, wv[e]));
            }
            HVX_Vector moe  = Q6_Vsf_equals_Vqf32(acc);
            HVX_Vector prod = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xsh[v], v_sg));
            HVX_Vector sum  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(moe, prod));
            if (xres) {
                sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum, xres[v]));
            }
            vout[v] = sum;
        }
    }
}

static __attribute__((noinline)) void sim_hvx_add_f32(float * restrict dst, const float * restrict a, const float * restrict b, uint32_t D) {
    HVX_Vector * restrict vd = (HVX_Vector *) dst;
    const HVX_Vector * restrict va = (const HVX_Vector *) a;
    const HVX_Vector * restrict vb = (const HVX_Vector *) b;
    for (uint32_t v = 0; v < D / 32u; ++v) {
        vd[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va[v], vb[v]));
    }
}

static float g_wsum_in[8 * 2048]  __attribute__((aligned(128)));
static float g_wsum_sh[2048]      __attribute__((aligned(128)));
static float g_wsum_res[2048]     __attribute__((aligned(128)));
static float g_wsum_mid[2048]     __attribute__((aligned(128)));
static float g_wsum_unfused[2048] __attribute__((aligned(128)));
static float g_wsum_fused[2048]   __attribute__((aligned(128)));
static float g_l2_in[128]         __attribute__((aligned(128)));
static float g_l2_rms[128]        __attribute__((aligned(128)));
static float g_l2_fused[128]      __attribute__((aligned(128)));

static void bench_5_wsum_shexp_res_and_l2_rms_scale(void) {
    const uint32_t D = 2048u;
    const uint32_t ks[2] = { 8u, 4u };
    float w[8] = { 0.21f, 0.14f, 0.17f, 0.09f, 0.12f, 0.11f, 0.08f, 0.08f };
    const float sg = 0.63125f;

    for (uint32_t i = 0; i < 8u * D; ++i) g_wsum_in[i] = ((float) ((int) ((i * 73u) % 251u) - 125)) * 0.03125f;
    for (uint32_t i = 0; i < D; ++i) {
        g_wsum_sh[i]  = ((float) ((int) ((i * 41u) % 199u) - 99)) * 0.025f;
        g_wsum_res[i] = ((float) ((int) ((i * 29u) % 173u) - 86)) * 0.04f;
    }

    for (int ki = 0; ki < 2; ++ki) {
        const uint32_t K = ks[ki];
        sim_hvx_wsum_shexp_tok_f32(g_wsum_mid, g_wsum_in, w, g_wsum_sh, NULL, sg, D, K);
        sim_hvx_add_f32(g_wsum_unfused, g_wsum_mid, g_wsum_res, D);
        sim_hvx_wsum_shexp_tok_f32(g_wsum_fused, g_wsum_in, w, g_wsum_sh, g_wsum_res, sg, D, K);

        uint32_t max_ulp = 0;
        double max_unfused_err = 0.0;
        double max_fp64_err = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            uint32_t bu = 0, bf = 0;
            memcpy(&bu, &g_wsum_unfused[i], 4);
            memcpy(&bf, &g_wsum_fused[i], 4);
            uint32_t ulp = (bu > bf) ? (bu - bf) : (bf - bu);
            if (ulp > max_ulp) max_ulp = ulp;
            double uerr = fabs((double) g_wsum_fused[i] - (double) g_wsum_unfused[i]);
            if (uerr > max_unfused_err) max_unfused_err = uerr;
            double acc = 0.0;
            for (uint32_t e = 0; e < K; ++e) acc += (double) g_wsum_in[e * D + i] * (double) w[e];
            double ref = acc + (double) g_wsum_sh[i] * (double) sg + (double) g_wsum_res[i];
            double err = fabs((double) g_wsum_fused[i] - ref);
            if (err > max_fp64_err) max_fp64_err = err;
        }
        CHECK(max_unfused_err < 1e-6,
              "wsum_shexp+res K=%u max_unfused=%.3e (<1e-6, max_ulp=%u)",
              (unsigned) K, max_unfused_err, (unsigned) max_ulp);
        CHECK(max_fp64_err < 1e-6, "wsum_shexp+res K=%u max_fp64=%.3e (<1e-6)", (unsigned) K, max_fp64_err);

        // Warmup + timing comparison (unfused 2-pass + L2 flush vs fused 1-pass)
        uint64_t t0 = hexagon_sim_read_pcycles();
        sim_hvx_wsum_shexp_tok_f32(g_wsum_mid, g_wsum_in, w, g_wsum_sh, NULL, sg, D, K);
        hex_l2flush(g_wsum_mid, D * sizeof(float));
        sim_hvx_add_f32(g_wsum_unfused, g_wsum_mid, g_wsum_res, D);
        uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        sim_hvx_wsum_shexp_tok_f32(g_wsum_fused, g_wsum_in, w, g_wsum_sh, g_wsum_res, sg, D, K);
        uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0;

        printf("[BENCH] wsum_shexp+res    K=%u D=%u:     unfused=%6llu cyc  fused=%6llu cyc  saved=%6lld cyc (%.2fx) ulp=%u fp64=%.2e\n",
               (unsigned) K, (unsigned) D,
               (unsigned long long) cyc_unfused, (unsigned long long) cyc_fused,
               (long long) (cyc_unfused - cyc_fused),
               (double) cyc_unfused / (double) (cyc_fused ? cyc_fused : 1u),
               (unsigned) max_ulp, max_fp64_err);
    }

    // L2_NORM_RMS_SCALE (rsqrt(sum + eps)) vs RMS_NORM(eps/128)*1/sqrt(128) across normal/tiny/zero vectors
    const float eps = 1e-6f;
    const float inv_128 = 1.0f / 128.0f;
    const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
    const float scales[3] = { 1.0f, 1e-4f, 0.0f };
    double max_l2_err = 0.0;
    for (int si = 0; si < 3; ++si) {
        for (uint32_t i = 0; i < 128u; ++i) {
            g_l2_in[i] = scales[si] * (((float) ((int) ((i * 37u) % 101u) - 50)) * 0.05f);
        }
        HVX_Vector v0 = hvx_vmem(g_l2_in +  0u);
        HVX_Vector v1 = hvx_vmem(g_l2_in + 32u);
        HVX_Vector v2 = hvx_vmem(g_l2_in + 64u);
        HVX_Vector v3 = hvx_vmem(g_l2_in + 96u);
        HVX_Vector sq = Q6_V_vzero();
        sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(v2, v2));
        sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(v3, v3));
        HVX_Vector sum = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sq));

        // Standalone RMS_NORM(eps/128) * 1/sqrt(128)
        HVX_Vector mean = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sum, hvx_vec_splat_f32(inv_128)));
        HVX_Vector sc_rms = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(mean, hvx_vec_splat_f32(eps * inv_128)))),
            hvx_vec_splat_f32(inv_sqrt_128)));
        // Fused HTP_GDN_L2_NORM_RMS_SCALE: rsqrt(sum + eps)
        HVX_Vector sc_fused = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum, hvx_vec_splat_f32(eps))));

        hvx_vmem(g_l2_rms +  0u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, sc_rms));
        hvx_vmem(g_l2_rms + 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, sc_rms));
        hvx_vmem(g_l2_rms + 64u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, sc_rms));
        hvx_vmem(g_l2_rms + 96u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, sc_rms));

        hvx_vmem(g_l2_fused +  0u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, sc_fused));
        hvx_vmem(g_l2_fused + 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, sc_fused));
        hvx_vmem(g_l2_fused + 64u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, sc_fused));
        hvx_vmem(g_l2_fused + 96u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, sc_fused));

        for (uint32_t i = 0; i < 128u; ++i) {
            double err = fabs((double) g_l2_fused[i] - (double) g_l2_rms[i]);
            if (err > max_l2_err) max_l2_err = err;
        }
    }
    CHECK(max_l2_err < 1e-6, "L2_NORM_RMS_SCALE max_abs_err=%.3e < 1e-6 vs RMS_NORM+SCALE", max_l2_err);
    printf("[PARITY] L2_NORM_RMS_SCALE vs RMS_NORM+SCALE (normal/tiny/zero): max_abs_err=%.3e\n", max_l2_err);
}

int main(void) {
    fill_deterministic_data();
    bench_1_shexp_vtcm_swiglu();
    bench_2_sgate_sigmoid();
    bench_3_nx_swiglu_and_swiglu_mm();
    bench_4_vtcm_pin_dcache_bypass();
    bench_5_wsum_shexp_res_and_l2_rms_scale();

    if (g_failures) {
        printf("FAIL: test-shexp-vtcm-sim (%d failures)\n", g_failures);
        return 1;
    }
    printf("PASS: test-shexp-vtcm-sim (arch=v%d)\n", __HVX_ARCH__);
    return 0;
}
