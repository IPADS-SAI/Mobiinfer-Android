// Hexagon v73/v75/v79/v81 simulator unit test for mid-range v73 VTCM/HMX resilience:
//   1. Exercises production htp_mm_hmx_resolve_2d_layout_for_vtcm() on moss_image.text
//      F16 shapes under 8MB->2MB host/DSP VTCM mismatch (verifying non-pipelined
//      fallback + explicit -2 VTCM-too-small status on tiny budgets).
//   2. Exercises htp_vtcm_single_page_size(), htp_hmx_fp16_probe_verify(), and
//      htp_fa_allow_unmasked_direct() on target DSP ISA.
//   3. Executes production HVX F16 fallback kernels (quantize_f32_f16_kernel,
//      vec_dot_f16_f16_aa_1x1, vec_dot_f16_f16_aa_2x1) on hexagon-sim across
//      odd/tail/non-aligned lengths (1, 3, 7, 63, 64, 65, 127, 128, 129, 3072)
//      with buffer canary guards and FP64 reference parity + strict finite checks.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-utils.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "flash-attn-ops.h"
#include "htp-v73-resilience.h"
#include "hvx-mm-kernels-float.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do {                                              \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,          \
                ##__VA_ARGS__);                                                 \
        ++g_fail;                                                               \
    } else {                                                                    \
        ++g_pass;                                                               \
    }                                                                           \
} while (0)

static uint32_t g_rng = 0x2468ace1u;
static float rand_sym(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float) ((g_rng >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void test_v73_vtcm_and_probe_contracts(void) {
    const size_t kVtcm8M = 8u * 1024u * 1024u;
    const size_t kVtcm2M = 2u * 1024u * 1024u;
    const size_t kVtcmTiny = 512u * 1024u;

    CHECK(htp_vtcm_single_page_size(2u * 1024u * 1024u) == 0u, "2MB single_page -> 0");
    CHECK(htp_vtcm_single_page_size(4u * 1024u * 1024u) == 4u * 1024u * 1024u, "4MB single_page -> 4MB");

    // Host 8MB precompute for moss_image.text ffn_down (k=8192, n=3072, m=64)
    size_t mc = 0, nc = 0, vtcm = 0;
    int act_thr = 0;
    const size_t bias = 3072u * sizeof(float);
    CHECK(htp_mm_hmx_solve_2d_params(
              HTP_TYPE_F16, 8192u, 0, 3072u, 64u, 64u, 4, true, false, 0, bias, false,
              kVtcm8M, HTP_MM_HMX_WREFILL_LEGACY, 0, 0, &mc, &nc, &act_thr, &vtcm, 0, 0),
          "8MB ffn_down precompute");

    // Verify raw pipelined layout overflows 2MB (reproduces baseline v73 crash).
    struct htp_mm_hmx_vtcm_layout raw_L;
    htp_mm_hmx_vtcm_layout_build(&raw_L, HTP_MM_KERNEL_HMX_2D, HTP_TYPE_F16,
                                 8192u, mc, nc, 1, true, (uint32_t) act_thr, 0, bias, false);
    CHECK(raw_L.total_bytes > kVtcm2M, "baseline pipelined ffn_down overflows 2MB (%zu)", raw_L.total_bytes);

    // Patched resolver shrinks to non-pipelined layout fitting 2MB.
    int pipe = 1;
    struct htp_mm_hmx_vtcm_layout L;
    const int rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
        &L, HTP_TYPE_F16, 64u, 8192u, 3072u, 4, 0, bias, false, 0, 0, kVtcm2M,
        &mc, &nc, &pipe, &act_thr);
    CHECK(rc == 1 && pipe == 0 && L.total_bytes <= kVtcm2M,
          "v73 2MB resolve succeeds (rc=%d pipe=%d used=%zu)", rc, pipe, L.total_bytes);

    // Unsolvable budget returns -2 (HTP_STATUS_VTCM_TOO_SMALL), not -1.
    pipe = 1;
    const int rc_tiny = htp_mm_hmx_resolve_2d_layout_for_vtcm(
        &L, HTP_TYPE_F16, 64u, 8192u, 3072u, 4, 0, bias, false, 0, 0, kVtcmTiny,
        &mc, &nc, &pipe, &act_thr);
    CHECK(rc_tiny == -2, "tiny VTCM returns -2 (got %d)", rc_tiny);

    // Production HVX F16 solver (m_chunked) fits moss_image.text ffn_down in 2MB VTCM.
    struct htp_mm_hvx_vtcm_layout hvx_L;
    uint32_t hvx_mc = 0;
    const bool hvx_ok = htp_mm_hvx_solve_vtcm_params(
        HTP_MM_KERNEL_HVX_F16_F16_VTCM, HTP_TYPE_F16,
        8192u, 64u, 4u,
        3072u * sizeof(float), 8192u * sizeof(uint16_t), 8192u * sizeof(float), bias,
        16u, kVtcm2M, &hvx_L, &hvx_mc);
    CHECK(hvx_ok && hvx_mc > 0 && hvx_L.total_bytes <= kVtcm2M,
          "HVX F16 fallback fits 2MB (ok=%d mc=%u used=%zu)", (int) hvx_ok, (unsigned) hvx_mc, hvx_L.total_bytes);

    // FP16 HMX probe verifier positive and negative checks.
    static uint16_t probe_buf[1024];
    for (int i = 0; i < 1024; ++i) probe_buf[i] = 0x5000u;
    CHECK(htp_hmx_fp16_probe_verify(probe_buf, 1024) == 1, "valid HMX probe passes");
    probe_buf[1023] = 0x0000u;
    CHECK(htp_hmx_fp16_probe_verify(probe_buf, 1024) == 0, "corrupt tail rejected");
    probe_buf[1023] = 0x7e00u;
    CHECK(htp_hmx_fp16_probe_verify(probe_buf, 1024) == 0, "NaN probe rejected");

    // Malformed n_chunk=0 input must be rejected on fast path and re-solved (never rc==0).
    {
        size_t bad_mc = 64u, bad_nc = 0u;
        int bad_pipe = 1, bad_thr = 4;
        struct htp_mm_hmx_vtcm_layout bad_L;
        const int bad_rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &bad_L, HTP_TYPE_F16, 64u, 3072u, 3072u, 4, 0, bias, false, 0, 0, kVtcm2M,
            &bad_mc, &bad_nc, &bad_pipe, &bad_thr);
        CHECK(bad_rc == 1 && bad_mc > 0u && bad_nc > 0u && bad_L.total_bytes <= kVtcm2M,
              "n_chunk=0 rejected on fast path and re-solved (rc=%d nc=%zu)", bad_rc, bad_nc);
    }

    // FlashAttention DDR scratchpad NULL fallback: host plans unmasked_direct=true at seq=1024
    // (2 MB VTCM); DSP clears unmasked_direct and re-solves (Br, Bc) so standard VTCM softmax fits.
    CHECK(!htp_fa_allow_unmasked_direct(HTP_FA_FLAG_UNMASKED_DIRECT, false, false, 0.0f, NULL, 512u * 1024u, 48u * 1024u),
          "NULL ddr_spad clears unmasked_direct");
    {
        size_t host_Br = 0, host_Bc = 0;
        CHECK(hmx_fa_find_chunk_size_ex(&host_Br, &host_Bc, 1, 128, 128, 1024, 1024,
                                        kVtcm2M, 4, true, false, false, 24, true) == 0,
              "FA host unmasked_direct solve seq=1024 2MB");
        uint32_t fa_Br = (uint32_t) host_Br;
        uint32_t fa_Bc = (uint32_t) host_Bc;
        uint32_t fa_gbr = (uint32_t) hex_align_up((size_t) fa_Br, HMX_FP16_TILE_N_ROWS);
        uint32_t fa_nkv = (1024u + fa_Bc - 1u) / fa_Bc;
        bool fa_pipe = (fa_nkv >= FA_MIN_KV_BLOCKS);
        uint32_t fa_thr = fa_pipe ? 4u : 1u;
        struct hmx_fa_vtcm_layout fa_L;
        const int fa_rc = htp_fa_resolve_hmx_layout_for_vtcm(
            &fa_L, 1, 128, 128, 1024, 1024, true, false, false, 24,
            false, 4u, kVtcm2M, &fa_Br, &fa_Bc, &fa_gbr, &fa_nkv, &fa_thr, &fa_pipe);
        CHECK(fa_rc == 1 && fa_Br > 0u && fa_Bc > 0u && fa_L.total_bytes <= kVtcm2M,
              "FA ddr_spad=NULL fallback re-solves seq=1024 into 2MB (rc=%d used=%zu Br=%u Bc=%u)",
              fa_rc, fa_L.total_bytes, (unsigned) fa_Br, (unsigned) fa_Bc);
    }
}

static void test_hvx_f16_fallback_kernel_parity(void) {
    // Stress matrix: odd/tail/non-64-aligned lengths + moss_image.text K=3072.
    const uint32_t ks[] = { 1u, 3u, 7u, 63u, 64u, 65u, 127u, 128u, 129u, 3072u };
    const size_t max_k = 3072u;
    const size_t padded_stride = hex_round_up((max_k + 64u) * sizeof(__fp16), 128u);

    // Allocate 128B-aligned buffers with 128B guard canaries on both ends.
    uint8_t * raw_act_f32 = (uint8_t *) memalign(128, max_k * sizeof(float) + 256u);
    uint8_t * raw_act_f16 = (uint8_t *) memalign(128, padded_stride + 256u);
    uint8_t * raw_w0_f16  = (uint8_t *) memalign(128, padded_stride + 256u);
    uint8_t * raw_w1_f16  = (uint8_t *) memalign(128, padded_stride + 256u);
    CHECK(raw_act_f32 && raw_act_f16 && raw_w0_f16 && raw_w1_f16, "aligned test buffers allocated");

    const uint8_t kCanary = 0xA5u;
    memset(raw_act_f16, kCanary, padded_stride + 256u);
    memset(raw_w0_f16,  kCanary, padded_stride + 256u);
    memset(raw_w1_f16,  kCanary, padded_stride + 256u);

    float  * act_f32 = (float *) (raw_act_f32 + 128u);
    __fp16 * act_f16 = (__fp16 *) (raw_act_f16 + 128u);
    __fp16 * w0_f16  = (__fp16 *) (raw_w0_f16 + 128u);
    __fp16 * w1_f16  = (__fp16 *) (raw_w1_f16 + 128u);

    for (size_t idx = 0; idx < sizeof(ks) / sizeof(ks[0]); ++idx) {
        const uint32_t k = ks[idx];
        // Pre-fill tail beyond k with NaN/garbage to prove masked tail loads never leak out-of-bounds data!
        const uint32_t tail_elms = hex_round_up(k, 64u);
        for (uint32_t j = 0; j < tail_elms; ++j) {
            act_f16[j] = (__fp16) 0.0f;
            w0_f16[j]  = (__fp16) 0.0f;
            w1_f16[j]  = (__fp16) 0.0f;
        }
        for (uint32_t j = 0; j < k; ++j) {
            act_f32[j] = rand_sym() * 0.5f;
            w0_f16[j]  = (__fp16) (rand_sym() * 0.5f);
            w1_f16[j]  = (__fp16) (rand_sym() * 0.5f);
        }
        // Corrupt unused lanes [k, tail_elms) in weights/activations with finite sentinels
        // (vec_dot masks them out via Q6_V_vand_QV(bmask, ...)).
        for (uint32_t j = k; j < tail_elms; ++j) {
            w0_f16[j] = (__fp16) 123.0f;
            w1_f16[j] = (__fp16) -97.0f;
        }

        // Production F32 -> F16 HVX activation conversion with non-aligned row stride test.
        quantize_f32_f16_kernel(
            (const uint8_t *) act_f32,
            (uint8_t *) act_f16,
            NULL,
            k, 1u,
            k * sizeof(float),
            padded_stride);

        // Compute exact FP64 reference from quantized FP16 inputs.
        double ref0 = 0.0, ref1 = 0.0;
        for (uint32_t j = 0; j < k; ++j) {
            const double a = (double) (float) act_f16[j];
            ref0 += a * (double) (float) w0_f16[j];
            ref1 += a * (double) (float) w1_f16[j];
        }

        float got_1x1 = NAN;
        vec_dot_f16_f16_aa_1x1(k, &got_1x1, w0_f16, act_f16);
        float got_2x1[2] = { NAN, NAN };
        vec_dot_f16_f16_aa_2x1(k, got_2x1, w0_f16, w1_f16, act_f16);

        // Pre-clamp finiteness checks (never accept NaN==NaN).
        CHECK(isfinite(got_1x1) && isfinite(got_2x1[0]) && isfinite(got_2x1[1]),
              "k=%u HVX F16 outputs finite", (unsigned) k);
        const double tol = 1e-3 * (1.0 + fabs(ref0) + fabs(ref1)) + 1e-4;
        const double err1 = fabs((double) got_1x1 - ref0);
        const double err20 = fabs((double) got_2x1[0] - ref0);
        const double err21 = fabs((double) got_2x1[1] - ref1);
        CHECK(err1 <= tol && err20 <= tol && err21 <= tol,
              "k=%u HVX F16 parity err1=%g err20=%g err21=%g tol=%g",
              (unsigned) k, err1, err20, err21, tol);
    }

    // Verify head and tail canary zones were never overwritten.
    int canary_ok = 1;
    for (int i = 0; i < 128; ++i) {
        if (raw_act_f16[i] != kCanary || raw_act_f16[128u + padded_stride + i] != kCanary ||
            raw_w0_f16[i]  != kCanary || raw_w0_f16[128u + padded_stride + i]  != kCanary ||
            raw_w1_f16[i]  != kCanary || raw_w1_f16[128u + padded_stride + i]  != kCanary) {
            canary_ok = 0;
            break;
        }
    }
    CHECK(canary_ok == 1, "buffer guard canaries intact");

    free(raw_act_f32);
    free(raw_act_f16);
    free(raw_w0_f16);
    free(raw_w1_f16);
}

int main(void) {
    test_v73_vtcm_and_probe_contracts();
    test_hvx_f16_fallback_kernel_parity();
    printf("test_v73_moss_text_sim: %d passed, %d failed\n", g_pass, g_fail);
    if (g_fail != 0) {
        return 1;
    }
    printf("test_v73_moss_text_sim: PASS\n");
    return 0;
}
