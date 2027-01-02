// Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, Hadamard+TQ4_0/TQ3_0 FA accuracy,
// and HW-VTCM Pcycles benchmark for TurboQuant KV Cache (GGML_TYPE_TQ4_0 & GGML_TYPE_TQ3_0):
//   1. hvx_quantize_row_tq{4,3}_0_f32: bit-exact parity vs GGML CPU reference, edge cases, sentinels
//   2. fa_hvx_dequant_tq{4,3}_0_block & hvx_dequantize_row_flat_tq{4,3}_0_f32:
//      in-place HW-VTCM multi-row dequant across D = 128, 256, 384
//   3. Fused fa_hmx_interleave_{k,v}_tq{4,3}_0: bit-exact parity vs dequant + hmx_interleave
//      across D = 128, 256, 384 (odd & even rows)
//   4. End-to-end op_flash_attn_ext (HVX on HW VTCM) comparing F16 vs Q8_0 vs K8V4 vs K4V4 vs
//      TQ4_0+TQ4_0 vs TQ4_0+TQ3_0 with Hadamard FWHT rotation on outlier-heavy K/V, plus
//      clean HTP_STATUS_NO_SUPPORT rejection for D=64 < 128
//   5. HW-VTCM Pcycles benchmark comparing Q8_0 vs Q4_0 vs TQ4_0 vs TQ3_0 across quant, dequant,
//      HMX K/V tile interleave, and end-to-end FA (always with use_hw_vtcm = true).

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sim-stubs.h"
#include "hvx-hadamard.h"
#include "flash-attn-ops.c"

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static unsigned int g_last_wq_workers = 0;

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    static dma_queue               th_dma[8];
    static struct htp_thread_trace th_tr[8];
    g_last_wq_workers = n_workers;
    for (unsigned int i = 0; i < n_workers; ++i) {
        th_dma[i].h = 0;
        th_dma[i].t = 0;
        htp_thread_t th = { &th_dma[i], &th_tr[i] };
        fn(&th, n_workers, i, data);
    }
}

// ============================================================================
// Hardware VTCM mapping (always enabled, including --bench-only)
// ============================================================================
#define SIM_VTCM_SIZE (4u << 20)

static uint8_t * g_vtcm = NULL;

static void init_hw_vtcm(bool use_hw_vtcm) {
    if (use_hw_vtcm) {
        const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
        const uint32_t vtcm_va = (uint32_t) vtcm_pa;
        add_translation_extended(1, (void *) (uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
        g_vtcm = (uint8_t *) (uintptr_t) vtcm_va;
        memset(g_vtcm, 0, SIM_VTCM_SIZE);
    }
}

// ============================================================================
// Deterministic PRNG & GGML CPU reference helpers
// ============================================================================
static uint32_t g_rng = 0x2468ACE1u;
static inline float next_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return lo + ((float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f)) * (hi - lo);
}

static inline int is_nonfinite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (u & 0x7F800000u) == 0x7F800000u;
}

static inline uint16_t ref_f32_to_f16(float x) {
    union { __fp16 h; uint16_t u; } cvt;
    cvt.h = (__fp16) x;
    return cvt.u;
}

static inline float ref_f16_to_f32(uint16_t u) {
    union { __fp16 h; uint16_t u; } cvt;
    cvt.u = u;
    return (float) cvt.h;
}

static const uint16_t k_tq4_lut[16] = {
    0x301du, 0x3638u, 0x3943u, 0x3b8cu, 0x3d08u, 0x3e7au, 0x4024u, 0x4178u,
    0xb01du, 0xb638u, 0xb943u, 0xbb8cu, 0xbd08u, 0xbe7au, 0xc024u, 0xc178u,
};

static const uint16_t k_tq3_lut[8] = {
    0x33d8u, 0x3a0du, 0x3d60u, 0x404eu,
    0xb3d8u, 0xba0du, 0xbd60u, 0xc04eu,
};

static float ref_blk128_rms(const float * x, uint16_t * out_d) {
    float sum_sq = 0.0f;
    for (int j = 0; j < 128; ++j) sum_sq += x[j] * x[j];
    if (!(sum_sq > 0.0f) || isinf(sum_sq) || isnan(sum_sq)) {
        *out_d = 0u;
        return 0.0f;
    }
    float rms = sqrtf(sum_sq / 128.0f);
    if (!(rms > 0.0f) || isinf(rms) || isnan(rms)) {
        *out_d = 0u;
        return 0.0f;
    }
    if (rms > 65504.0f) rms = 65504.0f;
    const uint16_t sig = ref_f32_to_f16(rms);
    if ((sig & 0x7FFFu) < 0x0400u || (sig & 0x7C00u) == 0x7C00u) {
        *out_d = 0u;
        return 0.0f;
    }
    *out_d = sig;
    const float sq = ref_f16_to_f32(sig);
    return (sq > 0.0f) ? (1.0f / sq) : 0.0f;
}

static void cpu_quantize_tq4_0_ref(block_tq4_0 * dst, const float * src, uint32_t n) {
    const uint32_t nb = n / 128u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float * xb = src + b * 128u;
        uint16_t sig = 0u;
        const float inv = ref_blk128_rms(xb, &sig);
        uint8_t codes[128];
        for (int j = 0; j < 128; ++j) {
            const uint16_t h = ref_f32_to_f16(xb[j] * inv);
            const uint16_t ah = h & 0x7FFFu;
            uint8_t m = (ah > 0x3423u) + (ah > 0x382fu) + (ah > 0x3a67u) + (ah > 0x3c67u)
                      + (ah > 0x3dc1u) + (ah > 0x3f61u) + (ah > 0x40ceu);
            const uint8_t neg = ((h & 0x8000u) != 0u && ah != 0u && ah <= 0x7C00u) ? 8u : 0u;
            codes[j] = (uint8_t) (m | neg);
        }
        for (int j = 0; j < 64; ++j) dst[b].qs[j] = (uint8_t) (codes[j] | (codes[j + 64] << 4));
        dst[b].d = sig;
    }
}

static void cpu_quantize_tq3_0_ref(block_tq3_0 * dst, const float * src, uint32_t n) {
    const uint32_t nb = n / 128u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float * xb = src + b * 128u;
        uint16_t sig = 0u;
        const float inv = ref_blk128_rms(xb, &sig);
        uint8_t mags[128], signs[128];
        for (int j = 0; j < 128; ++j) {
            const uint16_t h = ref_f32_to_f16(xb[j] * inv);
            const uint16_t ah = h & 0x7FFFu;
            mags[j]  = (uint8_t) ((ah > 0x3801u) + (ah > 0x3c33u) + (ah > 0x3efeu));
            signs[j] = ((h & 0x8000u) != 0u && ah != 0u && ah <= 0x7C00u) ? 1u : 0u;
        }
        for (int j = 0; j < 32; ++j) {
            dst[b].lo2[j] = (uint8_t) (mags[j] | (mags[j + 64] << 2) | (mags[j + 32] << 4) | (mags[j + 96] << 6));
        }
        memset(dst[b].hi1, 0, 16);
        for (int j = 0; j < 64; ++j) {
            const int b0 = 2 * j, b1 = 2 * j + 1;
            if (signs[j])      dst[b].hi1[b0 >> 3] |= (uint8_t) (1u << (b0 & 7));
            if (signs[j + 64]) dst[b].hi1[b1 >> 3] |= (uint8_t) (1u << (b1 & 7));
        }
        dst[b].d = sig;
    }
}

static void cpu_dequantize_tq4_0_f16_ref(__fp16 * dst, const block_tq4_0 * src, uint32_t n) {
    const uint32_t nb = n / 128u;
    for (uint32_t b = 0; b < nb; ++b) {
        union { __fp16 h; uint16_t u; } d_u = { .u = src[b].d };
        for (int j = 0; j < 64; ++j) {
            const uint8_t q = src[b].qs[j];
            union { __fp16 h; uint16_t u; } c0 = { .u = k_tq4_lut[q & 0x0Fu] };
            union { __fp16 h; uint16_t u; } c1 = { .u = k_tq4_lut[q >> 4] };
            dst[b * 128u + j]      = c0.h * d_u.h;
            dst[b * 128u + j + 64] = c1.h * d_u.h;
        }
    }
}

static void cpu_dequantize_tq3_0_f16_ref(__fp16 * dst, const block_tq3_0 * src, uint32_t n) {
    const uint32_t nb = n / 128u;
    for (uint32_t b = 0; b < nb; ++b) {
        union { __fp16 h; uint16_t u; } d_u = { .u = src[b].d };
        for (int j = 0; j < 32; ++j) {
            const uint8_t q = src[b].lo2[j];
            const int b0 = 2 * j, b1 = 2 * j + 1, b2 = 2 * (j + 32), b3 = 2 * (j + 32) + 1;
            const uint8_t s0 = (src[b].hi1[b0 >> 3] >> (b0 & 7)) & 1u;
            const uint8_t s1 = (src[b].hi1[b1 >> 3] >> (b1 & 7)) & 1u;
            const uint8_t s2 = (src[b].hi1[b2 >> 3] >> (b2 & 7)) & 1u;
            const uint8_t s3 = (src[b].hi1[b3 >> 3] >> (b3 & 7)) & 1u;
            union { __fp16 h; uint16_t u; } c0 = { .u = k_tq3_lut[(q & 3u)        | (s0 << 2)] };
            union { __fp16 h; uint16_t u; } c1 = { .u = k_tq3_lut[((q >> 2) & 3u) | (s1 << 2)] };
            union { __fp16 h; uint16_t u; } c2 = { .u = k_tq3_lut[((q >> 4) & 3u) | (s2 << 2)] };
            union { __fp16 h; uint16_t u; } c3 = { .u = k_tq3_lut[((q >> 6) & 3u) | (s3 << 2)] };
            dst[b * 128u + j]      = c0.h * d_u.h;
            dst[b * 128u + j + 64] = c1.h * d_u.h;
            dst[b * 128u + j + 32] = c2.h * d_u.h;
            dst[b * 128u + j + 96] = c3.h * d_u.h;
        }
    }
}

// Anti-DCE volatile function pointers for timing benchmarks (Lesson #24)
typedef void (*quant_q_fn_t)(uint8_t * restrict, const float * restrict, uint32_t);
typedef void (*quant_tq_fn_t)(uint8_t * restrict, const float * restrict, uint32_t);
typedef void (*dequant_blk_fn_t)(uint8_t *, size_t, uint32_t, uint32_t);
typedef void (*interleave_k_fn_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t, uint32_t, size_t, uint32_t, uint32_t);
typedef void (*interleave_v_fn_t)(__fp16 * restrict, const uint8_t * restrict, uint32_t, uint32_t, size_t, uint32_t, uint32_t, uint32_t);

static void (*volatile g_fn_q8_quant)(void * restrict, const float * restrict, int)        = hvx_quantize_row_q8_0_f32;
static void (*volatile g_fn_q4_quant)(void * restrict, const float * restrict, int)        = hvx_quantize_row_q4_0_f32;
static quant_tq_fn_t     volatile g_fn_tq4_quant = hvx_quantize_row_tq4_0_f32;
static quant_tq_fn_t     volatile g_fn_tq3_quant = hvx_quantize_row_tq3_0_f32;
static dequant_blk_fn_t  volatile g_fn_q8_dq     = fa_hvx_dequant_q8_0_block;
static dequant_blk_fn_t  volatile g_fn_q4_dq     = fa_hvx_dequant_q4_0_block;
static dequant_blk_fn_t  volatile g_fn_tq4_dq    = fa_hvx_dequant_tq4_0_block;
static dequant_blk_fn_t  volatile g_fn_tq3_dq    = fa_hvx_dequant_tq3_0_block;
static interleave_k_fn_t volatile g_fn_q8_ik     = fa_hmx_interleave_k_q8_0;
static interleave_k_fn_t volatile g_fn_q4_ik     = fa_hmx_interleave_k_q4_0;
static interleave_k_fn_t volatile g_fn_tq4_ik    = fa_hmx_interleave_k_tq4_0;
static interleave_k_fn_t volatile g_fn_tq3_ik    = fa_hmx_interleave_k_tq3_0;
static interleave_v_fn_t volatile g_fn_q8_iv     = fa_hmx_interleave_v_q8_0;
static interleave_v_fn_t volatile g_fn_q4_iv     = fa_hmx_interleave_v_q4_0;
static interleave_v_fn_t volatile g_fn_tq4_iv    = fa_hmx_interleave_v_tq4_0;
static interleave_v_fn_t volatile g_fn_tq3_iv    = fa_hmx_interleave_v_tq3_0;

// ============================================================================
// Test 1: Quantize parity (HVX vs GGML CPU reference + sentinels + edge cases)
// ============================================================================
static void test_tq_quantize_parity(void) {
    static float   src[512] __attribute__((aligned(128)));
    static uint8_t hvx_buf[1024] __attribute__((aligned(128)));
    static uint8_t ref_buf[1024] __attribute__((aligned(128)));

    const uint32_t dims[] = { 128u, 256u, 384u };
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D = dims[di];
        for (int tc = 0; tc < 4; ++tc) {
            for (uint32_t i = 0; i < D; ++i) {
                if (tc == 0)      src[i] = 0.0f;
                else if (tc == 1) src[i] = next_f32(-1e-8f, 1e-8f); // subnormal RMS -> flushed to 0
                else if (tc == 2) src[i] = (i == 0u) ? -0.0f : next_f32(-3.0f, 3.0f);
                else              src[i] = next_f32(-2500.0f, 2500.0f);
            }

            const size_t tq4_bytes = (D / 128u) * sizeof(block_tq4_0);
            memset(hvx_buf, 0xA5, sizeof(hvx_buf));
            memset(ref_buf, 0xA5, sizeof(ref_buf));
            g_fn_tq4_quant(hvx_buf + 16u, src, D);
            cpu_quantize_tq4_0_ref((block_tq4_0 *) (ref_buf + 16u), src, D);
            CHECK(memcmp(hvx_buf, ref_buf, 16u + tq4_bytes + 16u) == 0,
                  "TQ4_0 quantize mismatch D=%u tc=%d", (unsigned) D, tc);

            const size_t tq3_bytes = (D / 128u) * sizeof(block_tq3_0);
            memset(hvx_buf, 0x5A, sizeof(hvx_buf));
            memset(ref_buf, 0x5A, sizeof(ref_buf));
            g_fn_tq3_quant(hvx_buf + 16u, src, D);
            cpu_quantize_tq3_0_ref((block_tq3_0 *) (ref_buf + 16u), src, D);
            CHECK(memcmp(hvx_buf, ref_buf, 16u + tq3_bytes + 16u) == 0,
                  "TQ3_0 quantize mismatch D=%u tc=%d", (unsigned) D, tc);
        }
    }
    printf("[Test 1] TQ4_0 & TQ3_0 quantize bit-exact parity (D=128,256,384 + edges + sentinels): OK\n");
}

// ============================================================================
// Test 2: In-place VTCM block dequant & flat F32 dequant parity
// ============================================================================
static void test_tq_dequant_parity(void) {
    static float  src[384] __attribute__((aligned(128)));
    static __fp16 ref_f16[384] __attribute__((aligned(128)));
    static float  got_f32[384] __attribute__((aligned(128)));

    const uint32_t dims[] = { 128u, 256u, 384u };
    const uint32_t nrows  = 7u; // exercises both 2-row paired fast path and odd tail

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D      = dims[di];
        const size_t   stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        uint8_t * vtcm_q4 = g_vtcm;
        uint8_t * vtcm_q3 = g_vtcm + 65536u;
        memset(vtcm_q4, 0, nrows * stride);
        memset(vtcm_q3, 0, nrows * stride);

        static __fp16 exp_q4[7 * 384];
        static __fp16 exp_q3[7 * 384];

        for (uint32_t r = 0; r < nrows; ++r) {
            for (uint32_t i = 0; i < D; ++i) {
                src[i] = (r == 0u) ? 0.0f : next_f32(-4.0f, 4.0f);
            }
            g_fn_tq4_quant(vtcm_q4 + r * stride, src, D);
            g_fn_tq3_quant(vtcm_q3 + r * stride, src, D);
            cpu_dequantize_tq4_0_f16_ref(exp_q4 + r * D, (const block_tq4_0 *) (vtcm_q4 + r * stride), D);
            cpu_dequantize_tq3_0_f16_ref(exp_q3 + r * D, (const block_tq3_0 *) (vtcm_q3 + r * stride), D);

            // Also verify flat F32 dequantizer (tight buffer, zero tail pad!)
            static uint8_t tight_q4[3 * sizeof(block_tq4_0)];
            static uint8_t tight_q3[3 * sizeof(block_tq3_0)];
            memcpy(tight_q4, vtcm_q4 + r * stride, (D / 128u) * sizeof(block_tq4_0));
            memcpy(tight_q3, vtcm_q3 + r * stride, (D / 128u) * sizeof(block_tq3_0));

            hvx_dequantize_row_flat_tq4_0_f32(got_f32, tight_q4, D);
            for (uint32_t i = 0; i < D; ++i) {
                const float e = (float) exp_q4[r * D + i];
                CHECK(fabsf(got_f32[i] - e) <= 1e-3f * (1.0f + fabsf(e)),
                      "flat TQ4 F32 mismatch D=%u r=%u i=%u got=%g exp=%g", (unsigned) D, (unsigned) r, (unsigned) i, got_f32[i], e);
            }
            hvx_dequantize_row_flat_tq3_0_f32(got_f32, tight_q3, D);
            for (uint32_t i = 0; i < D; ++i) {
                const float e = (float) exp_q3[r * D + i];
                CHECK(fabsf(got_f32[i] - e) <= 1e-3f * (1.0f + fabsf(e)),
                      "flat TQ3 F32 mismatch D=%u r=%u i=%u got=%g exp=%g", (unsigned) D, (unsigned) r, (unsigned) i, got_f32[i], e);
            }
        }

        g_fn_tq4_dq(vtcm_q4, stride, nrows, D);
        g_fn_tq3_dq(vtcm_q3, stride, nrows, D);

        for (uint32_t r = 0; r < nrows; ++r) {
            const uint16_t * g4 = (const uint16_t *) (vtcm_q4 + r * stride);
            const uint16_t * e4 = (const uint16_t *) (exp_q4 + r * D);
            const uint16_t * g3 = (const uint16_t *) (vtcm_q3 + r * stride);
            const uint16_t * e3 = (const uint16_t *) (exp_q3 + r * D);
            for (uint32_t i = 0; i < D; ++i) {
                const float dg4 = fabsf(ref_f16_to_f32(g4[i]) - ref_f16_to_f32(e4[i]));
                const float dg3 = fabsf(ref_f16_to_f32(g3[i]) - ref_f16_to_f32(e3[i]));
                CHECK(dg4 <= 1e-3f * (1.0f + fabsf(ref_f16_to_f32(e4[i]))),
                      "block TQ4 dequant mismatch D=%u r=%u i=%u", (unsigned) D, (unsigned) r, (unsigned) i);
                CHECK(dg3 <= 1e-3f * (1.0f + fabsf(ref_f16_to_f32(e3[i]))),
                      "block TQ3 dequant mismatch D=%u r=%u i=%u", (unsigned) D, (unsigned) r, (unsigned) i);
            }
        }
    }
    (void) ref_f16;
    printf("[Test 2] TQ4_0 & TQ3_0 VTCM block & flat F32 dequant parity (D=128,256,384): OK\n");
}

// ============================================================================
// Test 3: Fused HMX K/V tile interleave bit-exact parity vs dequant + interleave
// ============================================================================
static void test_tq_hmx_interleave_parity(void) {
    static float src[384] __attribute__((aligned(128)));
    const uint32_t dims[]   = { 128u, 256u, 384u };
    const uint32_t counts[] = { 32u, 37u, 64u };

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        const uint32_t D      = dims[di];
        const size_t   stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci) {
            const uint32_t nrows   = counts[ci];
            const uint32_t pad_r   = (nrows + 31u) & ~31u;
            const uint32_t n_rt    = pad_r / 32u;
            const size_t   tbytes  = (size_t) n_rt * (D / 32u) * HMX_FP16_TILE_SIZE;

            uint8_t * vtcm_raw = g_vtcm;
            uint8_t * vtcm_f16 = vtcm_raw + hex_round_up(pad_r * stride, 256u);
            __fp16  * tiles_fu = (__fp16 *) (vtcm_f16 + hex_round_up(pad_r * stride, 256u));
            __fp16  * tiles_rf = (__fp16 *) ((uint8_t *) tiles_fu + hex_round_up(tbytes, 256u));

            for (int is_tq3 = 0; is_tq3 <= 1; ++is_tq3) {
                memset(vtcm_raw, 0, pad_r * stride);
                for (uint32_t r = 0; r < nrows; ++r) {
                    for (uint32_t i = 0; i < D; ++i) src[i] = next_f32(-3.0f, 3.0f);
                    if (is_tq3) g_fn_tq3_quant(vtcm_raw + r * stride, src, D);
                    else        g_fn_tq4_quant(vtcm_raw + r * stride, src, D);
                }
                memcpy(vtcm_f16, vtcm_raw, nrows * stride);
                if (is_tq3) g_fn_tq3_dq(vtcm_f16, stride, nrows, D);
                else        g_fn_tq4_dq(vtcm_f16, stride, nrows, D);

                // K tiles
                memset(tiles_fu, 0xCC, tbytes);
                memset(tiles_rf, 0xCC, tbytes);
                if (is_tq3) g_fn_tq3_ik(tiles_fu, vtcm_raw, nrows, D, stride, 0u, pad_r);
                else        g_fn_tq4_ik(tiles_fu, vtcm_raw, nrows, D, stride, 0u, pad_r);
                hmx_interleave_rows_to_tiles(tiles_rf, (const __fp16 *) vtcm_f16, nrows, D, stride / sizeof(__fp16), 0u, pad_r);
                CHECK(memcmp(tiles_fu, tiles_rf, tbytes) == 0,
                      "HMX K interleave mismatch type=%s D=%u nrows=%u", is_tq3 ? "TQ3_0" : "TQ4_0", (unsigned) D, (unsigned) nrows);

                // V tiles
                memset(tiles_fu, 0x00, tbytes);
                memset(tiles_rf, 0x00, tbytes);
                if (is_tq3) g_fn_tq3_iv(tiles_fu, vtcm_raw, nrows, D, stride, n_rt, 0u, nrows);
                else        g_fn_tq4_iv(tiles_fu, vtcm_raw, nrows, D, stride, n_rt, 0u, nrows);
                hmx_interleave_cols_to_tiles(tiles_rf, (const __fp16 *) vtcm_f16, nrows, D, stride / sizeof(__fp16), n_rt, 0u, nrows);
                CHECK(memcmp(tiles_fu, tiles_rf, tbytes) == 0,
                      "HMX V interleave mismatch type=%s D=%u nrows=%u", is_tq3 ? "TQ3_0" : "TQ4_0", (unsigned) D, (unsigned) nrows);
            }
        }
    }
    printf("[Test 3] Fused HMX K/V tile interleave bit-exact parity (TQ4_0 & TQ3_0, D=128,256,384): OK\n");
}

// ============================================================================
// Test 4: End-to-End HVX FA on HW VTCM (F16 vs Q8_0 vs K8V4 vs K4V4 vs TQ4 vs TQ4+TQ3)
// ============================================================================
#define FA_D   256u
#define FA_S   256u
#define FA_HQ  4u
#define FA_HKV 1u

static float   g_fa_q_f32[FA_HQ * FA_D]    __attribute__((aligned(128)));
static float   g_fa_q_rot[FA_HQ * FA_D]    __attribute__((aligned(128)));
static float   g_fa_k_f32[FA_S  * FA_D]    __attribute__((aligned(128)));
static float   g_fa_v_f32[FA_S  * FA_D]    __attribute__((aligned(128)));
static float   g_fa_k_rot[FA_S  * FA_D]    __attribute__((aligned(128)));
static float   g_fa_v_rot[FA_S  * FA_D]    __attribute__((aligned(128)));
static __fp16  g_fa_k_f16[FA_S  * FA_D]    __attribute__((aligned(128)));
static __fp16  g_fa_v_f16[FA_S  * FA_D]    __attribute__((aligned(128)));
static uint8_t g_fa_k_q8[FA_S   * 272u]    __attribute__((aligned(128)));
static uint8_t g_fa_v_q8[FA_S   * 272u]    __attribute__((aligned(128)));
static uint8_t g_fa_k_q4[FA_S   * 144u]    __attribute__((aligned(128)));
static uint8_t g_fa_v_q4[FA_S   * 144u]    __attribute__((aligned(128)));
static uint8_t g_fa_k_tq4[FA_S  * 132u]    __attribute__((aligned(128)));
static uint8_t g_fa_v_tq4[FA_S  * 132u]    __attribute__((aligned(128)));
static uint8_t g_fa_v_tq3[FA_S  * 100u]    __attribute__((aligned(128)));

static float   g_fa_o_f16[FA_HQ * FA_D]    __attribute__((aligned(128)));
static float   g_fa_o_q8[FA_HQ * FA_D]     __attribute__((aligned(128)));
static float   g_fa_o_k8v4[FA_HQ * FA_D]   __attribute__((aligned(128)));
static float   g_fa_o_k4v4[FA_HQ * FA_D]   __attribute__((aligned(128)));
static float   g_fa_o_tq4[FA_HQ * FA_D]    __attribute__((aligned(128)));
static float   g_fa_o_tq43[FA_HQ * FA_D]   __attribute__((aligned(128)));
static uint8_t g_fa_ddr_spad[1024u * 1024u] __attribute__((aligned(128)));

static uint32_t sim_type_nb0(int t) {
    switch (t) {
        case HTP_TYPE_F16:   return 2u;
        case HTP_TYPE_Q8_0:  return 34u;
        case HTP_TYPE_Q4_0:  return 18u;
        case HTP_TYPE_TQ4_0: return 66u;
        case HTP_TYPE_TQ3_0: return 50u;
        default:             return 2u;
    }
}

static uint64_t run_hvx_fa_case(
        const float * q_ptr, const void * k_ptr, int k_type,
        const void * v_ptr, int v_type, float * out_ptr,
        uint32_t dim, bool measure_cycles, int expect_status) {
    struct htp_tensor t_q = {0}, t_k = {0}, t_v = {0}, t_dst = {0};
    const uint32_t k_rb = htp_tensor_get_row_size(k_type, dim);
    const uint32_t v_rb = htp_tensor_get_row_size(v_type, dim);

    t_q.data = (uint64_t) (uintptr_t) q_ptr;
    t_q.type = HTP_TYPE_F32;
    t_q.ne[0] = dim; t_q.ne[1] = 1; t_q.ne[2] = FA_HQ; t_q.ne[3] = 1;
    t_q.nb[0] = 4; t_q.nb[1] = dim * 4; t_q.nb[2] = dim * 4; t_q.nb[3] = FA_HQ * dim * 4;
    t_q.size  = t_q.nb[3];

    t_k.data = (uint64_t) (uintptr_t) k_ptr;
    t_k.type = k_type;
    t_k.ne[0] = dim; t_k.ne[1] = FA_S; t_k.ne[2] = FA_HKV; t_k.ne[3] = 1;
    t_k.nb[0] = sim_type_nb0(k_type);
    t_k.nb[1] = k_rb; t_k.nb[2] = FA_S * k_rb; t_k.nb[3] = FA_HKV * FA_S * k_rb;
    t_k.size  = t_k.nb[3];

    t_v.data = (uint64_t) (uintptr_t) v_ptr;
    t_v.type = v_type;
    t_v.ne[0] = dim; t_v.ne[1] = FA_S; t_v.ne[2] = FA_HKV; t_v.ne[3] = 1;
    t_v.nb[0] = sim_type_nb0(v_type);
    t_v.nb[1] = v_rb; t_v.nb[2] = FA_S * v_rb; t_v.nb[3] = FA_HKV * FA_S * v_rb;
    t_v.size  = t_v.nb[3];

    t_dst.data = (uint64_t) (uintptr_t) out_ptr;
    t_dst.type = HTP_TYPE_F32;
    t_dst.ne[0] = dim; t_dst.ne[1] = FA_HQ; t_dst.ne[2] = 1; t_dst.ne[3] = 1;
    t_dst.nb[0] = 4; t_dst.nb[1] = dim * 4; t_dst.nb[2] = FA_HQ * dim * 4; t_dst.nb[3] = t_dst.nb[2];
    t_dst.size  = t_dst.nb[3];

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base     = g_vtcm;
    ctx.vtcm_size     = SIM_VTCM_SIZE;
    ctx.n_hvx         = 1;
    ctx.n_hvx_div     = init_fastdiv_values(1);
    ctx.ddr_spad_base = g_fa_ddr_spad;
    ctx.ddr_spad_size = sizeof(g_fa_ddr_spad);
    ctx.mdev.count    = 1;
    static dma_queue main_dma;
    main_dma.h = main_dma.t = 0;
    ctx.dma[0] = &main_dma;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx       = &ctx;
    octx.src[0]    = &t_q;
    octx.src[1]    = &t_k;
    octx.src[2]    = &t_v;
    octx.dst       = &t_dst;
    octx.n_hvx     = 1;
    octx.n_hvx_div = init_fastdiv_values(1);

    struct htp_fa_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type              = HTP_FA_KERNEL_HVX;
    kp.n_hvx                    = 1;
    kp.G                        = FA_HQ / FA_HKV;
    kp.n_kv_blocks              = (FA_S + 63u) / 64u;
    kp.scale                    = 1.0f / sqrtf((float) dim);
    kp.broadcast_rk2            = init_fastdiv_values(FA_HQ / FA_HKV);
    kp.broadcast_rk3            = init_fastdiv_values(1);
    kp.broadcast_rv2            = init_fastdiv_values(FA_HQ / FA_HKV);
    kp.broadcast_rv3            = init_fastdiv_values(1);
    kp.u.hvx.src0_div21         = init_fastdiv_values(FA_HQ);
    kp.u.hvx.src0_div1          = init_fastdiv_values(1);
    kp.u.hvx.size_q_row_padded  = hex_round_up(dim * 4u, 128u);
    kp.u.hvx.size_k_row_padded  = hex_round_up(dim * 2u, 128u);
    kp.u.hvx.size_v_row_padded  = hex_round_up(dim * 2u, 128u);
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    uint64_t t0 = measure_cycles ? hexagon_sim_read_pcycles() : 0;
    const int st = op_flash_attn_ext(&octx);
    uint64_t t1 = measure_cycles ? hexagon_sim_read_pcycles() : 0;
    CHECK(st == expect_status, "op_flash_attn_ext status=%d expected=%d (k=%d v=%d dim=%u)",
          st, expect_status, k_type, v_type, (unsigned) dim);
    return t1 - t0;
}

static void init_fa_inputs(void) {
    for (uint32_t h = 0; h < FA_HQ; ++h) {
        for (uint32_t d = 0; d < FA_D; ++d) g_fa_q_f32[h * FA_D + d] = next_f32(-0.8f, 0.8f);
    }
    for (uint32_t s = 0; s < FA_S; ++s) {
        for (uint32_t d = 0; d < FA_D; ++d) {
            float k = next_f32(-0.6f, 0.6f);
            float v = next_f32(-0.6f, 0.6f);
            if (d == 3u || d == 71u || d == 199u) {
                k *= 10.0f;
                v *= 10.0f;
            }
            g_fa_k_f32[s * FA_D + d] = k;
            g_fa_v_f32[s * FA_D + d] = v;
            g_fa_k_f16[s * FA_D + d] = (__fp16) k;
            g_fa_v_f16[s * FA_D + d] = (__fp16) v;
        }
    }

    memcpy(g_fa_q_rot, g_fa_q_f32, sizeof(g_fa_q_f32));
    memcpy(g_fa_k_rot, g_fa_k_f32, sizeof(g_fa_k_f32));
    memcpy(g_fa_v_rot, g_fa_v_f32, sizeof(g_fa_v_f32));
    for (uint32_t h = 0; h < FA_HQ; ++h) hvx_fwht_blocks_f32_inplace((uint8_t *) (g_fa_q_rot + h * FA_D), FA_D, FA_D);
    for (uint32_t s = 0; s < FA_S; ++s) {
        hvx_fwht_blocks_f32_inplace((uint8_t *) (g_fa_k_rot + s * FA_D), FA_D, FA_D);
        hvx_fwht_blocks_f32_inplace((uint8_t *) (g_fa_v_rot + s * FA_D), FA_D, FA_D);
    }

    for (uint32_t s = 0; s < FA_S; ++s) {
        g_fn_q8_quant (g_fa_k_q8  + s * 272u, g_fa_k_rot + s * FA_D, FA_D);
        g_fn_q8_quant (g_fa_v_q8  + s * 272u, g_fa_v_rot + s * FA_D, FA_D);
        g_fn_q4_quant (g_fa_k_q4  + s * 144u, g_fa_k_rot + s * FA_D, FA_D);
        g_fn_q4_quant (g_fa_v_q4  + s * 144u, g_fa_v_rot + s * FA_D, FA_D);
        g_fn_tq4_quant(g_fa_k_tq4 + s * 132u, g_fa_k_rot + s * FA_D, FA_D);
        g_fn_tq4_quant(g_fa_v_tq4 + s * 132u, g_fa_v_rot + s * FA_D, FA_D);
        g_fn_tq3_quant(g_fa_v_tq3 + s * 100u, g_fa_v_rot + s * FA_D, FA_D);
    }
}

static void unrotate_o(float * o) {
    for (uint32_t h = 0; h < FA_HQ; ++h) hvx_fwht_blocks_f32_inplace((uint8_t *) (o + h * FA_D), FA_D, FA_D);
}

static void compute_accuracy(const float * ref, const float * got, uint32_t n, double * out_cos, double * out_rmse) {
    double dot = 0.0, nr = 0.0, ng = 0.0, se = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        CHECK(!is_nonfinite_f32(got[i]), "non-finite FA output at i=%u", (unsigned) i);
        const double r = (double) ref[i];
        const double g = (double) got[i];
        dot += r * g; nr += r * r; ng += g * g; se += (r - g) * (r - g);
    }
    *out_cos  = dot / (sqrt(nr * ng) + 1e-18);
    *out_rmse = sqrt(se / (double) n);
}

static void test_fa_e2e_accuracy(void) {
    init_fa_inputs();

    run_hvx_fa_case(g_fa_q_f32, g_fa_k_f16, HTP_TYPE_F16,   g_fa_v_f16, HTP_TYPE_F16,   g_fa_o_f16,  FA_D, false, HTP_STATUS_OK);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,  HTP_TYPE_Q8_0,  g_fa_v_q8,  HTP_TYPE_Q8_0,  g_fa_o_q8,   FA_D, false, HTP_STATUS_OK);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,  HTP_TYPE_Q8_0,  g_fa_v_q4,  HTP_TYPE_Q4_0,  g_fa_o_k8v4, FA_D, false, HTP_STATUS_OK);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_q4,  HTP_TYPE_Q4_0,  g_fa_v_q4,  HTP_TYPE_Q4_0,  g_fa_o_k4v4, FA_D, false, HTP_STATUS_OK);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_tq4, HTP_TYPE_TQ4_0, g_fa_v_tq4, HTP_TYPE_TQ4_0, g_fa_o_tq4,  FA_D, false, HTP_STATUS_OK);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_tq4, HTP_TYPE_TQ4_0, g_fa_v_tq3, HTP_TYPE_TQ3_0, g_fa_o_tq43, FA_D, false, HTP_STATUS_OK);

    // Negative check: head_dim=64 < 128 must cleanly return HTP_STATUS_NO_SUPPORT
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_tq4, HTP_TYPE_TQ4_0, g_fa_v_tq4, HTP_TYPE_TQ4_0, g_fa_o_tq4, 64u, false, HTP_STATUS_NO_SUPPORT);
    run_hvx_fa_case(g_fa_q_rot, g_fa_k_tq4, HTP_TYPE_TQ4_0, g_fa_v_tq3, HTP_TYPE_TQ3_0, g_fa_o_tq43, 64u, false, HTP_STATUS_NO_SUPPORT);

    unrotate_o(g_fa_o_q8);
    unrotate_o(g_fa_o_k8v4);
    unrotate_o(g_fa_o_k4v4);
    unrotate_o(g_fa_o_tq4);
    unrotate_o(g_fa_o_tq43);

    double c_q8, r_q8, c_k8v4, r_k8v4, c_k4v4, r_k4v4, c_tq4, r_tq4, c_tq43, r_tq43;
    compute_accuracy(g_fa_o_f16, g_fa_o_q8,   FA_HQ * FA_D, &c_q8,   &r_q8);
    compute_accuracy(g_fa_o_f16, g_fa_o_k8v4, FA_HQ * FA_D, &c_k8v4, &r_k8v4);
    compute_accuracy(g_fa_o_f16, g_fa_o_k4v4, FA_HQ * FA_D, &c_k4v4, &r_k4v4);
    compute_accuracy(g_fa_o_f16, g_fa_o_tq4,  FA_HQ * FA_D, &c_tq4,  &r_tq4);
    compute_accuracy(g_fa_o_f16, g_fa_o_tq43, FA_HQ * FA_D, &c_tq43, &r_tq43);

    printf("[Test 4] FA E2E vs F16 (S=%u D=%u H=%u, 10x channel outliers + FWHT):\n",
           (unsigned) FA_S, (unsigned) FA_D, (unsigned) FA_HQ);
    printf("  Q8_0    : cos=%.6f  rmse=%.6f\n", c_q8,   r_q8);
    printf("  K8V4    : cos=%.6f  rmse=%.6f\n", c_k8v4, r_k8v4);
    printf("  K4V4    : cos=%.6f  rmse=%.6f\n", c_k4v4, r_k4v4);
    printf("  TQ4+TQ4 : cos=%.6f  rmse=%.6f\n", c_tq4,  r_tq4);
    printf("  TQ4+TQ3 : cos=%.6f  rmse=%.6f\n", c_tq43, r_tq43);

    CHECK(c_q8   > 0.9998, "Q8_0 cos=%.6f too low",    c_q8);
    CHECK(c_tq4  > 0.9970, "TQ4+TQ4 cos=%.6f too low", c_tq4);
    CHECK(c_tq43 > 0.9900, "TQ4+TQ3 cos=%.6f too low", c_tq43);
    CHECK(r_tq4  < 0.0050, "TQ4+TQ4 RMSE=%.6f too high", r_tq4);
    CHECK(r_tq43 < 0.0100, "TQ4+TQ3 RMSE=%.6f too high", r_tq43);
}

// ============================================================================
// Test 5: HW-VTCM Pcycles Benchmark (Q8_0 vs Q4_0 vs TQ4_0 vs TQ3_0 + E2E FA)
// ============================================================================
static void run_benchmarks(void) {
    init_fa_inputs();
    const uint32_t bench_dims[] = { 128u, 256u };
    const uint32_t nrows        = 64u;
    const int      iters        = 8;

    printf("[Test 5] HW-VTCM Pcycles Benchmark (use_hw_vtcm=true, nrows=%u, iters=%d):\n",
           (unsigned) nrows, iters);

    for (size_t di = 0; di < sizeof(bench_dims) / sizeof(bench_dims[0]); ++di) {
        const uint32_t D      = bench_dims[di];
        const size_t   stride = hex_round_up((size_t) D * sizeof(__fp16), 128u);
        const uint32_t n_rt   = (nrows + 31u) / 32u;
        const size_t   tbytes = (size_t) n_rt * (D / 32u) * HMX_FP16_TILE_SIZE;

        uint8_t * vtcm_q8  = g_vtcm;
        uint8_t * vtcm_q4  = vtcm_q8  + hex_round_up(nrows * stride, 256u);
        uint8_t * vtcm_tq4 = vtcm_q4  + hex_round_up(nrows * stride, 256u);
        uint8_t * vtcm_tq3 = vtcm_tq4 + hex_round_up(nrows * stride, 256u);
        __fp16  * tiles    = (__fp16 *) (vtcm_tq3 + hex_round_up(nrows * stride, 256u));
        float   * src_f32  = (float *) ((uint8_t *) tiles + hex_round_up(tbytes, 256u));

        for (uint32_t i = 0; i < D; ++i) src_f32[i] = next_f32(-3.0f, 3.0f);
        for (uint32_t r = 0; r < nrows; ++r) {
            g_fn_q8_quant (vtcm_q8  + r * stride, src_f32, D);
            g_fn_q4_quant (vtcm_q4  + r * stride, src_f32, D);
            g_fn_tq4_quant(vtcm_tq4 + r * stride, src_f32, D);
            g_fn_tq3_quant(vtcm_tq3 + r * stride, src_f32, D);
        }

        uint64_t t0;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q8_quant (vtcm_q8,  src_f32, D); uint64_t cq_q8  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q4_quant (vtcm_q4,  src_f32, D); uint64_t cq_q4  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq4_quant(vtcm_tq4, src_f32, D); uint64_t cq_tq4 = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq3_quant(vtcm_tq3, src_f32, D); uint64_t cq_tq3 = (hexagon_sim_read_pcycles() - t0) / iters;

        // Re-populate quantized buffers before in-place dequant benchmark
        for (uint32_t r = 0; r < nrows; ++r) {
            g_fn_q8_quant (vtcm_q8  + r * stride, src_f32, D);
            g_fn_q4_quant (vtcm_q4  + r * stride, src_f32, D);
            g_fn_tq4_quant(vtcm_tq4 + r * stride, src_f32, D);
            g_fn_tq3_quant(vtcm_tq3 + r * stride, src_f32, D);
        }
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q8_ik (tiles, vtcm_q8,  nrows, D, stride, 0u, nrows); uint64_t ik_q8  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q4_ik (tiles, vtcm_q4,  nrows, D, stride, 0u, nrows); uint64_t ik_q4  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq4_ik(tiles, vtcm_tq4, nrows, D, stride, 0u, nrows); uint64_t ik_tq4 = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq3_ik(tiles, vtcm_tq3, nrows, D, stride, 0u, nrows); uint64_t ik_tq3 = (hexagon_sim_read_pcycles() - t0) / iters;

        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q8_iv (tiles, vtcm_q8,  nrows, D, stride, n_rt, 0u, nrows); uint64_t iv_q8  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q4_iv (tiles, vtcm_q4,  nrows, D, stride, n_rt, 0u, nrows); uint64_t iv_q4  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq4_iv(tiles, vtcm_tq4, nrows, D, stride, n_rt, 0u, nrows); uint64_t iv_tq4 = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq3_iv(tiles, vtcm_tq3, nrows, D, stride, n_rt, 0u, nrows); uint64_t iv_tq3 = (hexagon_sim_read_pcycles() - t0) / iters;

        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q8_dq (vtcm_q8,  stride, nrows, D); uint64_t dq_q8  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_q4_dq (vtcm_q4,  stride, nrows, D); uint64_t dq_q4  = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq4_dq(vtcm_tq4, stride, nrows, D); uint64_t dq_tq4 = (hexagon_sim_read_pcycles() - t0) / iters;
        t0 = hexagon_sim_read_pcycles(); for (int it = 0; it < iters; ++it) g_fn_tq3_dq(vtcm_tq3, stride, nrows, D); uint64_t dq_tq3 = (hexagon_sim_read_pcycles() - t0) / iters;

        printf("  D=%3u | quant(1r): Q8=%llu Q4=%llu TQ4=%llu TQ3=%llu | dq(64r): Q8=%llu Q4=%llu TQ4=%llu TQ3=%llu | hmx_K(64r): Q8=%llu Q4=%llu TQ4=%llu TQ3=%llu | hmx_V(64r): Q8=%llu Q4=%llu TQ4=%llu TQ3=%llu\n",
               (unsigned) D,
               (unsigned long long) cq_q8, (unsigned long long) cq_q4, (unsigned long long) cq_tq4, (unsigned long long) cq_tq3,
               (unsigned long long) dq_q8, (unsigned long long) dq_q4, (unsigned long long) dq_tq4, (unsigned long long) dq_tq3,
               (unsigned long long) ik_q8, (unsigned long long) ik_q4, (unsigned long long) ik_tq4, (unsigned long long) ik_tq3,
               (unsigned long long) iv_q8, (unsigned long long) iv_q4, (unsigned long long) iv_tq4, (unsigned long long) iv_tq3);
    }

    uint64_t c_f16  = run_hvx_fa_case(g_fa_q_f32, g_fa_k_f16, HTP_TYPE_F16,   g_fa_v_f16, HTP_TYPE_F16,   g_fa_o_f16,  FA_D, true, HTP_STATUS_OK);
    uint64_t c_q8   = run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,  HTP_TYPE_Q8_0,  g_fa_v_q8,  HTP_TYPE_Q8_0,  g_fa_o_q8,   FA_D, true, HTP_STATUS_OK);
    uint64_t c_k8v4 = run_hvx_fa_case(g_fa_q_rot, g_fa_k_q8,  HTP_TYPE_Q8_0,  g_fa_v_q4,  HTP_TYPE_Q4_0,  g_fa_o_k8v4, FA_D, true, HTP_STATUS_OK);
    uint64_t c_k4v4 = run_hvx_fa_case(g_fa_q_rot, g_fa_k_q4,  HTP_TYPE_Q4_0,  g_fa_v_q4,  HTP_TYPE_Q4_0,  g_fa_o_k4v4, FA_D, true, HTP_STATUS_OK);
    uint64_t c_tq4  = run_hvx_fa_case(g_fa_q_rot, g_fa_k_tq4, HTP_TYPE_TQ4_0, g_fa_v_tq4, HTP_TYPE_TQ4_0, g_fa_o_tq4,  FA_D, true, HTP_STATUS_OK);
    uint64_t c_tq43 = run_hvx_fa_case(g_fa_q_rot, g_fa_k_tq4, HTP_TYPE_TQ4_0, g_fa_v_tq3, HTP_TYPE_TQ3_0, g_fa_o_tq43, FA_D, true, HTP_STATUS_OK);

    printf("  FA_HVX (S=%u D=%u H=%u): F16=%llu  Q8_0=%llu  K8V4=%llu  K4V4=%llu  TQ4+TQ4=%llu  TQ4+TQ3=%llu pcycles\n",
           (unsigned) FA_S, (unsigned) FA_D, (unsigned) FA_HQ,
           (unsigned long long) c_f16, (unsigned long long) c_q8,
           (unsigned long long) c_k8v4, (unsigned long long) c_k4v4,
           (unsigned long long) c_tq4, (unsigned long long) c_tq43);
}

static void test_tq_phase_interleave_workers(void) {
    printf("[test] fa_phase_{k,v}_interleave TQ4_0/TQ3_0 DK/DV=256 multi-HVX worker dispatch & bit-exact parity\n");

    uint8_t * src_k       = g_vtcm + 0x000000;
    uint8_t * src_v       = g_vtcm + 0x020000;
    __fp16  * k_tiles_ref = (__fp16 *) (g_vtcm + 0x040000);
    __fp16  * k_tiles_out = (__fp16 *) (g_vtcm + 0x060000);
    __fp16  * v_tiles_ref = (__fp16 *) (g_vtcm + 0x080000);
    __fp16  * v_tiles_out = (__fp16 *) (g_vtcm + 0x0A0000);

    for (size_t i = 0; i < 64u * 512u; ++i) {
        src_k[i] = (uint8_t) ((i * 37u + 13u) & 0x7Fu);
        src_v[i] = (uint8_t) ((i * 53u + 7u) & 0x7Fu);
    }

    struct htp_context     ctx   = { 0 };
    struct htp_ops_context octx  = { 0 };
    struct htp_tensor      kt    = { 0 };
    struct htp_tensor      vt    = { 0 };
    struct hmx_fa_context  factx = { 0 };
    octx.ctx       = &ctx;
    factx.octx     = &octx;
    factx.k        = &kt;
    factx.v        = &vt;
    factx.DK       = 256u;
    factx.DK_pad   = 256u;
    factx.DV       = 256u;
    factx.DV_pad   = 256u;

    const uint32_t types[] = { HTP_TYPE_TQ4_0, HTP_TYPE_TQ3_0 };
    const size_t src_stride_fp16 = 256u;
    const struct {
        uint32_t n_hvx;
        uint32_t kv_rows;
        uint32_t exp_workers;
    } cases[] = {
        { 4u,  1u, 1u }, { 4u,  2u, 1u }, { 4u,  4u, 2u }, { 4u,  5u, 3u },
        { 4u,  6u, 3u }, { 4u,  7u, 4u }, { 4u, 10u, 3u }, { 4u, 31u, 4u },
        { 4u, 64u, 4u },
        { 6u,  4u, 2u }, { 6u,  7u, 4u }, { 6u,  8u, 4u }, { 6u, 10u, 5u },
        { 6u, 11u, 6u }, { 6u, 14u, 4u }, { 6u, 16u, 4u }, { 6u, 20u, 5u },
        { 6u, 64u, 6u },
    };

    for (size_t ti = 0; ti < 2u; ++ti) {
        kt.type = types[ti];
        vt.type = types[ti];
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const uint32_t n_hvx       = cases[ci].n_hvx;
            const uint32_t kv_rows     = cases[ci].kv_rows;
            const uint32_t exp_workers = cases[ci].exp_workers;
            const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
            const size_t   tile_bytes  = n_col_tiles * (256u / 32u) * HMX_FP16_TILE_SIZE;

            memset(k_tiles_ref, 0xA5, tile_bytes);
            memset(v_tiles_ref, 0xA5, tile_bytes);
            factx.n_hvx           = 1u;
            factx.vtcm_k_tiles[0] = k_tiles_ref;
            fa_phase_k_interleave(&factx, kv_rows, src_stride_fp16, src_k, 0u, 0u);
            fa_phase_v_interleave(&factx, kv_rows, src_stride_fp16, src_v, v_tiles_ref, n_col_tiles, 0u);

            memset(k_tiles_out, 0xA5, tile_bytes);
            memset(v_tiles_out, 0xA5, tile_bytes);
            factx.n_hvx           = n_hvx;
            factx.vtcm_k_tiles[0] = k_tiles_out;
            fa_phase_k_interleave(&factx, kv_rows, src_stride_fp16, src_k, 0u, 0u);
            CHECK(g_last_wq_workers == exp_workers,
                  "TQ%u K n_hvx=%u kv_rows=%u: got %u workers, want %u",
                  ti == 0u ? 4u : 3u, (unsigned) n_hvx, (unsigned) kv_rows, g_last_wq_workers, (unsigned) exp_workers);

            fa_phase_v_interleave(&factx, kv_rows, src_stride_fp16, src_v, v_tiles_out, n_col_tiles, 0u);
            CHECK(g_last_wq_workers == exp_workers,
                  "TQ%u V n_hvx=%u kv_rows=%u: got %u workers, want %u",
                  ti == 0u ? 4u : 3u, (unsigned) n_hvx, (unsigned) kv_rows, g_last_wq_workers, (unsigned) exp_workers);

            CHECK(memcmp(k_tiles_ref, k_tiles_out, tile_bytes) == 0,
                  "TQ%u K tile parity mismatch (n_hvx=%u kv_rows=%u)", ti == 0u ? 4u : 3u, (unsigned) n_hvx, (unsigned) kv_rows);
            CHECK(memcmp(v_tiles_ref, v_tiles_out, tile_bytes) == 0,
                  "TQ%u V tile parity mismatch (n_hvx=%u kv_rows=%u)", ti == 0u ? 4u : 3u, (unsigned) n_hvx, (unsigned) kv_rows);
        }
    }
}

int main(int argc, char ** argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-only") == 0) bench_only = true;
    }

    init_hw_vtcm(true);

    if (bench_only) {
        run_benchmarks();
        if (g_failures == 0) {
            printf("test-fa-tq-kv-sim: BENCH_PASS\n");
            return 0;
        }
        printf("test-fa-tq-kv-sim: BENCH_FAIL (%d)\n", g_failures);
        return 1;
    }

    test_tq_quantize_parity();
    test_tq_dequant_parity();
    test_tq_hmx_interleave_parity();
    test_tq_phase_interleave_workers();
    test_fa_e2e_accuracy();

    if (g_failures == 0) {
        printf("test-fa-tq-kv-sim: PASS\n");
        return 0;
    }
    printf("test-fa-tq-kv-sim: FAIL (%d failures)\n", g_failures);
    return 1;
}
