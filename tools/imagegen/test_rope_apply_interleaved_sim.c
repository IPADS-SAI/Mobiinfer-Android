// Offline Hexagon simulator parity, full-operation DMA/stride/tiling, sentinel,
// and cycle-timing test for the HVX-vectorised interleaved ROPE_APPLY kernel
// in sdcpp's rope-apply-ops.c.
//
// Directly includes the production rope-apply-ops.c so both the row helpers and
// the full op_rope_apply() / rope_apply_thread() pipeline execute identical
// HVX machine code to what ships in libggml-htp-img-v*.so.

#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_types.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Preempt htp/dma-queue.h and htp/work-queue.h with the simulator stubs before
// including rope-apply-ops.c so op_rope_apply() executes full 2D strided DMA
// transfers and multi-thread partitions directly on hexagon-sim.
#include "dma-queue.h"
#include "work-queue.h"

// Include the production implementation directly.
#include "rope-apply-ops.c"

// Provide noinline wrappers so objdump can audit the exact compiled codegen
// without LTO/inlining hiding HVX spills or packet counts.
__attribute__((noinline))
void audit_rope_pack_mat2x2(const uint8_t * restrict pe_row,
                            uint32_t half_dim,
                            uint32_t pe_mat_stride,
                            uint32_t pe_nb0,
                            uint32_t pe_nb1,
                            float * restrict c0v,
                            float * restrict nsv,
                            float * restrict sv,
                            float * restrict c1v) {
    rope_pack_mat2x2(pe_row, half_dim, pe_mat_stride, pe_nb0, pe_nb1, c0v, nsv, sv, c1v);
}

__attribute__((noinline))
bool audit_rope_interleaved_f32_a(const float * restrict src,
                                  float * restrict dst,
                                  uint32_t half_dim,
                                  const float * restrict c0v,
                                  const float * restrict nsv,
                                  const float * restrict sv,
                                  const float * restrict c1v) {
    return rope_apply_row_interleaved_f32_hvx_a(src, dst, half_dim, c0v, nsv, sv, c1v);
}

__attribute__((noinline))
void audit_rope_interleaved_f32_u(const float * restrict src,
                                  float * restrict dst,
                                  uint32_t half_dim,
                                  const float * restrict c0v,
                                  const float * restrict nsv,
                                  const float * restrict sv,
                                  const float * restrict c1v) {
    rope_apply_row_interleaved_f32_hvx(src, dst, half_dim, c0v, nsv, sv, c1v);
}

__attribute__((noinline))
bool audit_rope_interleaved_f16_a(const float * restrict src,
                                  uint8_t * restrict dst,
                                  uint32_t half_dim,
                                  const float * restrict c0v,
                                  const float * restrict nsv,
                                  const float * restrict sv,
                                  const float * restrict c1v) {
    return rope_apply_row_interleaved_f16_hvx(src, dst, half_dim, c0v, nsv, sv, c1v);
}

// Strict IEEE-754 non-FMA reference matching separate multiply + add rounding
// (same arithmetic as HVX Q6_Vsf_vmpy_VsfVsf + Q6_Vsf_vadd_VsfVsf on v79+).
static void ref_rope_interleaved_ieee(const float * restrict src,
                                      const uint8_t * restrict pe_row,
                                      float * restrict dst,
                                      uint32_t half_dim,
                                      uint32_t pe_mat_stride,
                                      uint32_t pe_nb0,
                                      uint32_t pe_nb1) {
#pragma clang fp contract(off)
    for (uint32_t j = 0; j < half_dim; j++) {
        const uint8_t * m = pe_row + (size_t) j * pe_mat_stride;
        const float c     = *(const float *) (m);
        const float neg_s = *(const float *) (m + pe_nb0);
        const float s     = *(const float *) (m + pe_nb1);
        const float c1    = *(const float *) (m + pe_nb1 + pe_nb0);
        const float a     = src[2u * j + 0u];
        const float b     = src[2u * j + 1u];
        const float ac    = a * c;
        const float bns   = b * neg_s;
        const float as    = a * s;
        const float bc1   = b * c1;
        dst[2u * j + 0u]  = ac + bns;
        dst[2u * j + 1u]  = as + bc1;
    }
}

static void ref_rope_split_ieee(const float * restrict src,
                                const uint8_t * restrict pe_row,
                                float * restrict dst,
                                uint32_t half_dim,
                                uint32_t pe_mat_stride,
                                uint32_t pe_nb1) {
#pragma clang fp contract(off)
    for (uint32_t j = 0; j < half_dim; j++) {
        const uint8_t * m = pe_row + (size_t) j * pe_mat_stride;
        const float c     = *(const float *) (m);
        const float s     = *(const float *) (m + pe_nb1);
        const float a     = src[j];
        const float b     = src[j + half_dim];
        const float ac    = a * c;
        const float bs    = b * s;
        const float as    = a * s;
        const float bc    = b * c;
        dst[j]            = ac - bs;
        dst[j + half_dim] = as + bc;
    }
}

__attribute__((noinline))
void audit_rope_scalar_ref(const float * restrict src,
                           const uint8_t * restrict pe_row,
                           float * restrict dst,
                           uint32_t half_dim,
                           uint32_t pe_mat_stride,
                           uint32_t pe_nb0,
                           uint32_t pe_nb1) {
    rope_apply_row_f32(src, pe_row, dst, half_dim, pe_mat_stride, pe_nb0, pe_nb1, 1u);
}

static uint32_t xorshift32(uint32_t * state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_f32(uint32_t * state, float lo, float hi) {
    const float u = (float) (xorshift32(state) & 0x00ffffffu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static uint32_t f32_ulp_diff(float a, float b) {
    uint32_t ia = 0, ib = 0;
    memcpy(&ia, &a, sizeof(ia));
    memcpy(&ib, &b, sizeof(ib));
    if ((ia & 0x7fffffffu) == 0u && (ib & 0x7fffffffu) == 0u) {
        return 0u;
    }
    if ((ia & 0x7f800000u) == 0x7f800000u || (ib & 0x7f800000u) == 0x7f800000u) {
        return UINT32_MAX;
    }
    int32_t sa = (ia & 0x80000000u) ? -(int32_t) (ia & 0x7fffffffu) : (int32_t) ia;
    int32_t sb = (ib & 0x80000000u) ? -(int32_t) (ib & 0x7fffffffu) : (int32_t) ib;
    int64_t diff = (int64_t) sa - (int64_t) sb;
    return (uint32_t) (diff < 0 ? -diff : diff);
}

static int g_failures = 0;

// -------------------- Part 1: Row-helper parity & sentinel checks --------------------

static void check_case(const char * label,
                       uint32_t half_dim,
                       uint32_t n_heads,
                       uint32_t pe_mat_stride_floats,
                       uint32_t src_unalign_floats,
                       uint32_t dst_unalign_floats,
                       bool arbitrary_2x2,
                       bool test_f16) {
    const uint32_t ne0 = half_dim * 2u;
    const uint32_t pe_nb0 = sizeof(float);
    const uint32_t pe_nb1 = 2u * sizeof(float);
    const uint32_t pe_mat_stride = pe_mat_stride_floats * sizeof(float);
    const uint32_t cs_stride = htp_rope_apply_cos_sin_stride(half_dim);

    static float __attribute__((aligned(128))) src_buf[48 * 256 + 64];
    static float __attribute__((aligned(128))) dst_hvx_buf[48 * 256 + 64];
    static float __attribute__((aligned(128))) dst_ref_buf[48 * 256 + 64];
    static uint16_t __attribute__((aligned(128))) dst_f16_hvx[48 * 256 + 64];
    static uint16_t __attribute__((aligned(128))) dst_f16_ref[48 * 256 + 64];
    static uint8_t __attribute__((aligned(128))) pe_buf[256 * 32];
    static uint8_t __attribute__((aligned(128))) cs_buf[4 * 1024];

    const uint32_t sentinel_f32 = 0xdeadbeefu;
    const uint16_t sentinel_f16 = 0xbeefu;
    for (size_t i = 0; i < sizeof(dst_hvx_buf) / sizeof(float); ++i) {
        memcpy(&dst_hvx_buf[i], &sentinel_f32, sizeof(float));
        memcpy(&dst_ref_buf[i], &sentinel_f32, sizeof(float));
    }
    for (size_t i = 0; i < sizeof(dst_f16_hvx) / sizeof(uint16_t); ++i) {
        dst_f16_hvx[i] = sentinel_f16;
        dst_f16_ref[i] = sentinel_f16;
    }

    uint32_t rng = 0x13579bdfu ^ (half_dim * 17u) ^ (n_heads * 31u) ^ (arbitrary_2x2 ? 7u : 0u);
    memset(pe_buf, 0x5a, sizeof(pe_buf));
    for (uint32_t j = 0; j < half_dim; ++j) {
        uint8_t * m = pe_buf + (size_t) j * pe_mat_stride;
        if (arbitrary_2x2) {
            *(float *) (m + 0)               = rand_f32(&rng, -2.0f, 2.0f);
            *(float *) (m + pe_nb0)          = rand_f32(&rng, -2.0f, 2.0f);
            *(float *) (m + pe_nb1)          = rand_f32(&rng, -2.0f, 2.0f);
            *(float *) (m + pe_nb1 + pe_nb0) = rand_f32(&rng, -2.0f, 2.0f);
        } else {
            const float angle = rand_f32(&rng, -10.0f, 10.0f);
            const float c = cosf(angle);
            const float s = sinf(angle);
            *(float *) (m + 0)               = c;
            *(float *) (m + pe_nb0)          = -s;
            *(float *) (m + pe_nb1)          = s;
            *(float *) (m + pe_nb1 + pe_nb0) = c;
        }
    }

    const uint32_t row_stride_f32 = ((ne0 + 31u) & ~31u) + src_unalign_floats;
    const uint32_t dst_stride_f32 = ((ne0 + 31u) & ~31u) + dst_unalign_floats;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float * s = src_buf + h * row_stride_f32 + src_unalign_floats;
        for (uint32_t i = 0; i < ne0; ++i) {
            s[i] = rand_f32(&rng, -5.0f, 5.0f);
        }
    }

    float * c0v = (float *) (cs_buf + 0u * cs_stride);
    float * nsv = (float *) (cs_buf + 1u * cs_stride);
    float * sv  = (float *) (cs_buf + 2u * cs_stride);
    float * c1v = (float *) (cs_buf + 3u * cs_stride);
    audit_rope_pack_mat2x2(pe_buf, half_dim, pe_mat_stride, pe_nb0, pe_nb1, c0v, nsv, sv, c1v);

    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    uint32_t f16_mismatches = 0;
    bool aligned_hit = false;

    for (uint32_t h = 0; h < n_heads; ++h) {
        const float * s = src_buf + h * row_stride_f32 + src_unalign_floats;
        float * d_ref = dst_ref_buf + h * dst_stride_f32 + dst_unalign_floats;
        float * d_hvx = dst_hvx_buf + h * dst_stride_f32 + dst_unalign_floats;

        ref_rope_interleaved_ieee(s, pe_buf, d_ref, half_dim, pe_mat_stride, pe_nb0, pe_nb1);
        if (audit_rope_interleaved_f32_a(s, d_hvx, half_dim, c0v, nsv, sv, c1v)) {
            aligned_hit = true;
        } else {
            audit_rope_interleaved_f32_u(s, d_hvx, half_dim, c0v, nsv, sv, c1v);
        }

        for (uint32_t i = 0; i < ne0; ++i) {
            const uint32_t ulp = f32_ulp_diff(d_ref[i], d_hvx[i]);
            const float ad = fabsf(d_ref[i] - d_hvx[i]);
            if (ulp > max_ulp) max_ulp = ulp;
            if (ad > max_abs) max_abs = ad;
        }
        uint32_t after = 0;
        memcpy(&after, &d_hvx[ne0], sizeof(after));
        if (after != sentinel_f32) {
            printf("FAIL %-34s: F32 sentinel clobbered at head=%" PRIu32 " got=0x%08" PRIx32 "\n", label, h, after);
            g_failures++;
            return;
        }

        if (test_f16) {
            const uint32_t f16_stride = (ne0 + 63u) & ~63u;
            uint16_t * h16_ref = dst_f16_ref + h * f16_stride;
            uint16_t * h16_hvx = dst_f16_hvx + h * f16_stride;
            hvx_copy_f16_f32_uu((uint8_t *) h16_ref, (const uint8_t *) d_ref, ne0);
            if (!audit_rope_interleaved_f16_a(s, (uint8_t *) h16_hvx, half_dim, c0v, nsv, sv, c1v)) {
                static float __attribute__((aligned(128))) scratch[256];
                audit_rope_interleaved_f32_u(s, scratch, half_dim, c0v, nsv, sv, c1v);
                hvx_copy_f16_f32_uu((uint8_t *) h16_hvx, (const uint8_t *) scratch, ne0);
            }
            for (uint32_t i = 0; i < ne0; ++i) {
                int diff = abs((int) h16_ref[i] - (int) h16_hvx[i]);
#if __HVX_ARCH__ >= 79
                if (diff != 0) f16_mismatches++;
#else
                if (diff > 1) f16_mismatches++;
#endif
            }
            if (h16_hvx[ne0] != sentinel_f16) {
                printf("FAIL %-34s: F16 sentinel clobbered at head=%" PRIu32 " got=0x%04x\n", label, h, (unsigned) h16_hvx[ne0]);
                g_failures++;
                return;
            }
        }
    }

#if __HVX_ARCH__ >= 79
    const bool ok = aligned_hit
        ? (max_ulp == 0u && f16_mismatches == 0u)
        : (max_abs <= 2.0e-6f && f16_mismatches == 0u);
#else
    const bool ok = (max_abs <= 3.0e-6f) && (f16_mismatches == 0u);
#endif
    printf("%s %-34s: half_dim=%2" PRIu32 " heads=%2" PRIu32 " aligned=%d max_ulp=%" PRIu32 " max_abs=%.3e f16_bad=%" PRIu32 "\n",
           ok ? "PASS" : "FAIL", label, half_dim, n_heads, aligned_hit ? 1 : 0,
           max_ulp, (double) max_abs, f16_mismatches);
    if (!ok) {
        g_failures++;
    }
}

// -------------------- Part 2: Full op_rope_apply() end-to-end tests --------------------

static void build_host_kparams(struct htp_rope_apply_kernel_params * kp,
                               uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                               size_t src0_nb1, size_t src0_nb2, size_t src0_nb3,
                               size_t pe_nb0, size_t pe_nb1, size_t pe_nb2, size_t pe_nb3,
                               bool interleaved, bool dst_f16,
                               uint32_t n_threads, size_t vtcm_size) {
    const uint32_t n_rows = ne1 * ne2 * ne3;
    const size_t row_bytes = (size_t) ne0 * sizeof(float);
    const size_t spad_bytes = (row_bytes + 127u) & ~(size_t) 127u;
    const size_t dst_row_bytes = dst_f16 ? (size_t) ne0 * sizeof(uint16_t) : row_bytes;
    const size_t spad_dst_bytes = (dst_row_bytes + 127u) & ~(size_t) 127u;

    memset(kp, 0, sizeof(*kp));
    kp->n_threads          = n_threads;
    kp->n_rows             = n_rows;
    const uint32_t n_tok   = ne2 * ne3;
    const uint32_t tok_per = (n_tok + n_threads - 1u) / n_threads;
    kp->n_rows_per_thread  = tok_per * ne1;
    kp->ne0                = ne0;
    kp->half_dim           = ne0 / 2u;
    kp->ne2                = ne2;
    kp->ne1                = ne1;
    kp->interleaved        = interleaved ? 1u : 0u;
    kp->src0_row_stride    = (uint32_t) src0_nb1;
    kp->src0_tok_stride    = (uint32_t) src0_nb2;
    kp->src0_bat_stride    = (uint32_t) src0_nb3;
    kp->pe_row_stride      = (uint32_t) pe_nb3;
    kp->pe_mat_stride      = (uint32_t) pe_nb2;
    kp->pe_nb0             = (uint32_t) pe_nb0;
    kp->pe_nb1             = (uint32_t) pe_nb1;
    kp->spad_row_bytes     = (uint32_t) spad_bytes;
    kp->spad_dst_row_bytes = (uint32_t) spad_dst_bytes;
    kp->dst_row_bytes      = (uint32_t) dst_row_bytes;
    kp->dst_is_f16         = dst_f16 ? 1u : 0u;
    kp->tok_tile           = 1u;
    kp->vtcm_bytes         = (uint32_t) htp_rope_apply_vtcm_half_bytes(kp) * n_threads * 2u;

    const bool can_tile = n_threads > 0u && ne2 >= 2u &&
                          src0_nb1 == row_bytes && spad_bytes == row_bytes &&
                          spad_dst_bytes == dst_row_bytes &&
                          src0_nb2 >= (size_t) ne1 * row_bytes;
    if (can_tile) {
        for (uint32_t t = HTP_ROPE_APPLY_MAX_TOK_TILE; t > 1u; t--) {
            kp->tok_tile = t;
            const size_t bytes = (size_t) htp_rope_apply_vtcm_half_bytes(kp) * n_threads * 2u;
            if (bytes <= vtcm_size) {
                kp->vtcm_bytes = (uint32_t) bytes;
                return;
            }
        }
        kp->tok_tile   = 1u;
        kp->vtcm_bytes = (uint32_t) htp_rope_apply_vtcm_half_bytes(kp) * n_threads * 2u;
    }
}

struct full_op_case {
    const char * name;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    size_t   src0_nb1;
    size_t   src0_nb2;
    size_t   src0_nb3;
    uint32_t pe_mat_floats;
    uint32_t src_off_bytes;
    uint32_t pe_off_bytes;
    uint32_t dst_off_bytes;
    uint32_t n_threads;
    size_t   vtcm_cap;
    uint32_t expect_tile;
    bool     interleaved;
    bool     dst_f16;
    bool     identity_pe;
};

static uint8_t g_sim_vtcm_pool[512u * 1024u + 512u] __attribute__((aligned(128)));

static void run_full_op_sim_case(const struct full_op_case * tc) {
    const uint32_t ne0 = tc->ne0;
    const uint32_t ne1 = tc->ne1;
    const uint32_t ne2 = tc->ne2;
    const uint32_t ne3 = tc->ne3;
    const uint32_t half_dim = ne0 / 2u;
    const size_t row_bytes = (size_t) ne0 * sizeof(float);
    const size_t src0_nb1 = tc->src0_nb1 ? tc->src0_nb1 : row_bytes;
    const size_t src0_nb2 = tc->src0_nb2 ? tc->src0_nb2 : (size_t) ne1 * src0_nb1;
    const size_t src0_nb3 = tc->src0_nb3 ? tc->src0_nb3 : (size_t) ne2 * src0_nb2;

    const size_t pe_nb0 = sizeof(float);
    const size_t pe_nb1 = 2u * sizeof(float);
    const size_t pe_nb2 = (size_t) (tc->pe_mat_floats ? tc->pe_mat_floats : 4u) * sizeof(float);
    const size_t pe_nb3 = (size_t) half_dim * pe_nb2;

    const size_t dst_row_bytes = tc->dst_f16 ? (size_t) ne0 * sizeof(uint16_t) : row_bytes;
    const size_t total_rows = (size_t) ne1 * ne2 * ne3;
    const size_t dst_bytes = total_rows * dst_row_bytes;

    size_t src0_max_end = row_bytes;
    if (ne1 > 1u) src0_max_end += (size_t) (ne1 - 1u) * src0_nb1;
    if (ne2 > 1u) src0_max_end += (size_t) (ne2 - 1u) * src0_nb2;
    if (ne3 > 1u) src0_max_end += (size_t) (ne3 - 1u) * src0_nb3;
    const size_t pe_bytes = (size_t) ne2 * pe_nb3;
    const size_t guard = 256u;

    const size_t src_sz = src0_max_end + tc->src_off_bytes + 2u * guard + 128u;
    const size_t pe_sz  = pe_bytes + tc->pe_off_bytes + 2u * guard + 128u;
    const size_t dst_sz = dst_bytes + tc->dst_off_bytes + 2u * guard + 128u;

    uint8_t * src_raw = (uint8_t *) malloc(src_sz);
    uint8_t * pe_raw  = (uint8_t *) malloc(pe_sz);
    uint8_t * dst_raw = (uint8_t *) malloc(dst_sz);
    uint8_t * ref_buf = (uint8_t *) malloc(dst_bytes ? dst_bytes : 1u);
    if (!src_raw || !pe_raw || !dst_raw || !ref_buf) {
        printf("FAIL %-38s: OOM\n", tc->name);
        g_failures++;
        free(src_raw); free(pe_raw); free(dst_raw); free(ref_buf);
        return;
    }

    uint8_t * src_alloc = (uint8_t *) (((uintptr_t) src_raw + 127u) & ~(uintptr_t) 127u);
    uint8_t * pe_alloc  = (uint8_t *) (((uintptr_t) pe_raw  + 127u) & ~(uintptr_t) 127u);
    uint8_t * dst_alloc = (uint8_t *) (((uintptr_t) dst_raw + 127u) & ~(uintptr_t) 127u);

    const uint32_t src_poison = 0x7fc0deadu;
    for (size_t i = 0; i < (src0_max_end + tc->src_off_bytes + 2u * guard) / 4u; ++i) {
        memcpy(src_alloc + i * 4u, &src_poison, 4u);
    }
    memset(pe_alloc, 0x5a, pe_bytes + tc->pe_off_bytes + 2u * guard);
    memset(dst_alloc, 0xa5, dst_bytes + tc->dst_off_bytes + 2u * guard);

    const size_t vtcm_cap = tc->vtcm_cap ? tc->vtcm_cap : (512u * 1024u);
    memset(g_sim_vtcm_pool, 0x7f, sizeof(g_sim_vtcm_pool));
    uint8_t * vtcm_base = g_sim_vtcm_pool + guard;

    uint8_t * src_base = src_alloc + guard + tc->src_off_bytes;
    uint8_t * pe_base  = pe_alloc + guard + tc->pe_off_bytes;
    uint8_t * dst_base = dst_alloc + guard + tc->dst_off_bytes;

    uint32_t rng = 0x517cc1b7u ^ (ne0 * 11u) ^ (ne1 * 29u) ^ (ne2 * 53u) ^ (ne3 * 97u) ^
                   (tc->interleaved ? 0x101u : 0u) ^ (tc->dst_f16 ? 0x202u : 0u);
    for (uint32_t b = 0; b < ne3; ++b) {
        for (uint32_t t = 0; t < ne2; ++t) {
            for (uint32_t h = 0; h < ne1; ++h) {
                uint8_t * row = src_base + (size_t) b * src0_nb3 +
                                (size_t) t * src0_nb2 + (size_t) h * src0_nb1;
                for (uint32_t i = 0; i < ne0; ++i) {
                    const float v = tc->identity_pe
                        ? (float) (1000u * (b + 1u) + 100u * (t + 1u) + 10u * (h + 1u)) + (float) i * 0.125f
                        : rand_f32(&rng, -3.5f, 3.5f);
                    memcpy(row + (size_t) i * sizeof(float), &v, sizeof(float));
                }
            }
        }
    }

    for (uint32_t t = 0; t < ne2; ++t) {
        for (uint32_t j = 0; j < half_dim; ++j) {
            uint8_t * m = pe_base + (size_t) t * pe_nb3 + (size_t) j * pe_nb2;
            float m00, m01, m10, m11;
            if (tc->identity_pe) {
                m00 = 1.0f; m01 = 0.0f; m10 = 0.0f; m11 = 1.0f;
            } else if (tc->interleaved) {
                m00 = rand_f32(&rng, -2.0f, 2.0f);
                m01 = rand_f32(&rng, -2.0f, 2.0f);
                m10 = rand_f32(&rng, -2.0f, 2.0f);
                m11 = rand_f32(&rng, -2.0f, 2.0f);
            } else {
                const float angle = rand_f32(&rng, -6.0f, 6.0f);
                const float c = cosf(angle);
                const float s = sinf(angle);
                m00 = c; m01 = -s; m10 = s; m11 = c;
            }
            memcpy(m, &m00, sizeof(float));
            memcpy(m + pe_nb0, &m01, sizeof(float));
            memcpy(m + pe_nb1, &m10, sizeof(float));
            memcpy(m + pe_nb1 + pe_nb0, &m11, sizeof(float));
        }
    }

    struct htp_rope_apply_kernel_params kp;
    build_host_kparams(&kp, ne0, ne1, ne2, ne3,
                       src0_nb1, src0_nb2, src0_nb3,
                       pe_nb0, pe_nb1, pe_nb2, pe_nb3,
                       tc->interleaved, tc->dst_f16,
                       tc->n_threads, vtcm_cap);

    if (tc->expect_tile != 0u && kp.tok_tile != tc->expect_tile) {
        printf("FAIL %-38s: expected tile=%" PRIu32 " got %" PRIu32 "\n",
               tc->name, tc->expect_tile, kp.tok_tile);
        g_failures++;
    }

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_threads = tc->n_threads;
    ctx.n_threads_div = init_fastdiv_values(tc->n_threads);
    ctx.vtcm_base = vtcm_base;
    ctx.vtcm_size = vtcm_cap;

    dma_queue dmas[HTP_MAX_NTHREADS];
    for (uint32_t i = 0; i < tc->n_threads; ++i) {
        sim_dma_init(&dmas[i], src_base, src0_max_end, dst_base, dst_bytes, vtcm_base, kp.vtcm_bytes);
        ctx.dma[i] = &dmas[i];
    }

    struct htp_tensor t_src0, t_pe, t_dst;
    memset(&t_src0, 0, sizeof(t_src0));
    memset(&t_pe, 0, sizeof(t_pe));
    memset(&t_dst, 0, sizeof(t_dst));
    t_src0.type = HTP_TYPE_F32;
    t_src0.data = (uint64_t) (uintptr_t) src_base;
    t_pe.type   = HTP_TYPE_F32;
    t_pe.data   = (uint64_t) (uintptr_t) pe_base;
    t_dst.type  = tc->dst_f16 ? HTP_TYPE_F16 : HTP_TYPE_F32;
    t_dst.data  = (uint64_t) (uintptr_t) dst_base;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &ctx;
    octx.src[0] = &t_src0;
    octx.src[1] = &t_pe;
    octx.dst    = &t_dst;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    const int status = op_rope_apply(&octx);

    // Compute exact reference for every (batch, head, token) row.
    static float __attribute__((aligned(128))) row_in[256];
    static float __attribute__((aligned(128))) row_out[256];
    for (size_t row = 0; row < total_rows; ++row) {
        const uint32_t token = (uint32_t) (row % ne2);
        const uint32_t head  = (uint32_t) ((row / ne2) % ne1);
        const uint32_t batch = (uint32_t) (row / ((size_t) ne2 * ne1));
        const uint8_t * xr = src_base + (size_t) batch * src0_nb3 +
                             (size_t) token * src0_nb2 + (size_t) head * src0_nb1;
        const uint8_t * pr = pe_base + (size_t) token * pe_nb3;
        memcpy(row_in, xr, row_bytes);
        if (tc->interleaved) {
            ref_rope_interleaved_ieee(row_in, pr, row_out, half_dim, (uint32_t) pe_nb2,
                                      (uint32_t) pe_nb0, (uint32_t) pe_nb1);
        } else {
            ref_rope_split_ieee(row_in, pr, row_out, half_dim, (uint32_t) pe_nb2, (uint32_t) pe_nb1);
        }
        if (tc->dst_f16) {
            hvx_copy_f16_f32_uu(ref_buf + row * dst_row_bytes, (const uint8_t *) row_out, ne0);
        } else {
            memcpy(ref_buf + row * dst_row_bytes, row_out, dst_row_bytes);
        }
    }

    uint32_t dma_oob = 0, dma_imb = 0, guard_bad = 0;
    for (uint32_t i = 0; i < tc->n_threads; ++i) {
        dma_oob += dmas[i].oob_errors;
        if (dmas[i].push_count != dmas[i].pop_count) dma_imb++;
    }
    for (size_t i = 0; i < guard + tc->dst_off_bytes; ++i) {
        if (dst_alloc[i] != 0xa5u) guard_bad++;
    }
    for (size_t i = guard + tc->dst_off_bytes + dst_bytes; i < dst_bytes + tc->dst_off_bytes + 2u * guard; ++i) {
        if (dst_alloc[i] != 0xa5u) guard_bad++;
    }
    for (size_t i = 0; i < guard; ++i) {
        if (g_sim_vtcm_pool[i] != 0x7fu) guard_bad++;
    }
    for (size_t i = guard + kp.vtcm_bytes; i < guard + vtcm_cap + guard; ++i) {
        if (g_sim_vtcm_pool[i] != 0x7fu) guard_bad++;
    }

    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    uint32_t bad_f32 = 0;
    uint32_t bad_f16 = 0;
    uint32_t nonfinite_cnt = 0;
    for (size_t row = 0; row < total_rows; ++row) {
        for (uint32_t col = 0; col < ne0; ++col) {
            if (tc->dst_f16) {
                uint16_t g = 0, e = 0;
                const size_t off = (row * ne0 + col) * sizeof(uint16_t);
                memcpy(&g, dst_base + off, sizeof(uint16_t));
                memcpy(&e, ref_buf + off, sizeof(uint16_t));
                const int diff = abs((int) g - (int) e);
#if __HVX_ARCH__ >= 79
                if (diff != 0) bad_f16++;
#else
                if (diff > 1) bad_f16++;
#endif
            } else {
                float g = 0.0f, e = 0.0f;
                const size_t off = (row * ne0 + col) * sizeof(float);
                memcpy(&g, dst_base + off, sizeof(float));
                memcpy(&e, ref_buf + off, sizeof(float));
                if (!isfinite(g) || !isfinite(e)) {
                    nonfinite_cnt++;
                    continue;
                }
                const uint32_t u = f32_ulp_diff(g, e);
                const float ad = fabsf(g - e);
                if (u > max_ulp) max_ulp = u;
                if (ad > max_abs) max_abs = ad;
#if __HVX_ARCH__ >= 79
                if (half_dim % 32u == 0u) {
                    if (u != 0u) bad_f32++;
                } else {
                    if (ad > 2.0e-6f + 1.0e-6f * fabsf(e)) bad_f32++;
                }
#else
                if (ad > 3.0e-6f + 1.0e-6f * fabsf(e)) bad_f32++;
#endif
            }
        }
    }

    const bool num_ok = (nonfinite_cnt == 0u) && (bad_f32 == 0u) && (bad_f16 == 0u);
    const bool ok = (status == HTP_STATUS_OK) && (dma_oob == 0u) && (dma_imb == 0u) &&
                    (guard_bad == 0u) && num_ok;

    printf("%s %-38s: tile=%2" PRIu32 " st=%d oob=%" PRIu32 " grd=%" PRIu32
           " ulp=%" PRIu32 " abs=%.2e f16bad=%" PRIu32 " nonfinite=%" PRIu32 "\n",
           ok ? "PASS" : "FAIL", tc->name, kp.tok_tile, status, dma_oob, guard_bad,
           max_ulp, (double) max_abs, bad_f16, nonfinite_cnt);
    if (!ok) {
        g_failures++;
    }

    free(src_raw);
    free(pe_raw);
    free(dst_raw);
    free(ref_buf);
}

static void run_full_op_sim_suite(void) {
    const size_t cap_tile4_f32 = 72u * 1024u;
    const size_t cap_tile4_f16 = 56u * 1024u;

    const struct full_op_case cases[] = {
        // Exact maintainer reproducer: F32 D=128, H=2, T=1, nb[1]=640, identity rotation.
        { "fullop_padded_f32_d128_h2_t1_nb640_i",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, true,  false, true  },
        { "fullop_padded_f32_d128_h2_t1_nb640_s",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, false, false, true  },
        // Padded F16 heads (T=1 identity + multi-token/multi-thread).
        { "fullop_padded_f16_d128_h2_t1_nb640_i",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, true,  true,  true  },
        { "fullop_padded_f16_d128_h4_t5_nb640_i",
          128, 4, 5, 2, 640, 4u * 640u + 128u, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false },
        { "fullop_padded_f32_d128_h4_t5_nb640_i",
          128, 4, 5, 2, 640, 4u * 640u + 128u, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false },
        // Partial final tile (full tile + tail 1 and tail 3, F32 & F16, multi-batch, scalar-tail D=96).
        { "fullop_partial_f32_d128_t19_tile16_i",
          128, 4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, true,  false, false },
        { "fullop_partial_f16_d128_t19_tile16_i",
          128, 4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, true,  true,  false },
        { "fullop_partial_f32_t5_tile4_tail1_i",
          128, 4,  5, 1, 0, 4u * 512u + 64u, 0, 4, 0, 0, 0, 1, cap_tile4_f32, 4, true, false, false },
        { "fullop_partial_f16_t5_tile4_tail1_i",
          128, 4,  5, 1, 0, 4u * 512u + 64u, 0, 4, 0, 0, 0, 1, cap_tile4_f16, 4, true, true,  false },
        { "fullop_partial_f32_d96_t19_tile16_i",
          96,  4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, true,  false, false },
        { "fullop_partial_f16_b2_t7_mt2_s",
          128, 4,  7, 2, 0, 0, 0, 4, 0, 0, 0, 2, 0,  0, false, true,  false },
        // Unaligned rows (row_bytes % 128 != 0, dst_row_bytes % 128 != 0, and unaligned DDR bases).
        { "fullop_unalign_f32_d40_padded_i",
          40,  4,  5, 1, 200, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false },
        { "fullop_unalign_f16_d40_padded_i",
          40,  4,  5, 1, 200, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false },
        { "fullop_unalign_f32_d72_padded_i",
          72,  4,  5, 1, 336, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false },
        { "fullop_unalign_f16_d72_padded_i",
          72,  4,  5, 1, 336, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false },
        { "fullop_unalign_f16_d96_padded_i",
          96,  4,  5, 1, 448, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false },
        { "fullop_unalign_ddr_f16_d128_pad_i",
          128, 3,  4, 1, 640, 0, 0, 6, 12, 4, 2, 2, 0, 1, true, true,  false },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_full_op_sim_case(&cases[i]);
    }

    // Verify invalid parameter guards on DSP side.
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_threads = 1;
    ctx.n_threads_div = init_fastdiv_values(1);
    ctx.vtcm_base = g_sim_vtcm_pool + 256u;
    ctx.vtcm_size = 65536u;
    dma_queue dq;
    sim_dma_init(&dq, g_sim_vtcm_pool, 1024, g_sim_vtcm_pool, 1024, ctx.vtcm_base, ctx.vtcm_size);
    ctx.dma[0] = &dq;

    struct htp_tensor t0 = { 0 }, tp = { 0 }, td = { 0 };
    t0.type = HTP_TYPE_F32; t0.data = (uint64_t) (uintptr_t) g_sim_vtcm_pool;
    tp.type = HTP_TYPE_F32; tp.data = (uint64_t) (uintptr_t) g_sim_vtcm_pool;
    td.type = HTP_TYPE_F32; td.data = (uint64_t) (uintptr_t) g_sim_vtcm_pool;
    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.src[0] = &t0; octx.src[1] = &tp; octx.dst = &td;

    struct htp_rope_apply_kernel_params kp;
    build_host_kparams(&kp, 128, 2, 1, 1, 512, 1024, 1024, 4, 8, 16, 1024, true, false, 1, ctx.vtcm_size);
    kp.src0_row_stride = 256;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    if (op_rope_apply(&octx) != HTP_STATUS_INVAL_PARAMS) {
        printf("FAIL fullop_reject_short_stride\n");
        g_failures++;
    } else {
        printf("PASS %-38s: HTP_STATUS_INVAL_PARAMS\n", "fullop_reject_short_stride");
    }

    build_host_kparams(&kp, 128, 2, 4, 1, 512, 1024, 4096, 4, 8, 16, 1024, true, false, 1, ctx.vtcm_size);
    kp.tok_tile = 2;
    kp.src0_row_stride = 640;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    if (op_rope_apply(&octx) != HTP_STATUS_INVAL_PARAMS) {
        printf("FAIL fullop_reject_tiled_padded\n");
        g_failures++;
    } else {
        printf("PASS %-38s: HTP_STATUS_INVAL_PARAMS\n", "fullop_reject_tiled_padded");
    }
}

// -------------------- Part 3: Krea 2 Q/K scalar vs HVX cycle benchmark --------------------

static void bench_krea2_q_and_k(void) {
    const uint32_t half_dim = 64u;
    const uint32_t ne0 = 128u;
    const uint32_t n_tok = 16u;
    const uint32_t pe_nb0 = sizeof(float);
    const uint32_t pe_nb1 = 2u * sizeof(float);
    const uint32_t pe_mat_stride = 4u * sizeof(float);
    const uint32_t pe_row_stride = half_dim * pe_mat_stride;
    const uint32_t cs_stride = htp_rope_apply_cos_sin_stride(half_dim);

    static float __attribute__((aligned(128))) src[16 * 48 * 128];
    static float __attribute__((aligned(128))) dst[16 * 48 * 128];
    static uint8_t __attribute__((aligned(128))) pe[16 * 64 * 16];
    static uint8_t __attribute__((aligned(128))) cs[4 * 256];

    uint32_t rng = 0x2468ace1u;
    for (size_t i = 0; i < sizeof(src) / sizeof(float); ++i) {
        src[i] = rand_f32(&rng, -2.0f, 2.0f);
    }
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t j = 0; j < half_dim; ++j) {
            float * m = (float *) (pe + t * pe_row_stride + j * pe_mat_stride);
            float a = rand_f32(&rng, -3.14f, 3.14f);
            m[0] = cosf(a); m[1] = -sinf(a); m[2] = sinf(a); m[3] = cosf(a);
        }
    }

    const uint32_t head_counts[2] = { 48u, 12u };
    const char * names[2] = { "Krea2-Q (48h x 128d x 16t)", "Krea2-K (12h x 128d x 16t)" };
    for (int k = 0; k < 2; ++k) {
        const uint32_t ne1 = head_counts[k];
        const uint64_t t0 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0; t < n_tok; ++t) {
            const uint8_t * pe_r = pe + t * pe_row_stride;
            for (uint32_t h = 0; h < ne1; ++h) {
                audit_rope_scalar_ref(src + (t * ne1 + h) * ne0, pe_r,
                                      dst + (t * ne1 + h) * ne0,
                                      half_dim, pe_mat_stride, pe_nb0, pe_nb1);
            }
        }
        const uint64_t t1 = hexagon_sim_read_pcycles();
        const uint64_t cyc_scalar = t1 - t0;

        float * c0v = (float *) (cs + 0u * cs_stride);
        float * nsv = (float *) (cs + 1u * cs_stride);
        float * sv  = (float *) (cs + 2u * cs_stride);
        float * c1v = (float *) (cs + 3u * cs_stride);

        const uint64_t t2 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0; t < n_tok; ++t) {
            const uint8_t * pe_r = pe + t * pe_row_stride;
            audit_rope_pack_mat2x2(pe_r, half_dim, pe_mat_stride, pe_nb0, pe_nb1, c0v, nsv, sv, c1v);
            for (uint32_t h = 0; h < ne1; ++h) {
                audit_rope_interleaved_f32_a(src + (t * ne1 + h) * ne0,
                                             dst + (t * ne1 + h) * ne0,
                                             half_dim, c0v, nsv, sv, c1v);
            }
        }
        const uint64_t t3 = hexagon_sim_read_pcycles();
        const uint64_t cyc_hvx = t3 - t2;

        printf("BENCH %-28s: scalar=%llu cyc  hvx=%llu cyc  speedup=%.2fx\n",
               names[k],
               (unsigned long long) cyc_scalar,
               (unsigned long long) cyc_hvx,
               cyc_hvx > 0 ? (double) cyc_scalar / (double) cyc_hvx : 0.0);
    }
}

int main(void) {
    // 1. Row-helper parity checks
    check_case("krea2_q_aligned_rot",     64, 48, 4, 0, 0, false, true);
    check_case("krea2_k_aligned_rot",     64, 12, 4, 0, 0, false, true);
    check_case("arbitrary_2x2_aligned",   64,  8, 4, 0, 0, true,  true);
    check_case("strided_pe_aligned",      64,  8, 6, 0, 0, true,  true);
    check_case("d64_aligned_f32_f16",     32,  8, 4, 0, 0, true,  true);
    check_case("tail_half48_d96",         48,  6, 4, 0, 0, true,  true);
    check_case("tail_half20_d40",         20,  6, 4, 0, 0, true,  true);
    check_case("unaligned_src_dst_d128",  64,  6, 4, 3, 5, true,  false);

    // 2. VTCM sizing invariant check
    struct htp_rope_apply_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.half_dim = 64; kp.ne0 = 128; kp.ne1 = 48; kp.tok_tile = 4;
    kp.spad_row_bytes = 512; kp.spad_dst_row_bytes = 256;
    kp.interleaved = 0;
    const uint32_t v_split = htp_rope_apply_vtcm_half_bytes(&kp);
    kp.interleaved = 1;
    const uint32_t v_inter = htp_rope_apply_vtcm_half_bytes(&kp);
    if (v_inter != v_split + 512u) {
        printf("FAIL vtcm_half_bytes: split=%" PRIu32 " inter=%" PRIu32 " (expected +512)\n", v_split, v_inter);
        g_failures++;
    } else {
        printf("PASS vtcm_half_bytes                  : split=%" PRIu32 " inter=%" PRIu32 " (+512B)\n", v_split, v_inter);
    }

    // 3. Full op_rope_apply() end-to-end DMA/tiling/stride/unaligned regression suite
    run_full_op_sim_suite();

    // 4. Scalar vs HVX cycle benchmark
    bench_krea2_q_and_k();

    if (g_failures != 0) {
        printf("ROPE_APPLY_INTERLEAVED_SIM: %d FAILURES\n", g_failures);
        return 1;
    }
    printf("ROPE_APPLY_INTERLEAVED_SIM: ALL PASS\n");
    return 0;
}
