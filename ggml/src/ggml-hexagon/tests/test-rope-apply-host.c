// Host-only full-operation regression test for sdcpp's Hexagon HTP ROPE_APPLY
// (`ggml/src/ggml-hexagon/htp/rope-apply-ops.{h,c}`).
//
// Directly includes the production `rope-apply-ops.c` with a strict bounds- and
// FIFO-checked 2D strided DMA simulator, multi-thread work_queue_run stub, and
// exact HVX word-deinterleave/shuffle & IEEE-754 f32/f16 vector shims so the
// real `op_rope_apply()` + `rope_apply_thread()` runs natively on host CI
// (including `-fsanitize=address,undefined`) with zero Hexagon SDK dependency.
//
// Coverage:
//   - Padded F32 and F16 heads (including the exact D=128, H=2, T=1, nb[1]=640
//     identity-rotation reproducer, multi-token/multi-batch padded heads,
//     non-128B head padding, and head-major/transposed input strides)
//   - Partial final tiles (tok_tile > 1 with T % tok_tile != 0, single-token
//     final tile, batch-boundary splits, multi-thread splits, and tiled F32
//     with non-multiple-of-32 half_dim)
//   - Unaligned rows (row_bytes % 128 != 0 and dst_row_bytes % 128 != 0 for
//     D=40, D=72, D=96, plus unaligned DDR base pointers for src0/pe/dst)
//   - Both interleaved (2x2 matrix) and non-interleaved (split) modes, strided
//     pe layouts, VTCM sizing invariants, sentinel/poison integrity, and invalid
//     parameter rejection.

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Include the production HTP ROPE_APPLY implementation directly against host shims.
#include "rope-apply-ops.c"

static int g_failures = 0;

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

// Mirror the host's ggml_hexagon_rope_apply_params() exactly so host-selected
// tok_tile, strides, and VTCM sizing are exercised end-to-end.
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

// Reference implementation matching ggml_compute_forward_rope_apply() exactly
// (strict non-contracted IEEE-754 mul+add matching HVX vmpy+vadd).
static void ref_rope_apply_full(const uint8_t * src0,
                                const uint8_t * pe,
                                uint8_t * dst,
                                uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                                size_t src0_nb1, size_t src0_nb2, size_t src0_nb3,
                                size_t pe_nb0, size_t pe_nb1, size_t pe_nb2, size_t pe_nb3,
                                bool interleaved, bool dst_f16) {
    const uint32_t half_dim = ne0 / 2u;
    const uint32_t total_rows = ne1 * ne2 * ne3;
    float * rowf = (float *) malloc((size_t) ne0 * sizeof(float));
    if (!rowf) {
        fprintf(stderr, "OOM in ref_rope_apply_full\n");
        exit(2);
    }

    for (uint32_t row = 0; row < total_rows; ++row) {
        const uint32_t token = row % ne2;
        const uint32_t head  = (row / ne2) % ne1;
        const uint32_t batch = row / (ne2 * ne1);
        const uint8_t * x_row = src0 + (size_t) head * src0_nb1 +
                                (size_t) token * src0_nb2 +
                                (size_t) batch * src0_nb3;
        const uint8_t * pe_row = pe + (size_t) token * pe_nb3;

        for (uint32_t j = 0; j < half_dim; ++j) {
            const uint32_t i0 = interleaved ? 2u * j : j;
            const uint32_t i1 = interleaved ? 2u * j + 1u : j + half_dim;
            float a = 0.0f, b = 0.0f;
            memcpy(&a, x_row + (size_t) i0 * sizeof(float), sizeof(float));
            memcpy(&b, x_row + (size_t) i1 * sizeof(float), sizeof(float));

            const uint8_t * m = pe_row + (size_t) j * pe_nb2;
            float c = 0.0f, s = 0.0f;
            memcpy(&c, m, sizeof(float));
            memcpy(&s, m + pe_nb1, sizeof(float));

            if (interleaved) {
                float neg_s = 0.0f, c1 = 0.0f;
                memcpy(&neg_s, m + pe_nb0, sizeof(float));
                memcpy(&c1, m + pe_nb0 + pe_nb1, sizeof(float));
                const float ac  = host_mul_f32(a, c);
                const float bns = host_mul_f32(b, neg_s);
                const float as  = host_mul_f32(a, s);
                const float bc1 = host_mul_f32(b, c1);
                rowf[i0] = host_add_f32(ac, bns);
                rowf[i1] = host_add_f32(as, bc1);
            } else {
                const float ac = host_mul_f32(a, c);
                const float bs = host_mul_f32(b, s);
                const float as = host_mul_f32(a, s);
                const float bc = host_mul_f32(b, c);
                rowf[i0] = host_sub_f32(ac, bs);
                rowf[i1] = host_add_f32(as, bc);
            }
        }

        if (dst_f16) {
            uint8_t * out16 = dst + (size_t) row * ne0 * sizeof(uint16_t);
            for (uint32_t i = 0; i < ne0; ++i) {
                const uint16_t h = host_f32_to_f16_bits(rowf[i]);
                memcpy(out16 + (size_t) i * sizeof(uint16_t), &h, sizeof(uint16_t));
            }
        } else {
            memcpy(dst + (size_t) row * ne0 * sizeof(float), rowf, (size_t) ne0 * sizeof(float));
        }
    }

    free(rowf);
}

struct full_op_case {
    const char * name;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    size_t   src0_nb1;       // 0 => tight (ne0 * 4)
    size_t   src0_nb2;       // 0 => ne1 * nb1
    size_t   src0_nb3;       // 0 => ne2 * nb2
    uint32_t pe_mat_floats;  // 4 => contiguous [2, 2, half_dim], >4 => strided
    uint32_t src_off_bytes;  // unaligned DDR base offset for src0
    uint32_t pe_off_bytes;   // unaligned DDR base offset for pe
    uint32_t dst_off_bytes;  // unaligned DDR base offset for dst
    uint32_t n_threads;
    size_t   vtcm_cap;       // 0 => generous 4 MiB, >0 => exact cap to force tile size
    uint32_t expect_tile;    // 0 => don't assert exact value, >0 => assert kp.tok_tile == expect_tile
    bool     interleaved;
    bool     dst_f16;
    bool     identity_pe;
    bool     arbitrary_2x2;
};

static void run_full_op_case(const struct full_op_case * tc) {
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

    // Compute upper bound on src0 byte span across arbitrary (possibly transposed) strides.
    size_t src0_max_end = row_bytes;
    if (ne1 > 1u) src0_max_end += (size_t) (ne1 - 1u) * src0_nb1;
    if (ne2 > 1u) src0_max_end += (size_t) (ne2 - 1u) * src0_nb2;
    if (ne3 > 1u) src0_max_end += (size_t) (ne3 - 1u) * src0_nb3;

    const size_t pe_bytes = (size_t) ne2 * pe_nb3;
    const size_t guard = 256u;

    uint8_t * src_alloc = (uint8_t *) aligned_alloc(128, ((src0_max_end + tc->src_off_bytes + 2u * guard + 127u) & ~(size_t) 127u));
    uint8_t * pe_alloc  = (uint8_t *) aligned_alloc(128, ((pe_bytes + tc->pe_off_bytes + 2u * guard + 127u) & ~(size_t) 127u));
    uint8_t * dst_alloc = (uint8_t *) aligned_alloc(128, ((dst_bytes + tc->dst_off_bytes + 2u * guard + 127u) & ~(size_t) 127u));
    uint8_t * ref_buf   = (uint8_t *) malloc(dst_bytes ? dst_bytes : 1u);

    const size_t vtcm_cap = tc->vtcm_cap ? tc->vtcm_cap : (4u * 1024u * 1024u);
    uint8_t * vtcm_alloc = (uint8_t *) aligned_alloc(128, ((vtcm_cap + 2u * guard + 127u) & ~(size_t) 127u));

    if (!src_alloc || !pe_alloc || !dst_alloc || !ref_buf || !vtcm_alloc) {
        fprintf(stderr, "OOM allocating test buffers for %s\n", tc->name);
        exit(2);
    }

    // Fill entire src0 allocation with distinctive poison floats (not NaN only,
    // also distinct finite sentinel pattern in padding gaps so even identity
    // rotation cannot accidentally match if a DMA reads padding!).
    const uint32_t src_poison_bits = 0x7fc0deadu; // qNaN poison
    const size_t src_alloc_words = (src0_max_end + tc->src_off_bytes + 2u * guard) / sizeof(uint32_t);
    for (size_t i = 0; i < src_alloc_words; ++i) {
        memcpy(src_alloc + i * sizeof(uint32_t), &src_poison_bits, sizeof(uint32_t));
    }
    memset(pe_alloc, 0x5a, pe_bytes + tc->pe_off_bytes + 2u * guard);
    memset(dst_alloc, 0xa5, dst_bytes + tc->dst_off_bytes + 2u * guard);
    memset(vtcm_alloc, 0x7f, vtcm_cap + 2u * guard);

    uint8_t * src_base = src_alloc + guard + tc->src_off_bytes;
    uint8_t * pe_base  = pe_alloc + guard + tc->pe_off_bytes;
    uint8_t * dst_base = dst_alloc + guard + tc->dst_off_bytes;
    uint8_t * vtcm_base = vtcm_alloc + guard; // guard=256 => 128B aligned

    // Populate valid src0 rows with deterministic, head/token/batch-distinguishable values.
    uint32_t rng = 0x9e3779b9u ^ (ne0 * 13u) ^ (ne1 * 37u) ^ (ne2 * 71u) ^ (ne3 * 131u) ^
                   (tc->interleaved ? 0x10001u : 0u) ^ (tc->dst_f16 ? 0x20002u : 0u);
    for (uint32_t b = 0; b < ne3; ++b) {
        for (uint32_t t = 0; t < ne2; ++t) {
            for (uint32_t h = 0; h < ne1; ++h) {
                uint8_t * row = src_base + (size_t) b * src0_nb3 +
                                (size_t) t * src0_nb2 + (size_t) h * src0_nb1;
                for (uint32_t i = 0; i < ne0; ++i) {
                    const float val = tc->identity_pe
                        ? (float) (1000u * (b + 1u) + 100u * (t + 1u) + 10u * (h + 1u)) + (float) i * 0.125f
                        : rand_f32(&rng, -4.0f, 4.0f);
                    memcpy(row + (size_t) i * sizeof(float), &val, sizeof(float));
                }
            }
        }
    }

    // Populate pe matrices.
    for (uint32_t t = 0; t < ne2; ++t) {
        for (uint32_t j = 0; j < half_dim; ++j) {
            uint8_t * m = pe_base + (size_t) t * pe_nb3 + (size_t) j * pe_nb2;
            float m00, m01, m10, m11;
            if (tc->identity_pe) {
                m00 = 1.0f; m01 = 0.0f; m10 = 0.0f; m11 = 1.0f;
            } else if (tc->arbitrary_2x2 && tc->interleaved) {
                m00 = rand_f32(&rng, -2.0f, 2.0f);
                m01 = rand_f32(&rng, -2.0f, 2.0f);
                m10 = rand_f32(&rng, -2.0f, 2.0f);
                m11 = rand_f32(&rng, -2.0f, 2.0f);
            } else {
                const float angle = rand_f32(&rng, -8.0f, 8.0f);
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

    // Build host kparams.
    struct htp_rope_apply_kernel_params kp;
    build_host_kparams(&kp, ne0, ne1, ne2, ne3,
                       src0_nb1, src0_nb2, src0_nb3,
                       pe_nb0, pe_nb1, pe_nb2, pe_nb3,
                       tc->interleaved, tc->dst_f16,
                       tc->n_threads, vtcm_cap);

    if (tc->expect_tile != 0u && kp.tok_tile != tc->expect_tile) {
        printf("FAIL %-42s: expected tok_tile=%" PRIu32 " got %" PRIu32 "\n",
               tc->name, tc->expect_tile, kp.tok_tile);
        g_failures++;
    }

    // Set up HTP context with bounds-checked DMA queues.
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_threads = tc->n_threads;
    ctx.vtcm_base = vtcm_base;
    ctx.vtcm_size = vtcm_cap;

    dma_queue dmas[HTP_MAX_NTHREADS];
    for (uint32_t i = 0; i < tc->n_threads; ++i) {
        host_dma_init(&dmas[i],
                      src_base, src0_max_end,
                      dst_base, dst_bytes,
                      vtcm_base, kp.vtcm_bytes);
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

    // Compute exact CPU reference.
    ref_rope_apply_full(src_base, pe_base, ref_buf,
                        ne0, ne1, ne2, ne3,
                        src0_nb1, src0_nb2, src0_nb3,
                        pe_nb0, pe_nb1, pe_nb2, pe_nb3,
                        tc->interleaved, tc->dst_f16);

    bool ok = (status == HTP_STATUS_OK);
    uint32_t dma_errors = 0;
    uint32_t dma_imbalance = 0;
    for (uint32_t i = 0; i < tc->n_threads; ++i) {
        dma_errors += dmas[i].oob_errors;
        if (dmas[i].push_count != dmas[i].pop_count) {
            dma_imbalance++;
        }
    }
    if (dma_errors != 0u || dma_imbalance != 0u) {
        ok = false;
    }

    // Check dst and VTCM guard bands.
    uint32_t guard_bad = 0;
    for (size_t i = 0; i < guard + tc->dst_off_bytes; ++i) {
        if (dst_alloc[i] != 0xa5u) guard_bad++;
    }
    for (size_t i = guard + tc->dst_off_bytes + dst_bytes; i < dst_bytes + tc->dst_off_bytes + 2u * guard; ++i) {
        if (dst_alloc[i] != 0xa5u) guard_bad++;
    }
    for (size_t i = 0; i < guard; ++i) {
        if (vtcm_alloc[i] != 0x7fu) guard_bad++;
    }
    for (size_t i = guard + kp.vtcm_bytes; i < vtcm_cap + 2u * guard; ++i) {
        if (vtcm_alloc[i] != 0x7fu) guard_bad++;
    }
    if (guard_bad != 0u) {
        ok = false;
    }

    // Compare output element-by-element.
    uint32_t bad_elems = 0;
    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    size_t first_bad_row = 0, first_bad_col = 0;
    float first_got = 0.0f, first_exp = 0.0f;
    uint16_t first_got16 = 0, first_exp16 = 0;

    for (size_t row = 0; row < total_rows; ++row) {
        for (uint32_t col = 0; col < ne0; ++col) {
            if (tc->dst_f16) {
                uint16_t got = 0, exp = 0;
                const size_t off = (row * ne0 + col) * sizeof(uint16_t);
                memcpy(&got, dst_base + off, sizeof(uint16_t));
                memcpy(&exp, ref_buf + off, sizeof(uint16_t));
                if (got != exp) {
                    if (bad_elems == 0u) {
                        first_bad_row = row;
                        first_bad_col = col;
                        first_got16 = got;
                        first_exp16 = exp;
                    }
                    bad_elems++;
                }
            } else {
                float got = 0.0f, exp = 0.0f;
                const size_t off = (row * ne0 + col) * sizeof(float);
                memcpy(&got, dst_base + off, sizeof(float));
                memcpy(&exp, ref_buf + off, sizeof(float));
                const uint32_t ulp = f32_ulp_diff(got, exp);
                const float ad = (isnan(got) || isnan(exp)) ? INFINITY : fabsf(got - exp);
                if (ulp > max_ulp) max_ulp = ulp;
                if (ad > max_abs) max_abs = ad;
                if (ulp > 1u || isnan(got)) {
                    if (bad_elems == 0u) {
                        first_bad_row = row;
                        first_bad_col = col;
                        first_got = got;
                        first_exp = exp;
                    }
                    bad_elems++;
                }
            }
        }
    }

    if (bad_elems != 0u) {
        ok = false;
    }

    if (ok) {
        printf("PASS %-42s: D=%3" PRIu32 " H=%2" PRIu32 " T=%2" PRIu32 " B=%" PRIu32
               " tile=%2" PRIu32 " %s %s max_ulp=%" PRIu32 " max_abs=%.2e\n",
               tc->name, ne0, ne1, ne2, ne3, kp.tok_tile,
               tc->interleaved ? "inter" : "split",
               tc->dst_f16 ? "F16" : "F32",
               max_ulp, (double) max_abs);
    } else {
        printf("FAIL %-42s: status=%d dma_oob=%" PRIu32 " dma_imb=%" PRIu32
               " guard_bad=%" PRIu32 " bad_elems=%" PRIu32 " tile=%" PRIu32,
               tc->name, status, dma_errors, dma_imbalance, guard_bad, bad_elems, kp.tok_tile);
        if (bad_elems != 0u) {
            if (tc->dst_f16) {
                printf(" first[row=%zu,col=%zu] got=0x%04x exp=0x%04x",
                       first_bad_row, first_bad_col, (unsigned) first_got16, (unsigned) first_exp16);
            } else {
                printf(" first[row=%zu,col=%zu] got=%g exp=%g",
                       first_bad_row, first_bad_col, (double) first_got, (double) first_exp);
            }
        }
        printf("\n");
        g_failures++;
    }

    free(src_alloc);
    free(pe_alloc);
    free(dst_alloc);
    free(ref_buf);
    free(vtcm_alloc);
}

static void run_guard_and_negative_tests(void) {
    // 1. VTCM sizing invariant: interleaved adds 2 * cos_sin_stride(half_dim).
    struct htp_rope_apply_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.half_dim = 64; kp.ne0 = 128; kp.ne1 = 48; kp.tok_tile = 4;
    kp.spad_row_bytes = 512; kp.spad_dst_row_bytes = 256;
    kp.interleaved = 0;
    const uint32_t v_split = htp_rope_apply_vtcm_half_bytes(&kp);
    kp.interleaved = 1;
    const uint32_t v_inter = htp_rope_apply_vtcm_half_bytes(&kp);
    if (v_inter != v_split + 512u) {
        printf("FAIL vtcm_half_bytes: split=%" PRIu32 " inter=%" PRIu32 "\n", v_split, v_inter);
        g_failures++;
    } else {
        printf("PASS %-42s: split=%" PRIu32 " inter=%" PRIu32 " (+512B)\n",
               "vtcm_half_bytes_invariant", v_split, v_inter);
    }

    // 2. Negative parameter validation in op_rope_apply.
    uint8_t dummy_src[1024] __attribute__((aligned(128)));
    uint8_t dummy_pe[1024]  __attribute__((aligned(128)));
    uint8_t dummy_dst[1024] __attribute__((aligned(128)));
    uint8_t dummy_vtcm[65536] __attribute__((aligned(128)));
    memset(dummy_src, 0, sizeof(dummy_src));
    memset(dummy_pe, 0, sizeof(dummy_pe));
    memset(dummy_dst, 0, sizeof(dummy_dst));
    memset(dummy_vtcm, 0, sizeof(dummy_vtcm));

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_threads = 1;
    ctx.vtcm_base = dummy_vtcm;
    ctx.vtcm_size = sizeof(dummy_vtcm);
    dma_queue dq;
    host_dma_init(&dq, dummy_src, sizeof(dummy_src), dummy_dst, sizeof(dummy_dst),
                  dummy_vtcm, sizeof(dummy_vtcm));
    ctx.dma[0] = &dq;

    struct htp_tensor t_src0 = { 0 }, t_pe = { 0 }, t_dst = { 0 };
    t_src0.type = HTP_TYPE_F32; t_src0.data = (uint64_t) (uintptr_t) dummy_src;
    t_pe.type   = HTP_TYPE_F32; t_pe.data   = (uint64_t) (uintptr_t) dummy_pe;
    t_dst.type  = HTP_TYPE_F32; t_dst.data  = (uint64_t) (uintptr_t) dummy_dst;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.src[0] = &t_src0; octx.src[1] = &t_pe; octx.dst = &t_dst;

    // 2a. src0_row_stride < row_bytes must be rejected.
    build_host_kparams(&kp, 128, 2, 1, 1, 512, 1024, 1024, 4, 8, 16, 1024, true, false, 1, sizeof(dummy_vtcm));
    kp.src0_row_stride = 256;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    int rc = op_rope_apply(&octx);
    if (rc != HTP_STATUS_INVAL_PARAMS) {
        printf("FAIL reject_short_src0_row_stride: expected %d got %d\n", HTP_STATUS_INVAL_PARAMS, rc);
        g_failures++;
    } else {
        printf("PASS %-42s: rc=%d (HTP_STATUS_INVAL_PARAMS)\n", "reject_short_src0_row_stride", rc);
    }

    // 2b. tok_tile > 1 with padded heads (src0_row_stride != row_bytes) must be rejected.
    build_host_kparams(&kp, 128, 2, 4, 1, 512, 1024, 4096, 4, 8, 16, 1024, true, false, 1, sizeof(dummy_vtcm));
    kp.tok_tile = 2;
    kp.src0_row_stride = 640;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    rc = op_rope_apply(&octx);
    if (rc != HTP_STATUS_INVAL_PARAMS) {
        printf("FAIL reject_tiled_padded_heads: expected %d got %d\n", HTP_STATUS_INVAL_PARAMS, rc);
        g_failures++;
    } else {
        printf("PASS %-42s: rc=%d (HTP_STATUS_INVAL_PARAMS)\n", "reject_tiled_padded_heads", rc);
    }

    // 2c. vtcm_size smaller than actual htp_rope_apply_vtcm_half_bytes must be rejected.
    build_host_kparams(&kp, 128, 2, 1, 1, 640, 1280, 1280, 4, 8, 16, 1024, true, false, 1, sizeof(dummy_vtcm));
    ctx.vtcm_size = kp.vtcm_bytes - 128u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    rc = op_rope_apply(&octx);
    if (rc != HTP_STATUS_VTCM_TOO_SMALL) {
        printf("FAIL reject_small_vtcm: expected %d got %d\n", HTP_STATUS_VTCM_TOO_SMALL, rc);
        g_failures++;
    } else {
        printf("PASS %-42s: rc=%d (HTP_STATUS_VTCM_TOO_SMALL)\n", "reject_small_vtcm", rc);
    }
}

int main(void) {
    // Choose a VTCM cap that forces tok_tile=4 for D=128 H=4 F32 (half=2*4*4*512+2*4*4*512+1024=33792 -> 2 threads = 135168).
    // For 1 thread: half(tile=4)=33792 => vtcm=67584; half(tile=5)=41984 => vtcm=83968.
    const size_t cap_tile4_1t_f32 = 72u * 1024u;
    // For D=128 H=4 F16 1 thread: half(tile=4)=2*4*4*512+2*4*4*256+1024+640=26368 (aligned 26368) => vtcm=52736; tile=5 => 65024.
    const size_t cap_tile4_1t_f16 = 56u * 1024u;

    const struct full_op_case cases[] = {
        // 1. Exact maintainer reproducer: F32 D=128, H=2, T=1, nb[1]=640, identity rotation.
        { "padded_f32_d128_h2_t1_nb640_inter",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, true,  false, true,  false },
        { "padded_f32_d128_h2_t1_nb640_split",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, false, false, true,  false },

        // 2. Padded F16 heads (T=1 identity + multi-token/multi-batch/multi-thread + non-128B padding).
        { "padded_f16_d128_h2_t1_nb640_inter",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, true,  true,  true,  false },
        { "padded_f16_d128_h2_t1_nb640_split",
          128, 2, 1, 1, 640, 0, 0, 4, 0, 0, 0, 1, 0, 1, false, true,  true,  false },
        { "padded_f32_d128_h4_t5_b2_nb640_inter",
          128, 4, 5, 2, 640, 4u * 640u + 128u, 0, 4, 0, 0, 0, 4, 0, 1, true,  false, false, true  },
        { "padded_f16_d128_h4_t5_b2_nb640_inter",
          128, 4, 5, 2, 640, 4u * 640u + 128u, 0, 4, 0, 0, 0, 4, 0, 1, true,  true,  false, true  },
        { "padded_f16_d128_h4_t5_b2_nb640_split",
          128, 4, 5, 2, 640, 4u * 640u + 128u, 0, 4, 0, 0, 0, 4, 0, 1, false, true,  false, false },
        { "padded_f32_non128_nb528_h3_t4_inter",
          128, 3, 4, 1, 528, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false, true  },
        { "padded_f16_non128_nb528_h3_t4_inter",
          128, 3, 4, 1, 528, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        // Transposed / head-major source layout (nb[2] = row_bytes, nb[1] = T * row_bytes)
        { "transposed_f32_d128_h4_t5_inter",
          128, 4, 5, 1, 5u * 512u, 512u, 4u * 5u * 512u, 4, 0, 0, 0, 2, 0, 1, true, false, false, true },
        { "transposed_f16_d128_h4_t5_inter",
          128, 4, 5, 1, 5u * 512u, 512u, 4u * 5u * 512u, 4, 0, 0, 0, 2, 0, 1, true, true,  false, true },

        // 3. Partial final tile (tok_tile > 1: full tile + partial tail, single-token tail, batch split, multi-thread).
        { "partial_tile_f32_d128_t19_tile16_inter",
          128, 4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, true,  false, false, true  },
        { "partial_tile_f16_d128_t19_tile16_inter",
          128, 4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, true,  true,  false, true  },
        { "partial_tile_f32_d128_t19_tile16_split",
          128, 4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, false, false, false, false },
        { "partial_tile_f16_d128_t19_tile16_split",
          128, 4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, false, true,  false, false },
        { "partial_tile_f32_t5_tile4_tail1_inter",
          128, 4, 5, 1, 0, 4u * 512u + 64u, 0, 4, 0, 0, 0, 1, cap_tile4_1t_f32, 4, true, false, false, true },
        { "partial_tile_f16_t5_tile4_tail1_inter",
          128, 4, 5, 1, 0, 4u * 512u + 64u, 0, 4, 0, 0, 0, 1, cap_tile4_1t_f16, 4, true, true,  false, true },
        { "partial_tile_f32_b2_t7_mt3_inter",
          128, 4, 7, 2, 0, 0, 0, 4, 0, 0, 0, 3, 0, 16, true,  false, false, true  },
        { "partial_tile_f16_b2_t7_mt3_inter",
          128, 4, 7, 2, 0, 0, 0, 4, 0, 0, 0, 3, 0, 16, true,  true,  false, true  },
        // Tiled F32 with half_dim=48 (row_bytes=384 == 3*128, can_tile=true, exercises HVX+scalar tail inside tile!)
        { "partial_tile_f32_d96_t19_tail_inter",
          96,  4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, true,  false, false, true  },
        { "partial_tile_f32_d96_t19_tail_split",
          96,  4, 19, 1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 16, false, false, false, false },

        // 4. Unaligned rows: row_bytes % 128 != 0 and/or dst_row_bytes % 128 != 0 (packed + padded).
        { "unaligned_row_f32_d40_packed_inter",
          40,  4, 5, 1, 0,   0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false, true  },
        { "unaligned_row_f16_d40_packed_inter",
          40,  4, 5, 1, 0,   0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        { "unaligned_row_f32_d40_padded_inter",
          40,  4, 5, 1, 200, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false, true  },
        { "unaligned_row_f16_d40_padded_inter",
          40,  4, 5, 1, 200, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        { "unaligned_row_f32_d72_packed_inter",
          72,  4, 5, 1, 0,   0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false, true  },
        { "unaligned_row_f16_d72_packed_inter",
          72,  4, 5, 1, 0,   0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        { "unaligned_row_f32_d72_padded_inter",
          72,  4, 5, 1, 336, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  false, false, true  },
        { "unaligned_row_f16_d72_padded_inter",
          72,  4, 5, 1, 336, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        { "unaligned_row_f16_d96_packed_inter",
          96,  4, 5, 1, 0,   0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        { "unaligned_row_f16_d96_padded_inter",
          96,  4, 5, 1, 448, 0, 0, 4, 0, 0, 0, 2, 0, 1, true,  true,  false, true  },
        { "unaligned_row_f16_d72_padded_split",
          72,  4, 5, 1, 336, 0, 0, 4, 0, 0, 0, 2, 0, 1, false, true,  false, false },

        // 5. Unaligned DDR base pointers (src0 +12B, pe +4B, dst +4B/+2B) + strided pe.
        { "unaligned_ddr_f32_d128_tiled_inter",
          128, 3, 5, 1, 0,   0, 0, 4, 12, 4, 4, 2, 0, 16, true, false, false, true },
        { "unaligned_ddr_f16_d128_padded_inter",
          128, 3, 5, 1, 640, 0, 0, 6, 12, 4, 2, 2, 0,  1, true, true,  false, true },
        { "unaligned_ddr_f16_d72_padded_inter",
          72,  3, 4, 1, 304, 0, 0, 6, 12, 4, 2, 2, 0,  1, true, true,  false, true },
    };

    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < n_cases; ++i) {
        run_full_op_case(&cases[i]);
    }

    run_guard_and_negative_tests();

    if (g_failures != 0) {
        printf("ROPE_APPLY_HOST_TEST: %d FAILURES\n", g_failures);
        return 1;
    }
    printf("ROPE_APPLY_HOST_TEST: ALL PASS (%zu full-op cases + guards)\n", n_cases);
    return 0;
}
