// W8A8 for MobiInfer hexagon-tiled-v1. The DMA source stays compressed.
#pragma once

static inline HVX_Vector w8_g16_indices(const HVX_Vector * t, int type, int half, int g) {
    if (type == HTP_TYPE_IQ5_NL_G16) {
        return unpack_iq5_nl_g16_u5(t[4 * half + g / 2], t[8 + half], g, Q6_Vb_vsplat_R(15));
    }
    const int  base = half * (type == HTP_TYPE_IQ3_NL_G16 ? 3 : 2);
    HVX_Vector lo   = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(t[base + g / 4], 2 * (g % 4)), Q6_Vb_vsplat_R(3));
    if (type == HTP_TYPE_IQ3_NL_G16) {
        lo = Q6_V_vandor_VQR(lo, Q6_Q_vand_VR(t[base + 2], 0x01010101u << g), 0x04040404);
    }
    return lo;
}

// HQ2 and HQ4 need an extra bit of headroom for coherent FWHT sums.
// Keep the corresponding post-scale in sync with the PTQ replay.
static inline int w8_fwht_shift(int type) {
    return type == HTP_TYPE_IQ2_NL_G16 || type == HTP_TYPE_IQ4_NL ? 7 : 6;
}

// Each vector holds four adjacent K positions for each of 32 output channels.
// Keep the two G16 multipliers distinct until the signed integer rescale.
static inline __attribute__((always_inline)) void w8_pack_tile(const HVX_Vector * t,
                                                               int                type,
                                                               int                half,
                                                               HVX_Vector         lut,
                                                               HVX_Vector         m0,
                                                               HVX_Vector         m1,
                                                               HVX_Vector *       out,
                                                               HVX_Vector *       sum,
                                                               HVX_Vector *       l1,
                                                               bool               fwht) {
    HVX_Vector lo[8], hi[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector a, b;
        if (type == HTP_TYPE_Q8_0) {
            a = Q6_Vh_vshuff_Vh(t[2 * i]);
            b = Q6_Vh_vshuff_Vh(t[2 * i + 1]);
        } else if (type == HTP_TYPE_Q4_0 || type == HTP_TYPE_IQ4_NL) {
            HVX_VectorPair pair = unpack_and_interleave_iq4nl_x2(t[i], Q6_Vb_vsplat_R(15), lut);
            a                   = Q6_V_lo_W(pair);
            b                   = Q6_V_hi_W(pair);
        } else {
            a = Q6_Vb_vlut32_VbVbI(w8_g16_indices(t, type, half, 2 * i), lut, 0);
            b = Q6_Vb_vlut32_VbVbI(w8_g16_indices(t, type, half, 2 * i + 1), lut, 0);
        }
        hmx_w8a8_rescale_pair_wb_ex(a, b, i < 2 ? m0 : m1, out, i, sum, l1, lo, hi, fwht);
    }
    if (fwht) {
        hmx_w8a8_fwht32_s345_store(lo, hi, out, sum, l1, w8_fwht_shift(type));
    }
}

static inline __attribute__((always_inline)) void
w8_pack_group(const uint8_t * raw, int type, int tiles, uint8_t * out, float * scales, HVX_Vector * bias, bool fwht) {
    static const int8_t q40[128]
        __attribute__((aligned(128))) = { -128, 0, -112, 0, -96, 0, -80, 0, -64, 0, -48, 0, -32, 0, -16, 0,
                                          0,    0, 16,   0, 32,  0, 48,  0, 64,  0, 80,  0, 96,  0, 112, 0 };
    const int       stride            = htp_tensor_get_tile_padded_size(type);
    const bool      g16               = htp_tensor_get_tile_k(type) == 64;
    const uint8_t * table             = type == HTP_TYPE_IQ2_NL_G16 ? kvalues_iq2nl_u8_lut :
                                        type == HTP_TYPE_IQ3_NL_G16 ? kvalues_iq3nl_u8_lut :
                                                                      kvalues_iq5nl_u8_lut;
    HVX_Vector      lut               = g16                   ? Q6_V_vxor_VV(hvx_vmem(table), Q6_Vb_vsplat_R(128)) :
                                        type == HTP_TYPE_Q4_0 ? hvx_vmem(q40) :
                                                                hvx_vmem(kvalues_iq4nl_lut);
    HVX_Vector      peak              = Q6_V_vzero();
    for (int i = 0; i < tiles; i += g16 ? 2 : 1) {
        HVX_Vector sc = hvx_vmem(raw + (i / (1 + g16) + 1) * stride - 128);
        if (g16) {
            peak = Q6_Vub_vmax_VubVub(peak, sc);
        } else {
            peak = Q6_Vh_vmax_VhVh(peak, Q6_V_vand_VV(sc, Q6_Vh_vsplat_R(0x7fff)));
        }
    }
    if (g16) {
        peak = Q6_Vub_vmax_VubVub(peak, Q6_V_vror_VR(peak, 64));
        peak = Q6_Vub_vmax_VubVub(peak, Q6_V_vror_VR(peak, 32));
        peak = Q6_V_lo_W(hvx_ue5m3_unpack_fp16(peak));
    }
    HVX_Vector max_sf, inv;
    hmx_w8a8_inv127_from_max_f16(peak, &max_sf, &inv);
    HVX_Vector sum = Q6_V_vzero(), l1 = Q6_V_vzero();
    for (int i = 0; i < tiles; i++) {
        const uint8_t * t  = raw + (i / (1 + g16)) * stride;
        HVX_Vector      sc = hvx_vmem(t + stride - 128);
        if (g16) {
            HVX_VectorPair d = hvx_ue5m3_unpack_fp16(sc);
            sc               = (i & 1) ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
        }
        HVX_Vector m0 = hmx_w8a8_m_b4_from_f16(sc, inv);
        HVX_Vector m1 = g16 ? hmx_w8a8_m_b4_from_f16(Q6_V_vror_VR(sc, 64), inv) : m0;
        w8_pack_tile((const HVX_Vector *) t, type, i & 1, lut, m0, m1, (HVX_Vector *) (out + i * 2048), &sum, &l1,
                     fwht);
    }
    const float factor = (fwht ? (float) (1 << (w8_fwht_shift(type) - 1)) : 128.f) / (type == HTP_TYPE_Q4_0 ? 127.f * 16 : 127.f);
    hmx_w8a8_emit_scales_and_bias(max_sf, factor, sum, l1, scales, bias);
}

struct w8_job {
    const struct htp_tensor *       act, *dst, *up;
    const struct mmid_row_mapping * map;
    uint8_t *                       a, *w, *raw, *bias, *out;
    float *                         da, *dw, *scratch;
    int                             k, type, group, ng, mr, rows, nc, cols;
    size_t                          slot_bytes;
    bool                            fwht;
};

static void w8_activation(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    struct w8_job *           j   = data;
    const struct htp_tensor * x   = j->act;
    const int                 k   = j->k;
    float *                   tmp = j->scratch + ith * 4 * k;
    for (int r = ith * 4; r < j->rows; r += 4 * nth) {
        const int     valid = MIN(4, j->rows - r);
        const float * p[4];
        for (int u = 0; u < 4; ++u) {
            if (u >= valid) {
                p[u] = p[0];
                continue;
            }
            const int    row = j->mr + r + u;
            const size_t offset =
                j->map ? (j->map[row].i1 % x->ne[1]) * x->nb[1] + j->map[row].i2 * x->nb[2] : row * x->nb[1];
            const HVX_Vector * src = (const HVX_Vector *) (uintptr_t) (x->data + offset);
            if (!(x->flags & HTP_TENSOR_VTCM_PINNED)) {
                hex_l2fetch_block(src, k * (x->type == HTP_TYPE_F16 ? 2 : 4));
            }
            float * buf = tmp + u * k;
            p[u]        = buf;
            if (j->up) {
                const size_t up_off = j->map ?
                                          (j->map[row].i1 % x->ne[1]) * j->up->nb[1] + j->map[row].i2 * j->up->nb[2] :
                                          row * j->up->nb[1];
                hvx_swiglu_f32_row_direct((uint8_t *) buf, (const uint8_t *) src,
                                          (const uint8_t *) (uintptr_t) (j->up->data + up_off), k, k * sizeof(float));
            } else if (x->type == HTP_TYPE_F16) {
                for (int c = 0; c < k; c += 64) {
                    HVX_VectorPair f       = hvx_vec_f16_to_f32(src[c / 64]);
                    hvx_vmem(buf + c)      = Q6_V_lo_W(f);
                    hvx_vmem(buf + c + 32) = Q6_V_hi_W(f);
                }
            } else if (j->fwht) {
                for (int c = 0; c < k; c += 32) {
                    hvx_vmem(buf + c) = src[c / 32];
                }
            } else {
                p[u] = (const float *) src;
            }
        }
        if (j->fwht) {
            const HVX_Vector signs = hvx_vmem(hmx_w8a8_fwht32_rs_f32);
            for (int u = 0; u < valid; u += 2) {
                float *a = tmp + u * k, *b = u + 1 < valid ? a + k : a;
                for (int c = 0; c < k; c += 32) {
                    HVX_VectorPair z    = hvx_w8a8_fwht32_pair_qf(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(a + c), signs),
                                                                  Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(b + c), signs));
                    // A signed qf32 butterfly can leave tiny residuals on all-zero
                    // inputs. Preserve exact zero before measuring the A8 range.
                    HVX_Vector     zero = Q6_V_vzero();
                    HVX_VectorPred za =
                        Q6_Q_vcmp_eq_VwVw(hvx_vec_reduce_max_f32(hvx_vec_abs_f32(hvx_vmem(a + c))), zero);
                    HVX_VectorPred zb =
                        Q6_Q_vcmp_eq_VwVw(hvx_vec_reduce_max_f32(hvx_vec_abs_f32(hvx_vmem(b + c))), zero);
                    hvx_vmem(a + c) = Q6_V_vmux_QVV(za, zero, Q6_Vsf_equals_Vqf32(Q6_V_lo_W(z)));
                    if (b != a) {
                        hvx_vmem(b + c) = Q6_V_vmux_QVV(zb, zero, Q6_Vsf_equals_Vqf32(Q6_V_hi_W(z)));
                    }
                }
            }
        }
        for (int g = 0; g < j->ng; ++g) {
            const int start = g * j->group;
            w8_quantize_quad(j->a + (r / 64) * 64 * k, j->da + r * j->ng + g * 4, p[0], p[1], p[2], p[3], (r % 64) / 4,
                             start, MIN(k - start, j->group) / 32, valid);
        }
    }
}

static void w8_weight(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    struct w8_job * j      = data;
    const int       tk     = htp_tensor_get_tile_k(j->type);
    const int       stride = htp_tensor_get_tile_padded_size(j->type);
    for (int i = ith; i < (j->cols / 32) * j->ng; i += nth) {
        const int       ct = i / j->ng, start = (i % j->ng) * j->group;
        const uint8_t * raw    = j->raw + ((ct * j->k + start) / tk) * stride;
        uint8_t *       w      = j->w + (ct / 2) * 64 * j->k + start * 64 + (ct % 2) * 1024;
        // Specialize the hot loops so format branches and variable shifts
        // stay outside the tile loop. FWHT shares the generic implementation.
        const int       tiles  = MIN(j->k - start, j->group) / 32;
        float *         scales = j->dw + i * 32;
        HVX_Vector *    bias   = (HVX_Vector *) (j->bias + i * 512);
        if (j->fwht) {
            w8_pack_group(raw, j->type, tiles, w, scales, bias, true);
        } else {
#define W8_CASE(t)                                            \
    case t:                                                   \
        w8_pack_group(raw, t, tiles, w, scales, bias, false); \
        break
            switch (j->type) {
                W8_CASE(HTP_TYPE_IQ3_NL_G16);
                W8_CASE(HTP_TYPE_IQ2_NL_G16);
                W8_CASE(HTP_TYPE_IQ5_NL_G16);
                W8_CASE(HTP_TYPE_IQ4_NL);
                W8_CASE(HTP_TYPE_Q4_0);
                W8_CASE(HTP_TYPE_Q8_0);
            }
#undef W8_CASE
        }
    }
}

static void w8_dot(const htp_thread_t * th, void * data) {
    struct w8_job * j = data;
    core_dot_chunk_w8a8_sm(j->group / 32, j->out, j->a, j->w, j->bias, (j->rows + 63) / 64, j->cols / 32, j->k / 32,
                           j->ng);
}

static inline HVX_Vector w8_scale_row(HVX_Vector v, HVX_Vector da, HVX_Vector dw) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v), da), dw));
}

static void w8_store(const htp_thread_t * th, unsigned nth, unsigned ith, void * data) {
    const struct w8_job * j  = data;
    const int             mt = (j->rows + 63) / 64, nt = j->cols / 32;
    // Four rows per vector of high/low bytes. Convert each group before accumulating.
    for (int r = ith * 4; r < j->rows; r += 4 * nth) {
        float *   dst[4];
        const int valid = MIN(4, j->rows - r);
        for (int u = 0; u < valid; u++) {
            const int    row = j->mr + r + u;
            const size_t off =
                j->map ? j->map[row].i1 * j->dst->nb[1] + j->map[row].i2 * j->dst->nb[2] : row * j->dst->nb[1];
            dst[u] = (float *) (uintptr_t) (j->dst->data + off) + j->nc;
        }
        if (j->ng == 1 && valid == 4) {
            // Hoist scalar VTCM reads and avoid loop-carried vector spills.
            const HVX_Vector da0 = hvx_vec_splat_f32(j->da[r]);
            const HVX_Vector da1 = hvx_vec_splat_f32(j->da[r + 1]);
            const HVX_Vector da2 = hvx_vec_splat_f32(j->da[r + 2]);
            const HVX_Vector da3 = hvx_vec_splat_f32(j->da[r + 3]);
            const uint8_t *  t   = j->out + (r / 64) * nt * 4096 + (r % 64) / 4 * 128;
            for (int c = 0; c < nt; c++, t += 4096) {
                HVX_VectorPair h =
                    Q6_W_vshuff_VVR(Q6_V_vxor_VV(hvx_vmem(t), Q6_Vb_vsplat_R(128)), hvx_vmem(t + 2048), -1);
                HVX_VectorPair x = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), y = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
                HVX_Vector     dw         = hvx_vec_f32_to_qf32(hvx_vmem(j->dw + c * 32));
                hvx_vmem(dst[0] + 32 * c) = w8_scale_row(Q6_V_lo_W(x), da0, dw);
                hvx_vmem(dst[1] + 32 * c) = w8_scale_row(Q6_V_hi_W(x), da1, dw);
                hvx_vmem(dst[2] + 32 * c) = w8_scale_row(Q6_V_lo_W(y), da2, dw);
                hvx_vmem(dst[3] + 32 * c) = w8_scale_row(Q6_V_hi_W(y), da3, dw);
            }
            continue;
        }
        for (int c = 0; c < nt; c++) {
            // Keep loop-carried array values in IEEE format. With implicit
            // qf32 array temporaries clang can convert lane 0 twice at -O3.
            HVX_Vector acc[4] = { 0 };
            for (int g = 0; g < j->ng; g++) {
                const uint8_t * t = j->out + ((g * mt + r / 64) * nt + c) * 4096 + (r % 64) / 4 * 128;
                HVX_VectorPair  h =
                    Q6_W_vshuff_VVR(Q6_V_vxor_VV(hvx_vmem(t), Q6_Vb_vsplat_R(128)), hvx_vmem(t + 2048), -1);
                HVX_VectorPair x = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), y = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
                HVX_Vector     v[] = { Q6_V_lo_W(x), Q6_V_hi_W(x), Q6_V_lo_W(y), Q6_V_hi_W(y) };
                HVX_Vector     dw  = hvx_vmem(j->dw + (c * j->ng + g) * 32);
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    HVX_Vector da  = hvx_vec_splat_f32(j->da[r * j->ng + g * 4 + u]);
                    HVX_Vector val = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v[u]), da);
                    val            = Q6_Vqf32_vmpy_Vqf32Vqf32(val, hvx_vec_f32_to_qf32(dw));
                    acc[u]         = hvx_vec_add_f32_f32(acc[u], Q6_Vsf_equals_Vqf32(val));
                }
            }
            for (int u = 0; u < valid; ++u) {
                hvx_vmem(dst[u] + 32 * c) = acc[u];
            }
        }
    }
}

// Compute offsets before touching VTCM. A rejected shape leaves the FP16 pipeline intact.
static bool w8_plan(struct htp_context *                ctx,
                    const struct htp_mm_kernel_params * kp,
                    const struct htp_tensor *           w,
                    const struct htp_tensor *           x,
                    const struct htp_tensor *           dst,
                    const struct htp_tensor *           up,
                    int                                 rows,
                    struct w8_job *                     j,
                    int *                               mc,
                    int *                               nc) {
    // These fields occupy former wire padding. Reject unknown encodings.
    if (kp->w8a8_group_tiles != 8 && kp->w8a8_group_tiles != 16 && kp->w8a8_group_tiles != 32 &&
        kp->w8a8_group_tiles != 64) {
        return false;
    }
    if (kp->w8a8_fwht > 1 || rows < 64 || !ctx->hmx_queue || !kp->n_hvx || !w || !dst || x->data > UINTPTR_MAX ||
        dst->data > UINTPTR_MAX || !htp_tensor_is_tiled(w) || !x->ne[1] || w->ne[0] != x->ne[0] || w->ne[0] < 64 ||
        w->ne[0] > 8192 || w->ne[0] % 64 || !w->ne[1] || w->ne[1] % 64 || dst->ne[0] != w->ne[1] ||
        dst->type != HTP_TYPE_F32 || (x->type != HTP_TYPE_F32 && x->type != HTP_TYPE_F16) ||
        (x->data | x->nb[1] | x->nb[2] | dst->data | dst->nb[1] | dst->nb[2]) % 128 ||
        !hex_is_aligned(ctx->vtcm_base, 2048)) {
        return false;
    }
    if (up && (x->type != HTP_TYPE_F32 || up->type != HTP_TYPE_F32 || up->data > UINTPTR_MAX || up->ne[0] != x->ne[0] ||
               up->ne[1] != x->ne[1] || up->ne[2] != x->ne[2] || (up->data | up->nb[1] | up->nb[2]) % 128)) {
        return false;
    }
    switch (w->type) {
        case HTP_TYPE_Q4_0:
        case HTP_TYPE_Q8_0:
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_IQ2_NL_G16:
        case HTP_TYPE_IQ3_NL_G16:
        case HTP_TYPE_IQ5_NL_G16:
            break;
        default:
            return false;
    }
    const int k = w->ne[0], tk = htp_tensor_get_tile_k(w->type);
    if (w->nb[1] != k / tk * htp_tensor_get_tile_size(w->type) / 32) {
        return false;
    }
    const int group = kp->w8a8_group_tiles * 32, ng = (k + group - 1) / group;
    const int raw_stride = k / tk * htp_tensor_get_tile_padded_size(w->type);
    *mc                  = MIN(1024, hex_align_up(rows, 64));
    *nc                  = MIN(k <= 1024 ? 1024 : 512, w->ne[1]);
    for (;;) {
        const int m = *mc, n = *nc;
        size_t    used = 0;
// Use offsets until we know the entire allocation fits.
#define W8_REGION(name, bytes) \
    const size_t name = used;  \
    used += hex_align_up((bytes), 2048)
        W8_REGION(a, m * k);
        W8_REGION(da, m * ng * 4);
        W8_REGION(wt, n * k);
        W8_REGION(out, m * n * ng * 2);
        W8_REGION(bias, n * ng * 16);
        W8_REGION(dw, n * ng * 4);
        const size_t slot_bytes = used - wt;
        if (n < w->ne[1]) {
            used += slot_bytes;
        }
        W8_REGION(raw, n / 32 * raw_stride);
        W8_REGION(scratch, kp->n_hvx * 16 * k);
#undef W8_REGION
        if (used <= ctx->vtcm_size) {
            uint8_t * b = ctx->vtcm_base;
            *j          = (struct w8_job) { .act        = x,
                                            .up         = up,
                                            .dst        = dst,
                                            .a          = b + a,
                                            .w          = b + wt,
                                            .out        = b + out,
                                            .bias       = b + bias,
                                            .da         = (float *) (b + da),
                                            .dw         = (float *) (b + dw),
                                            .raw        = b + raw,
                                            .scratch    = (float *) (b + scratch),
                                            .slot_bytes = slot_bytes,
                                            .k          = k,
                                            .group      = group,
                                            .ng         = ng,
                                            .type       = w->type,
                                            .fwht       = kp->w8a8_fwht };
            return true;
        }
        if (n == 64 && m == 64) {
            return false;
        }
        if (n >= m) {
            *nc -= 64;
        } else {
            *mc -= 64;
        }
    }
}

static bool w8_run(struct htp_context *            ctx,
                   struct w8_job *                 j,
                   int                             mc,
                   int                             nc,
                   int                             start,
                   int                             rows,
                   const struct mmid_row_mapping * map,
                   dma_addr_t                      weight,
                   int                             threads,
                   bool                            reuse_act) {
    const int   tk   = htp_tensor_get_tile_k(j->type);
    const int   size = htp_tensor_get_tile_size(j->type), stride = htp_tensor_get_tile_padded_size(j->type);
    const int   n   = j->dst->ne[0];
    dma_queue * dma = ctx->dma[0];
    if (!weight || !dma_queue_empty(dma)) {
        return false;
    }
    j->map = map;
    for (int r = 0; r < rows; r += mc) {
        j->mr                 = start + r;
        j->rows               = MIN(mc, rows - r);
        // A single N chunk stays resident across M chunks.
        const bool resident_w = r > 0 && nc == n;
        if (!resident_w &&
            !dma_queue_push(dma, dma_make_data(j->raw, weight), stride, size, size, (nc / 32) * (j->k / tk))) {
            return false;
        }
        if (!reuse_act) {
            work_queue_run(ctx->hvx_queue, w8_activation, j, threads);
        }
        // The single compressed buffer can be refilled immediately after
        // unpack. Alternate expanded slots so unpack and scatter can overlap
        // the preceding and following HMX jobs respectively.
        struct w8_job slots[2] = { *j, *j };
        if (nc < n) {
            slots[1].w += j->slot_bytes;
            slots[1].out += j->slot_bytes;
            slots[1].bias += j->slot_bytes;
            slots[1].dw += j->slot_bytes / sizeof(float);
        }
        struct w8_job * pending = NULL;
        unsigned        slot    = 0;
        for (int c = 0; c < n; c += nc, slot ^= 1) {
            struct w8_job * cur = &slots[slot];
            cur->nc             = c;
            cur->cols           = MIN(nc, n - c);
            if (!resident_w) {
                dma_queue_pop(dma);
                work_queue_run(ctx->hvx_queue, w8_weight, cur, threads);
            }
            if (pending) {
                hmx_queue_pop(ctx->hmx_queue);
            }
            if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w8_dot, cur))) {
                return false;
            }
            int next = c + nc;
            if (next < n &&
                !dma_queue_push(dma, dma_make_data(j->raw, weight + (size_t) (next / 32) * (j->k / tk) * size), stride,
                                size, size, (MIN(nc, n - next) / 32) * (j->k / tk))) {
                hmx_queue_pop(ctx->hmx_queue);
                return false;
            }
            if (pending) {
                work_queue_run(ctx->hvx_queue, w8_store, pending, threads);
            }
            pending = cur;
        }
        hmx_queue_pop(ctx->hmx_queue);
        work_queue_run(ctx->hvx_queue, w8_store, pending, threads);
    }
    return true;
}

// All projections share K and the same leading activation and scale regions.
// Validate every projection before submitting any work to avoid partial fallback.
static bool w8_projection_set(const struct htp_ops_context *      octx,
                              const struct htp_mm_context *       mm,
                              const struct htp_mm_kernel_params * kp,
                              const struct htp_tensor *           x,
                              unsigned                            count,
                              int                                 start,
                              int                                 rows,
                              int                                 expert,
                              bool                                dry_run) {
    bool resident = false;
    for (unsigned p = 0; p < count; ++p) {
        const struct htp_tensor * w = htp_mm_nx_weight_tensor(octx, mm, p);
        struct w8_job             j;
        int                       mc, nc;
        if (!w8_plan(octx->ctx, kp, w, x, octx->dsts[p], mm ? mm->act_up : NULL, rows, &j, &mc, &nc)) {
            return false;
        }
        if (dry_run) {
            continue;
        }
        const struct mmid_row_mapping * map  = mm ? mm->matrix_rows + expert * mm->mapping_stride : NULL;
        dma_addr_t                      addr = mm ? htp_mm_expert_base(mm, p, w, expert, w->nb[2]) : w->data;
        if (!w8_run(octx->ctx, &j, mc, nc, start, rows, map, addr, kp->n_hvx, resident && rows <= mc)) {
            return false;
        }
        resident = rows <= mc;
    }
    return true;
}
