#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-norm.h"
#include "hvx-copy.h"
#include "hvx-quant.h"
#include "hvx-turboquant.h"
#include "hvx-hadamard.h"
#include "hex-fastdiv.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "rope-ops.h"

// Redefined the rope type constants as we can't include ggml.h
#define HTP_ROPE_TYPE_NORMAL 0
#define HTP_ROPE_TYPE_NEOX   2
#define HTP_ROPE_TYPE_MROPE  8
#define HTP_ROPE_TYPE_VISION 24
#define HTP_ROPE_TYPE_IMROPE 40

#define htp_rope_preamble              \
    const uint32_t ne00 = src0->ne[0]; \
    const uint32_t ne01 = src0->ne[1]; \
    const uint32_t ne02 = src0->ne[2]; \
    const uint32_t ne03 = src0->ne[3]; \
                                       \
    const uint32_t ne0 = dst->ne[0];   \
    const uint32_t ne1 = dst->ne[1];   \
    const uint32_t ne2 = dst->ne[2];   \
    const uint32_t ne3 = dst->ne[3];   \
                                       \
    const uint32_t nb00 = src0->nb[0]; \
    const uint32_t nb01 = src0->nb[1]; \
    const uint32_t nb02 = src0->nb[2]; \
    const uint32_t nb03 = src0->nb[3]; \
                                       \
    const uint32_t nb0 = dst->nb[0];   \
    const uint32_t nb1 = dst->nb[1];   \
    const uint32_t nb2 = dst->nb[2];   \
    const uint32_t nb3 = dst->nb[3];

struct htp_rope_context {
    int32_t n_dims;
    int32_t n_offs;
    int32_t mode;
    int32_t n_ctx_orig;
    int32_t sections[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    float theta_scale;
    float theta_scale_32;
    float theta_powers[32];
    float vis_theta_powers[128] __attribute__((aligned(128)));
    float corr_dims[2];
    bool  vis_fast_ok;

    uint32_t src0_nrows_per_hvx;

    struct htp_ops_context * octx;

    uint8_t * vtcm_base;
    size_t    spad_per_hvx;
    size_t    theta_cache_offset;

    size_t src0_row_size;
    size_t src0_row_stride;
    size_t dst_row_size;
    size_t dst_row_stride;
    size_t src0_row_size_aligned;
    uint32_t src0_nrows;
    uint32_t row_start;
    uint32_t nrows;

    struct fastdiv_values div_ne2_ne1;
    struct fastdiv_values div_ne1;

    const float * freq_factors;

    // Fused RMS_NORM_MUL prologue (NULL when unfused)
    const float * rms_weight;
    float         rms_eps;
    float         rms_scale;

    // Fused post-scale epilogue: x[d, h, t] *= post_scale[d, h] (NULL when unfused)
    const float * post_scale;
    // Fused in-place block FWHT epilogue (0 when unfused)
    uint32_t      hadamard_n;

    // Fused SET_ROWS epilogue (NULL when unfused)
    const struct htp_tensor * row_idx;
    size_t                    sr_src0_slot_bytes;
    size_t                    sr_head_dst_bytes;
    size_t                    sr_dst_row_bytes;
    size_t                    sr_dst_slot_bytes;
    uint32_t                  sr_toks_per_hvx;

    // Token-blocked F32 / fused PERMUTE(0,2,1,3)+F16 fields
    uint32_t                  tb_tok_block;
    uint32_t                  tb_toks_per_hvx;
    size_t                    tb_tok_src_bytes;
    size_t                    tb_src_slot_bytes;
    size_t                    tb_dst_head_bytes;
    size_t                    tb_dst_slot_bytes;
};

static const float __attribute__((aligned(128))) mrope_k_ramp[32] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
};

static inline float rope_yarn_mscale(float freq_scale, float ext_factor, float mscale) {
    return (ext_factor != 0.0f) ? (mscale * (1.0f + 0.1f * logf(1.0f / freq_scale))) : mscale;
}

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);

    return (1 - MIN(1, MAX(0, y)));
}

// Compute one (cos, sin) pair into cache[i0], cache[i0+1] applying YaRN scaling.
// mscale_final must already include the YaRN magnitude factor when ext_factor != 0.
static inline void rope_yarn_one_mscale(float theta, float freq_scale, float * corr_dims,
                                        uint32_t i0, float ext_factor, float mscale_final,
                                        float * cache) {
    float theta_extrap = theta;

    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta_final  = theta_interp;

    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta_final    = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
    }

    const uint32_t b = i0 / 64;
    const uint32_t k = (i0 % 64) / 2;
    cache[b * 64 + k]      = cosf(theta_final) * mscale_final;
    cache[b * 64 + 32 + k] = sinf(theta_final) * mscale_final;
}

static inline void rope_yarn_one(float theta, float freq_scale, float * corr_dims,
                                 uint32_t i0, float ext_factor, float mscale,
                                 float * cache) {
    const float mscale_final = rope_yarn_mscale(freq_scale, ext_factor, mscale);
    rope_yarn_one_mscale(theta, freq_scale, corr_dims, i0, ext_factor, mscale_final, cache);
}

// Apply YaRN per-pair frequency interpolation/extrapolation ramp to 32 thetas.
// Kept noinline so rope_cache_init and mrope_cache_init_ex stay within stack/spill budgets.
static __attribute__((noinline)) HVX_Vector rope_yarn_scale_hvx_32(HVX_Vector v_theta,
                                                                   float k0_minus_low,
                                                                   float inv_span,
                                                                   float freq_scale,
                                                                   float scale_diff) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = hvx_vec_splat_f32(1.0f);

    HVX_Vector v_y = hvx_vec_add_f32_f32(hvx_vec_splat_f32(k0_minus_low), hvx_vmemu(mrope_k_ramp));
    v_y            = hvx_vec_mul_f32_f32(v_y, hvx_vec_splat_f32(inv_span));
    v_y            = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_y, v_zero), v_one);

    HVX_Vector v_ramp      = hvx_vec_sub_f32_f32(v_one, v_y);
    HVX_Vector v_eff_scale = hvx_vec_add_f32_f32(hvx_vec_splat_f32(freq_scale),
                                                 hvx_vec_mul_f32_f32(v_ramp, hvx_vec_splat_f32(scale_diff)));
    return hvx_vec_mul_f32_f32(v_theta, v_eff_scale);
}

// 32 thetas -> 32 deinterleaved pairs [cos[32] | sin[32]] at cache[i0].
// Kept noinline with scalar freq_scale/mscale so rope_cache_init and mrope_cache_init do not
// duplicate hvx_vec_sincos_f32 or blow past allocframe 0xf80.
static __attribute__((noinline)) void rope_cache_hvx_32(float * cache, uint32_t i0,
                                                        HVX_Vector v_theta,
                                                        const float * freq_factors,
                                                        float freq_scale,
                                                        float mscale) {
    if (freq_factors) {
        HVX_Vector v_ff = hvx_vmemu(freq_factors + i0 / 2);
        v_theta = hvx_vec_mul_f32_f32(v_theta, hvx_vec_inverse_f32(v_ff));
    }

    const HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
    const HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);
    HVX_Vector v_theta_final = hvx_vec_mul_f32_f32(v_theta, v_freq_scale);
    HVX_Vector vcos;
    HVX_Vector vsin;
    hvx_vec_sincos_f32(v_theta_final, &vcos, &vsin);
    vcos = hvx_vec_mul_f32_f32(vcos, v_mscale);
    vsin = hvx_vec_mul_f32_f32(vsin, v_mscale);

    if (((uintptr_t) (cache + i0)) % 128 == 0) {
        hvx_vmem(cache + i0 + 0)  = vcos;
        hvx_vmem(cache + i0 + 32) = vsin;
    } else {
        hvx_vec_store_u(cache + i0 + 0,  32 * sizeof(float), vcos);
        hvx_vec_store_u(cache + i0 + 32, 32 * sizeof(float), vsin);
    }
}

static __attribute__((noinline)) void rope_cache_init(const float    theta_base,
                            const float    freq_scale,
                            const float *  freq_factors,
                            float *        corr_dims,
                            const uint32_t n_cache,
                            const float    ext_factor,
                            const float    mscale,
                            float *        cache,
                            const float    theta_scale,
                            const float *  theta_powers,
                            const float    theta_scale_32) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    // Process 32 pairs (64 elements) per iteration via HVX for both standard and YaRN scaling.
    const bool  use_yarn   = (ext_factor != 0.0f);
    const float mscale_eff = rope_yarn_mscale(freq_scale, ext_factor, mscale);
    const float hvx_fscale = use_yarn ? 1.0f : freq_scale;
    const float yarn_low   = use_yarn ? corr_dims[0] : 0.0f;
    const float yarn_inv   = use_yarn ? (1.0f / MAX(0.001f, corr_dims[1] - yarn_low)) : 0.0f;
    const float yarn_diff  = use_yarn ? ((1.0f - freq_scale) * ext_factor) : 0.0f;

    const uint32_t n_blocks = n_cache / 64;
    float theta_block = theta_base;

    for (uint32_t b = 0; b < n_blocks; b++) {
        uint32_t i0 = b * 64;
        HVX_Vector v_theta = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(theta_block), hvx_vmemu(theta_powers));
        if (use_yarn) {
            v_theta = rope_yarn_scale_hvx_32(v_theta, (float) (b * 32) - yarn_low, yarn_inv, freq_scale, yarn_diff);
        }
        rope_cache_hvx_32(cache, i0, v_theta, freq_factors, hvx_fscale, mscale_eff);
        theta_block *= theta_scale_32;
    }

    // Leftovers: vectorize via HVX sincos when freq_factors is absent (theta_cache is 256B-aligned).
    const uint32_t rem = n_cache - n_blocks * 64;
    if (rem > 0) {
        if (!freq_factors) {
            HVX_Vector v_theta = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(theta_block), hvx_vmemu(theta_powers));
            if (use_yarn) {
                v_theta = rope_yarn_scale_hvx_32(v_theta, (float) (n_blocks * 32) - yarn_low, yarn_inv, freq_scale, yarn_diff);
            }
            rope_cache_hvx_32(cache, n_blocks * 64, v_theta, NULL, hvx_fscale, mscale_eff);
        } else {
            float theta = theta_block;
            for (uint32_t i0 = n_blocks * 64; i0 < n_cache; i0 += 2) {
                const float ff = freq_factors[i0 / 2];
                rope_yarn_one_mscale(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale_eff, cache);
                theta *= theta_scale;
            }
        }
    }
}

static inline float mrope_pick_theta(float theta_t, float theta_h, float theta_w, float theta_e,
                                     int sector, const int32_t sections[4], int sec_w, int sec_e,
                                     bool is_imrope) {
    if (is_imrope) {
        if      (sector % 3 == 0 && sector < 3 * sections[0]) { return theta_t; }
        else if (sector % 3 == 1 && sector < 3 * sections[1]) { return theta_h; }
        else if (sector % 3 == 2 && sector < 3 * sections[2]) { return theta_w; }
        else                                                   { return theta_e; }
    }
    if      (sector < sections[0]) { return theta_t; }
    else if (sector < sec_w)       { return theta_h; }
    else if (sector < sec_e)       { return theta_w; }
    else                           { return theta_e; }
}

// lane j is 1 when (j % 3) == rem
static const float __attribute__((aligned(128))) mrope_mod3_eq0[32] = {
    1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0
};
static const float __attribute__((aligned(128))) mrope_mod3_eq1[32] = {
    0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1
};
static const float __attribute__((aligned(128))) mrope_mod3_eq2[32] = {
    0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0
};

static inline HVX_VectorPred mrope_mask_eq1(const float * m) {
    return Q6_Q_vcmp_gt_VsfVsf(hvx_vmemu(m), Q6_V_vzero());
}

// IMROPE without wrap: theta[k] = pos[k % 3] * scale^k
static __attribute__((noinline)) HVX_Vector mrope_thetas_imrope_mod3(float pos_t, float pos_h, float pos_w,
                                                                     uint32_t k0, const float * theta_powers, float scale_block) {
    const int r = (int) (k0 % 3);
    const float * mt = (r == 0) ? mrope_mod3_eq0 : (r == 1) ? mrope_mod3_eq2 : mrope_mod3_eq1;
    const float * mh = (r == 0) ? mrope_mod3_eq1 : (r == 1) ? mrope_mod3_eq0 : mrope_mod3_eq2;

    HVX_Vector v = hvx_vec_splat_f32(pos_w);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mh), hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mt), hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, hvx_vmemu(theta_powers));
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// Contiguous MROPE without wrap: theta[k] = pos[section(k)] * scale^k
static __attribute__((noinline)) HVX_Vector mrope_thetas_contig(float pos_t, float pos_h, float pos_w, float pos_e,
                                                                uint32_t k0, int s0, int sec_w, int sec_e,
                                                                const float * theta_powers, float scale_block) {
    HVX_Vector v_k = hvx_vec_add_f32_f32(hvx_vec_splat_f32((float) k0), hvx_vmemu(mrope_k_ramp));
    HVX_VectorPred lt_s0 = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) s0), v_k);
    HVX_VectorPred lt_sw = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_w), v_k);
    HVX_VectorPred lt_se = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_e), v_k);

    HVX_Vector v = hvx_vec_splat_f32(pos_e);
    v = Q6_V_vmux_QVV(lt_se, hvx_vec_splat_f32(pos_w), v);
    v = Q6_V_vmux_QVV(lt_sw, hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(lt_s0, hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, hvx_vmemu(theta_powers));
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// pos_t/h/w/e: the four position ids for this sequence step (t=time, h=height, w=width, e=extra).
// sections[4]: number of head dims assigned to each position component.
// Backward-compatible 17-arg wrapper (used by standalone simulator harnesses).
static __attribute__((noinline)) void mrope_cache_init_ex(const float    pos_t,
                             const float    pos_h,
                             const float    pos_w,
                             const float    pos_e,
                             const int32_t  sections[4],
                             const bool     is_imrope,
                             const bool     indep_sects,
                             const float    freq_scale,
                             const float *  freq_factors,
                             float *        corr_dims,
                             const uint32_t n_cache,
                             const float    ext_factor,
                             const float    mscale,
                             float *        cache,
                             const float    theta_scale,
                             const float *  theta_powers,
                             const float    theta_scale_32,
                             const float *  vis_theta_powers) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[0] + sections[1];
    const int sec_e     = sec_w + sections[2];
    const uint32_t n_pairs = n_cache / 2;

    const bool no_wrap = (sect_dims > 0) && (n_pairs <= (uint32_t) sect_dims);
    const bool imrope_mod3 = is_imrope && !indep_sects && no_wrap
        && sections[0] > 0 && sections[1] > 0 && sections[2] > 0
        && n_pairs <= (uint32_t) (3 * sections[0])
        && n_pairs <= (uint32_t) (3 * sections[1])
        && n_pairs <= (uint32_t) (3 * sections[2]);
    const bool contig = !is_imrope && !indep_sects && no_wrap;
    const bool vision_fast = !is_imrope && indep_sects && no_wrap && (vis_theta_powers != NULL);

    const bool  use_yarn   = (ext_factor != 0.0f);
    const float mscale_eff = rope_yarn_mscale(freq_scale, ext_factor, mscale);
    const float hvx_fscale = use_yarn ? 1.0f : freq_scale;
    const float yarn_low   = use_yarn ? corr_dims[0] : 0.0f;
    const float yarn_inv   = use_yarn ? (1.0f / MAX(0.001f, corr_dims[1] - yarn_low)) : 0.0f;
    const float yarn_diff  = use_yarn ? ((1.0f - freq_scale) * ext_factor) : 0.0f;

    if (imrope_mod3 || contig || vision_fast) {
        float scale_block = 1.0f;
        const uint32_t n_blocks = n_cache / 64;

        for (uint32_t b = 0; b < n_blocks; b++) {
            const uint32_t i0 = b * 64;
            const uint32_t k0 = b * 32;
            HVX_Vector v_theta;
            if (vision_fast) {
                v_theta = mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                              vis_theta_powers + k0, 1.0f);
            } else if (imrope_mod3) {
                v_theta = mrope_thetas_imrope_mod3(pos_t, pos_h, pos_w, k0, theta_powers, scale_block);
            } else {
                v_theta = mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                              theta_powers, scale_block);
            }
            if (use_yarn) {
                v_theta = rope_yarn_scale_hvx_32(v_theta, (float) k0 - yarn_low, yarn_inv, freq_scale, yarn_diff);
            }
            rope_cache_hvx_32(cache, i0, v_theta, freq_factors, hvx_fscale, mscale_eff);
            scale_block *= theta_scale_32;
        }

        const uint32_t k0 = n_blocks * 32;
        if (k0 < n_pairs) {
            if (!freq_factors) {
                HVX_Vector v_theta;
                if (vision_fast) {
                    v_theta = mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                                  vis_theta_powers + k0, 1.0f);
                } else if (imrope_mod3) {
                    v_theta = mrope_thetas_imrope_mod3(pos_t, pos_h, pos_w, k0, theta_powers, scale_block);
                } else {
                    v_theta = mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                                  theta_powers, scale_block);
                }
                if (use_yarn) {
                    v_theta = rope_yarn_scale_hvx_32(v_theta, (float) k0 - yarn_low, yarn_inv, freq_scale, yarn_diff);
                }
                rope_cache_hvx_32(cache, n_blocks * 64, v_theta, NULL, hvx_fscale, mscale_eff);
            } else {
                float theta_k = scale_block;
                for (uint32_t k = k0; k < n_pairs; k++) {
                    const uint32_t i0 = 2 * k;
                    const float pos = mrope_pick_theta(pos_t, pos_h, pos_w, pos_e,
                                                       (int) k, sections, sec_w, sec_e, is_imrope);
                    const float ff = freq_factors[k];
                    const float sc = vision_fast ? vis_theta_powers[k] : theta_k;
                    rope_yarn_one_mscale(pos * sc / ff, freq_scale, corr_dims, i0, ext_factor, mscale_eff, cache);
                    theta_k *= theta_scale;
                }
            }
        }
        return;
    }

    float theta_t = pos_t;
    float theta_h = pos_h;
    float theta_w = pos_w;
    float theta_e = pos_e;

    float __attribute__((aligned(128))) thetas[32];
    uint32_t n_thetas = 0;
    uint32_t block_i0 = 0;

    for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;

        if (indep_sects) {
            // Reset theta when crossing into a new section.
            if      (sector == 0)           { theta_t = pos_t; }
            else if (sector == sections[0]) { theta_h = pos_h; }
            else if (sector == sec_w)       { theta_w = pos_w; }
            else if (sector == sec_e)       { theta_e = pos_e; }
        }

        const float theta = mrope_pick_theta(theta_t, theta_h, theta_w, theta_e,
                                             sector, sections, sec_w, sec_e, is_imrope);

        if (n_thetas == 0) {
            block_i0 = i0;
        }
        thetas[n_thetas++] = theta;
        if (n_thetas == 32) {
            HVX_Vector v_theta = hvx_vmemu(thetas);
            if (use_yarn) {
                v_theta = rope_yarn_scale_hvx_32(v_theta, (float) (block_i0 / 2) - yarn_low, yarn_inv, freq_scale, yarn_diff);
            }
            rope_cache_hvx_32(cache, block_i0, v_theta, freq_factors, hvx_fscale, mscale_eff);
            n_thetas = 0;
        }

        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }

    for (uint32_t k = 0; k < n_thetas; k++) {
        const uint32_t i0 = block_i0 + 2 * k;
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        rope_yarn_one_mscale(thetas[k] / ff, freq_scale, corr_dims, i0, ext_factor, mscale_eff, cache);
    }
}

static __attribute__((noinline)) void mrope_cache_init(const float    pos_t,
                             const float    pos_h,
                             const float    pos_w,
                             const float    pos_e,
                             const int32_t  sections[4],
                             const bool     is_imrope,
                             const bool     indep_sects,
                             const float    freq_scale,
                             const float *  freq_factors,
                             float *        corr_dims,
                             const uint32_t n_cache,
                             const float    ext_factor,
                             const float    mscale,
                             float *        cache,
                             const float    theta_scale,
                             const float *  theta_powers,
                             const float    theta_scale_32) {
    mrope_cache_init_ex(pos_t, pos_h, pos_w, pos_e, sections, is_imrope, indep_sects,
                        freq_scale, freq_factors, corr_dims, n_cache, ext_factor, mscale,
                        cache, theta_scale, theta_powers, theta_scale_32, NULL);
}

#define M_PI 3.1415926535897932384626433

static void rope_corr_dims(int     n_dims,
                           int     n_ctx_orig,
                           float   freq_base,
                           float   beta_fast,
                           float   beta_slow,
                           float * dims) {
    float start = floorf(n_dims * logf(n_ctx_orig / (beta_fast * 2 * (float) M_PI)) / (2 * logf(freq_base)));
    float end   = ceilf(n_dims * logf(n_ctx_orig / (beta_slow * 2 * (float) M_PI)) / (2 * logf(freq_base)));
    dims[0]     = MAX(0, start);
    dims[1]     = MIN(n_dims - 1, end);
}

static inline void hvx_rope_neox_mul(HVX_Vector v0, HVX_Vector v1, HVX_Vector vcos, HVX_Vector vsin,
                                     HVX_Vector * o0, HVX_Vector * o1) {
    HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(v0, vcos);
    HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(v0, vsin);
    HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(v1, vcos);
    HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(v1, vsin);
    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c));
}

// theta_cache full 32-pair blocks are deinterleaved [cos | sin].
// Note: dst and src0 may alias (in-place rotation), so neither is restrict-qualified.
static inline void hvx_rope_neox_f32_aa(float * dst, const float * src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he = ne / 2;
    const uint32_t nvec = he / 32;
    const uint32_t nloe = he % 32;

    if (nloe == 0) {
        const HVX_Vector * vs = (const HVX_Vector *) src0;
        const HVX_Vector * vt = (const HVX_Vector *) theta_cache;
        HVX_Vector * vd = (HVX_Vector *) dst;
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector o0, o1;
            hvx_rope_neox_mul(vs[i], vs[nvec + i], vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);
            vd[i] = o0;
            vd[nvec + i] = o1;
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector o0, o1;
        hvx_rope_neox_mul(((const HVX_Vector *) src0)[i],
                          hvx_vmemu(src0 + he + i * 32),
                          ((const HVX_Vector *) theta_cache)[i * 2 + 0],
                          ((const HVX_Vector *) theta_cache)[i * 2 + 1],
                          &o0, &o1);
        ((HVX_Vector *) dst)[i] = o0;
        hvx_vmemu(dst + he + i * 32) = o1;
    }

    HVX_Vector v0 = hvx_vmemu(src0 + nvec * 32);
    HVX_Vector v1 = hvx_vmemu(src0 + he + nvec * 32);
    HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
    HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);
    HVX_Vector o0, o1;
    hvx_rope_neox_mul(v0, v1, vcos, vsin, &o0, &o1);
    hvx_vec_store_u(dst + nvec * 32, nloe * sizeof(float), o0);
    hvx_vec_store_u(dst + he + nvec * 32, nloe * sizeof(float), o1);
}

// Note: dst and src0 may alias (in-place rotation), so neither is restrict-qualified.
static inline void hvx_rope_f32_aa(float * dst, const float * src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[i * 2 + 0];
        HVX_Vector v1 = ((const HVX_Vector *) src0)[i * 2 + 1];

        HVX_Vector vcos = ((const HVX_Vector *) theta_cache)[i * 2 + 0];
        HVX_Vector vsin = ((const HVX_Vector *) theta_cache)[i * 2 + 1];

        HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

        HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
        HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
        HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
        HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

        HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

        HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

        ((HVX_Vector *) dst)[i * 2 + 0] = Q6_V_lo_W(vstore);
        ((HVX_Vector *) dst)[i * 2 + 1] = Q6_V_hi_W(vstore);
    }

    if (nloe > 0) {
        if (nloe <= 32) {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(float), Q6_V_lo_W(vstore));
        } else {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector v1 = hvx_vmemu(src0 + nvec * 64 + 32);

            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            ((HVX_Vector *) dst)[nvec * 2 + 0] = Q6_V_lo_W(vstore);
            hvx_vec_store_u(dst + nvec * 64 + 32, (nloe - 32) * sizeof(float), Q6_V_hi_W(vstore));
        }
    }
}

static inline void hvx_rope_neox_f32_uu(float * dst, const float * src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he   = ne / 2;
    const uint32_t nvec = he / 32;
    const uint32_t nloe = he % 32;
    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector o0, o1;
        hvx_rope_neox_mul(hvx_vmemu(src0 + i * 32),
                          hvx_vmemu(src0 + he + i * 32),
                          vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);
        hvx_vmemu(dst + i * 32)      = o0;
        hvx_vmemu(dst + he + i * 32) = o1;
    }

    if (nloe > 0) {
        HVX_Vector o0, o1;
        hvx_rope_neox_mul(hvx_vmemu(src0 + nvec * 32),
                          hvx_vmemu(src0 + he + nvec * 32),
                          vt[nvec * 2 + 0], vt[nvec * 2 + 1], &o0, &o1);
        hvx_vec_store_u(dst + nvec * 32,      nloe * sizeof(float), o0);
        hvx_vec_store_u(dst + he + nvec * 32, nloe * sizeof(float), o1);
    }
}

static inline void hvx_rope_f32_uu(float * dst, const float * src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;
    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0   = hvx_vmemu(src0 + i * 64 + 0);
        HVX_Vector v1   = hvx_vmemu(src0 + i * 64 + 32);
        HVX_Vector vcos = vt[i * 2 + 0];
        HVX_Vector vsin = vt[i * 2 + 1];

        HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
        HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
        HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
        HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

        HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);
        HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

        hvx_vmemu(dst + i * 64 + 0)  = Q6_V_lo_W(vstore);
        hvx_vmemu(dst + i * 64 + 32) = Q6_V_hi_W(vstore);
    }

    if (nloe > 0) {
        HVX_Vector v0   = hvx_vmemu(src0 + nvec * 64);
        HVX_Vector v1   = (nloe > 32) ? hvx_vmemu(src0 + nvec * 64 + 32) : Q6_V_vzero();
        HVX_Vector vcos = vt[nvec * 2 + 0];
        HVX_Vector vsin = vt[nvec * 2 + 1];

        HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);
        HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
        HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
        HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
        HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

        HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);
        HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

        if (nloe <= 32) {
            hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(float), Q6_V_lo_W(vstore));
        } else {
            hvx_vmemu(dst + nvec * 64) = Q6_V_lo_W(vstore);
            hvx_vec_store_u(dst + nvec * 64 + 32, (nloe - 32) * sizeof(float), Q6_V_hi_W(vstore));
        }
    }
}

static void inline rope_basic_f32_inplace(struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_f32_aa(s + n_offs, s + n_offs, rctx->n_dims, theta_cache);
    }
}

static void inline rope_neox_f32_inplace(struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_neox_f32_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static __attribute__((noinline)) void rope_rms_norm_mul_f32_inplace(
        const struct htp_rope_context * rctx, uint8_t * src, uint32_t nr, uint32_t ne00) {
    hvx_fast_rms_norm_mul_f32_inplace_rows(
        src, (const uint8_t *) rctx->rms_weight, nr, rctx->src0_row_size_aligned,
        (int) ne00, rctx->rms_eps, rctx->rms_scale);
}

static __attribute__((noinline)) void rope_post_scale_f32_inplace(
        const float * restrict scale_base, uint8_t * buf,
        uint32_t cnr, uint32_t start_head, uint32_t ne00, size_t row_stride) {
    const uint32_t nvec = ne00 / VLEN_FP32;
    for (uint32_t i = 0; i < cnr; ++i) {
        HVX_Vector * v_row = (HVX_Vector *) (buf + (size_t) i * row_stride);
        const HVX_Vector * restrict v_sw = (const HVX_Vector *) (scale_base + (size_t) (start_head + i) * ne00);
        for (uint32_t v = 0; v < nvec; ++v) {
            v_row[v] = hvx_vec_mul_f32_f32(v_row[v], v_sw[v]);
        }
    }
}

static __attribute__((noinline)) void rope_set_rows_pack_f32(
        uint8_t * restrict dst, const uint8_t * restrict src,
        uint32_t ne00, uint32_t ne01, size_t src_stride, size_t head_dst_bytes) {
    if (src_stride == head_dst_bytes) {
        hvx_copy_f32_uu(dst, src, ne00 * ne01);
        return;
    }
    for (uint32_t h = 0; h < ne01; h++) {
        hvx_copy_f32_uu(dst + (size_t) h * head_dst_bytes, src + (size_t) h * src_stride, ne00);
    }
}

static __attribute__((noinline)) void rope_set_rows_convert_f16(
        uint8_t * restrict dst, const uint8_t * restrict src,
        uint32_t ne00, uint32_t ne01, size_t src_stride, size_t head_dst_bytes) {
    if (src_stride == (size_t) ne00 * sizeof(float)) {
        hvx_copy_f16_f32_uu(dst, src, ne00 * ne01);
        return;
    }
    for (uint32_t h = 0; h < ne01; h++) {
        hvx_copy_f16_f32_uu(dst + (size_t) h * head_dst_bytes, src + (size_t) h * src_stride, ne00);
    }
}

static __attribute__((noinline)) void rope_set_rows_quant_q8_0(
        uint8_t * restrict dst, const uint8_t * restrict src,
        uint32_t ne00, uint32_t ne01, size_t src_stride, size_t head_dst_bytes) {
    // The quantizer handles four Q8_0 blocks at a time. Flatten only full groups
    // so the per-head tail blocks keep their original rounding path.
    if (ne00 % (4 * QK8_0) == 0 && src_stride == (size_t) ne00 * sizeof(float)) {
        hvx_quantize_row_q8_0_f32(dst, (const float *) src, ne00 * ne01);
        return;
    }
    for (uint32_t h = 0; h < ne01; h++) {
        hvx_quantize_row_q8_0_f32(dst + (size_t) h * head_dst_bytes,
                                  (const float *) (src + (size_t) h * src_stride), ne00);
    }
}

static __attribute__((noinline)) void rope_set_rows_quant_q4_0(
        uint8_t * restrict dst, const uint8_t * restrict src,
        uint32_t ne00, uint32_t ne01, size_t src_stride, size_t head_dst_bytes) {
    for (uint32_t h = 0; h < ne01; h++) {
        hvx_quantize_row_q4_0_f32(dst + (size_t) h * head_dst_bytes,
                                  (const float *) (src + (size_t) h * src_stride), ne00);
    }
}

static __attribute__((noinline)) void rope_set_rows_quant_tq4_0(
        uint8_t * restrict dst, const uint8_t * restrict src,
        uint32_t ne00, uint32_t ne01, size_t src_stride, size_t head_dst_bytes) {
    for (uint32_t h = 0; h < ne01; h++) {
        hvx_quantize_row_tq4_0_f32(dst + (size_t) h * head_dst_bytes,
                                   (const float *) (src + (size_t) h * src_stride), ne00);
    }
}

static __attribute__((noinline)) void rope_set_rows_quant_tq3_0(
        uint8_t * restrict dst, const uint8_t * restrict src,
        uint32_t ne00, uint32_t ne01, size_t src_stride, size_t head_dst_bytes) {
    for (uint32_t h = 0; h < ne01; h++) {
        hvx_quantize_row_tq3_0_f32(dst + (size_t) h * head_dst_bytes,
                                   (const float *) (src + (size_t) h * src_stride), ne00);
    }
}

static void rope_job_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context * octx = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    htp_rope_preamble;

    const uint32_t src0_nrows = rctx->nrows;
    const uint32_t src0_nrows_per_hvx = rctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = rctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, rctx->row_start + src0_nrows);

    // no work for this thread
    if (src0_start_row >= src0_end_row) {
        return;
    }

    const int32_t mode    = rctx->mode;
    // MROPE, IMROPE and VISION use NEOX-style pairing for the rotation
    const bool    is_neox = (mode & HTP_ROPE_TYPE_NEOX) || (mode & HTP_ROPE_TYPE_MROPE);
    const bool    is_vision = (mode == HTP_ROPE_TYPE_VISION);

    // VTCM setup
    uint8_t * src0_spad_base = rctx->vtcm_base + (ith * rctx->spad_per_hvx);
    float *   theta_cache    = (float *) (src0_spad_base);
              src0_spad_base = src0_spad_base + rctx->theta_cache_offset;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;
    const int32_t * pos = (const int32_t *) (uintptr_t) src1->data;
    const float * freq_factors = rctx->freq_factors;

    const uint32_t i3_start = fastdiv(src0_start_row, &rctx->div_ne2_ne1);
    const uint32_t rem      = fastmodulo(src0_start_row, ne2 * ne1, &rctx->div_ne2_ne1);
    const uint32_t i2_start = fastdiv(rem, &rctx->div_ne1);
    const uint32_t i1_start = fastmodulo(rem, ne1, &rctx->div_ne1);

    uint32_t ir = src0_start_row;
    uint32_t prev_i2 = (uint32_t) -1;
    uint32_t cur_slot = 0;

    for (uint32_t i3 = i3_start; i3 < ne3; i3++) { // batch
        const uint32_t i2_init = (i3 == i3_start) ? i2_start : 0;
        for (uint32_t i2 = i2_init; i2 < ne2; i2++) { // seq-len
            const uint32_t i1_init = (i3 == i3_start && i2 == i2_start) ? i1_start : 0;
            for (uint32_t i1 = i1_init; i1 < ne1; ) { // attn-heads
                if (ir >= src0_end_row) goto done;

                // Rows in this block
                const uint32_t nrows = MIN(src0_end_row - ir, ne1 - i1);

                // Depth before prefetch
                const uint32_t dma_depth = dma_queue_depth(dma_q);

                // Prefetch up to 2 blocks
                const uint32_t p_nrows = MIN(nrows, 2 * HTP_ROPE_SPAD_BLOCK);
                for (uint32_t pr = 0; pr < p_nrows; pr += HTP_ROPE_SPAD_BLOCK) {
                    const uint32_t pnr = MIN(nrows - pr, HTP_ROPE_SPAD_BLOCK);
                    const uint32_t slot = (cur_slot + pr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                    uint8_t * spad_slot = rope_spad_slot(src0_spad_base, slot, rctx->src0_row_size_aligned);
                    const dma_addr_t src0_data = src0->data + i3 * nb03 + i2 * nb02 + (i1 + pr) * nb01;

                    // Dummy DMA transaction for sequencing (interleaving wr, rd, wr, rd, ...)
                    dma_queue_push(dma_q, dma_make_data(dst->data, spad_slot), 0, 0, 0, 0);

                    dma_queue_push(dma_q, dma_make_data(spad_slot, src0_data),
                        rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                }

                // Update theta cache
                if (i2 != prev_i2) {
                    prev_i2 = i2;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                    // VISION rotates the full row; other modes only rotate n_dims.
                    const uint32_t n_cache = is_vision ? ne0 : (uint32_t) rctx->n_dims;
                    const bool is_mrope = (rctx->mode & HTP_ROPE_TYPE_MROPE) != 0;
                    if (is_mrope) {
                        // src1 holds four position arrays stacked along ne0:
                        // pos[i2], pos[i2+ne2], pos[i2+ne2*2], pos[i2+ne2*3]
                        const bool is_imrope = (rctx->mode == HTP_ROPE_TYPE_IMROPE);
                        mrope_cache_init_ex(
                            (float) pos[i2],
                            (float) pos[i2 + ne2],
                            (float) pos[i2 + ne2 * 2],
                            (float) pos[i2 + ne2 * 3],
                            rctx->sections, is_imrope, is_vision,
                            rctx->freq_scale, freq_factors, rctx->corr_dims,
                            n_cache, rctx->ext_factor, rctx->attn_factor,
                            theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32,
                            rctx->vis_fast_ok ? rctx->vis_theta_powers : NULL);
                    } else {
                       rope_cache_init(pos[i2], rctx->freq_scale, freq_factors, rctx->corr_dims,
                                        n_cache, rctx->ext_factor, rctx->attn_factor,
                                        theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                }

                // Skip output DMA transactions from prev block (if any)
                for (uint32_t d = 0; d < dma_depth; d++) { dma_queue_pop_nowait(dma_q); }

                // Compute loop
                const uint32_t ne = is_vision ? ne0 : rctx->n_dims;
                const uint32_t base_i1 = i1;
                const uint32_t base_ir = ir;

                for (uint32_t cnr = 0, cr = 0; cr < nrows; cr += cnr) {
                    cnr = MIN(nrows - cr, HTP_ROPE_SPAD_BLOCK);
                    const uint32_t slot = (cur_slot + cr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                    const uint32_t cur_ir   = base_ir + cr;
                    const uint32_t cur_i1   = base_i1 + cr;

                    dma_queue_pop(dma_q);
                    uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);
                    if (rctx->rms_weight) {
                        rope_rms_norm_mul_f32_inplace(rctx, cur_spad, cnr, ne00);
                    }
                    if (is_neox || is_vision) {
                        rope_neox_f32_inplace(rctx, cur_spad, cnr, ne, theta_cache);
                    } else {
                        rope_basic_f32_inplace(rctx, cur_spad, cnr, theta_cache);
                    }
                    if (rctx->post_scale) {
                        rope_post_scale_f32_inplace(rctx->post_scale, cur_spad, cnr, cur_i1, ne00, rctx->src0_row_size_aligned);
                    }
                    if (rctx->hadamard_n) {
                        for (uint32_t i = 0; i < cnr; ++i) {
                            hvx_fwht_blocks_f32_inplace(cur_spad + (size_t) i * rctx->src0_row_size_aligned, ne00, rctx->hadamard_n);
                        }
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);

                    const dma_addr_t dst_data = dst->data + i3 * nb3 + i2 * nb2 + cur_i1 * nb1;
                    dma_queue_push(dma_q, dma_make_data(dst_data, cur_spad),
                        rctx->dst_row_stride, rctx->src0_row_size_aligned, rctx->dst_row_size, cnr);

                    // Prefetch 2 blocks ahead into the slot just freed
                    if ((cr + 2 * HTP_ROPE_SPAD_BLOCK) < nrows) {
                        const uint32_t p_cr   = cr + 2 * HTP_ROPE_SPAD_BLOCK;
                        const uint32_t pnr    = MIN(nrows - p_cr, HTP_ROPE_SPAD_BLOCK);
                        const uint32_t p_slot = (cur_slot + p_cr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                        uint8_t * p_spad      = rope_spad_slot(src0_spad_base, p_slot, rctx->src0_row_size_aligned);
                        const dma_addr_t p_src0_data = src0->data + i3 * nb03 + i2 * nb02 + (base_i1 + p_cr) * nb01;

                        dma_queue_push(dma_q, dma_make_data(p_spad, p_src0_data),
                            rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                    }
                }

                const uint32_t n_chunks = (nrows + HTP_ROPE_SPAD_BLOCK - 1) / HTP_ROPE_SPAD_BLOCK;
                cur_slot = (cur_slot + n_chunks) % HTP_ROPE_SPAD_NSLOTS;

                ir += nrows;
                i1 += nrows;
            }
        }
    }

done:
    dma_queue_flush(dma_q);

    FARF(HIGH, "rope-f32: %d/%d: (%u:%u)\n", ith, nth, src0_start_row, src0_end_row);
}

// Fused [RMS_NORM_MUL +] ROPE + SET_ROWS(K -> KV cache) worker.
// Sharded across tokens (i2 in [0, ne02)): each HVX thread owns whole tokens so
// every token computes theta_cache once, rotates all ne01 heads in VTCM, converts
// or Q8_0-quantizes all heads contiguously into dst_spad, and issues a single DMA
// writeback with zero cross-thread sub-row aliasing.
static void rope_set_rows_job_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context  * octx = rctx->octx;

    const struct htp_tensor * src0    = octx->src[0];
    const struct htp_tensor * src1    = octx->src[1];
    const struct htp_tensor * row_idx = rctx->row_idx;
    const struct htp_tensor * dst     = octx->dst;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t nb02 = src0->nb[2];
    const uint32_t ne1  = dst->ne[1];
    const uint32_t nb1  = dst->nb[1];

    const uint32_t tok_start = rctx->sr_toks_per_hvx * ith;
    if (tok_start >= ne02) {
        return;
    }
    const uint32_t tok_end = MIN(tok_start + rctx->sr_toks_per_hvx, ne02);
    const uint32_t ntok    = tok_end - tok_start;

    const int32_t mode      = rctx->mode;
    const bool    is_neox   = (mode & HTP_ROPE_TYPE_NEOX) || (mode & HTP_ROPE_TYPE_MROPE);
    const bool    is_vision = (mode == HTP_ROPE_TYPE_VISION);
    const bool    is_mrope  = (mode & HTP_ROPE_TYPE_MROPE) != 0;
    const bool    is_imrope = (mode == HTP_ROPE_TYPE_IMROPE);
    const bool    is_i64    = (row_idx->type == HTP_TYPE_I64);
    const uint32_t ne       = is_vision ? ne00 : (uint32_t) rctx->n_dims;

    uint8_t * hvx_base    = rctx->vtcm_base + (size_t) ith * rctx->spad_per_hvx;
    float   * theta_cache = (float *) hvx_base;
    uint8_t * src_spad0   = hvx_base + rctx->theta_cache_offset;
    uint8_t * dst_spad0   = src_spad0 + 2u * rctx->sr_src0_slot_bytes;

    const size_t src0_row_size         = rctx->src0_row_size;
    const size_t src0_row_stride       = rctx->src0_row_stride;
    const size_t src0_row_size_aligned = rctx->src0_row_size_aligned;
    const size_t src0_slot_bytes       = rctx->sr_src0_slot_bytes;
    const size_t head_dst_bytes        = rctx->sr_head_dst_bytes;
    const size_t dst_row_bytes         = rctx->sr_dst_row_bytes;
    const size_t dst_slot_bytes        = rctx->sr_dst_slot_bytes;

    const int32_t * pos          = (const int32_t *) (uintptr_t) src1->data;
    const float   * freq_factors = rctx->freq_factors;
    const uint8_t * idx_base     = (const uint8_t *) (uintptr_t) row_idx->data;
    const size_t    idx_stride   = (size_t) row_idx->nb[0];

    dma_queue * dma_q            = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < ntok && s < 2u; ++s) {
        const uint32_t   i2        = tok_start + s;
        const dma_addr_t src0_addr = src0->data + (dma_addr_t) ((uint64_t) i2 * nb02);
        dma_queue_push(dma_q, dma_make_data(src_spad0 + s * src0_slot_bytes, src0_addr),
                       src0_row_size_aligned, src0_row_stride, src0_row_size, ne01);
    }

    for (uint32_t step = 0; step < ntok; ++step) {
        const uint32_t i2 = tok_start + step;
        // Each slot is initially free. On reuse, its previous write precedes
        // the next input read in the queue and must complete before we pack it.
        if (step >= 2u) {
            dma_queue_pop(dma_q);
        }
        uint8_t * cur_dst = dst_spad0 + (step & 1u) * dst_slot_bytes;
        uint8_t * cur_src = (uint8_t *) dma_queue_pop(dma_q).dst;

        const uint8_t * idx_ptr = idx_base + (size_t) i2 * idx_stride;
        uint64_t u_idx;
        if (is_i64) {
            int64_t v = 0;
            memcpy(&v, idx_ptr, sizeof(v));
            u_idx = (uint64_t) v;
        } else {
            int32_t v = 0;
            memcpy(&v, idx_ptr, sizeof(v));
            u_idx = (uint64_t) (int64_t) v;
        }
        const bool valid_row = (u_idx < (uint64_t) ne1);

        if (valid_row) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
            if (is_mrope) {
                mrope_cache_init_ex(
                    (float) pos[i2],
                    (float) pos[i2 + ne02],
                    (float) pos[i2 + ne02 * 2],
                    (float) pos[i2 + ne02 * 3],
                    rctx->sections, is_imrope, is_vision,
                    rctx->freq_scale, freq_factors, rctx->corr_dims,
                    ne, rctx->ext_factor, rctx->attn_factor,
                    theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32,
                    rctx->vis_fast_ok ? rctx->vis_theta_powers : NULL);
            } else {
                rope_cache_init(pos[i2], rctx->freq_scale, freq_factors, rctx->corr_dims,
                                ne, rctx->ext_factor, rctx->attn_factor,
                                theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, i2);
            if (rctx->rms_weight) {
                rope_rms_norm_mul_f32_inplace(rctx, cur_src, ne01, ne00);
            }
            if (is_neox || is_vision) {
                rope_neox_f32_inplace(rctx, cur_src, ne01, ne, theta_cache);
            } else {
                rope_basic_f32_inplace(rctx, cur_src, ne01, theta_cache);
            }
            if (rctx->hadamard_n) {
                for (uint32_t h = 0; h < ne01; ++h) {
                    hvx_fwht_blocks_f32_inplace(cur_src + (size_t) h * src0_row_size_aligned, ne00, rctx->hadamard_n);
                }
            }
            switch (dst->type) {
                case HTP_TYPE_F32:
                    rope_set_rows_pack_f32(cur_dst, cur_src, ne00, ne01, src0_row_size_aligned, head_dst_bytes);
                    break;
                case HTP_TYPE_F16:
                    rope_set_rows_convert_f16(cur_dst, cur_src, ne00, ne01, src0_row_size_aligned, head_dst_bytes);
                    break;
                case HTP_TYPE_Q8_0:
                    rope_set_rows_quant_q8_0(cur_dst, cur_src, ne00, ne01, src0_row_size_aligned, head_dst_bytes);
                    break;
                case HTP_TYPE_Q4_0:
                    rope_set_rows_quant_q4_0(cur_dst, cur_src, ne00, ne01, src0_row_size_aligned, head_dst_bytes);
                    break;
                case HTP_TYPE_TQ4_0:
                    rope_set_rows_quant_tq4_0(cur_dst, cur_src, ne00, ne01, src0_row_size_aligned, head_dst_bytes);
                    break;
                case HTP_TYPE_TQ3_0:
                    rope_set_rows_quant_tq3_0(cur_dst, cur_src, ne00, ne01, src0_row_size_aligned, head_dst_bytes);
                    break;
                default:
                    break;
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, i2);

            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (u_idx * (uint64_t) nb1);
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst),
                           dst_row_bytes, dst_slot_bytes, dst_row_bytes, 1);
        } else {
            dma_queue_push(dma_q, dma_make_data(dst->data, cur_dst),
                           dst_row_bytes, dst_slot_bytes, dst_row_bytes, 0);
        }

        if (step + 2u < ntok) {
            const uint32_t   ni2       = tok_start + step + 2u;
            const dma_addr_t psrc_addr = src0->data + (dma_addr_t) ((uint64_t) ni2 * nb02);
            dma_queue_push(dma_q, dma_make_data(cur_src, psrc_addr),
                           src0_row_size_aligned, src0_row_stride, src0_row_size, ne01);
        }
    }

    dma_queue_flush(dma_q);
    FARF(HIGH, "rope-set-rows-f32: %d/%d: (%u:%u)\n", ith, nth, tok_start, tok_end);
}

static __attribute__((noinline)) void rope_fill_theta_cache(
        struct htp_rope_context * rctx, float * theta_cache,
        const int32_t * pos, uint32_t i2, uint32_t ne2, uint32_t n_cache) {
    const int32_t mode      = rctx->mode;
    const bool    is_vision = (mode == HTP_ROPE_TYPE_VISION);
    const bool    is_mrope  = (mode & HTP_ROPE_TYPE_MROPE) != 0;
    const bool    is_imrope = (mode == HTP_ROPE_TYPE_IMROPE);
    if (is_mrope) {
        mrope_cache_init_ex(
            (float) pos[i2],
            (float) pos[i2 + ne2],
            (float) pos[i2 + ne2 * 2u],
            (float) pos[i2 + ne2 * 3u],
            rctx->sections, is_imrope, is_vision,
            rctx->freq_scale, rctx->freq_factors, rctx->corr_dims,
            n_cache, rctx->ext_factor, rctx->attn_factor,
            theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32,
            rctx->vis_fast_ok ? rctx->vis_theta_powers : NULL);
    } else {
        rope_cache_init(
            (float) pos[i2], rctx->freq_scale, rctx->freq_factors, rctx->corr_dims,
            n_cache, rctx->ext_factor, rctx->attn_factor,
            theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
    }
}

static __attribute__((noinline)) void rope_token_block_rotate_f32(
        struct htp_rope_context * rctx, uint8_t * cur_spad, float * theta_cache,
        const int32_t * pos, uint32_t blk_start, uint32_t nt,
        uint32_t ne00, uint32_t ne01, uint32_t ne02) {
    const int32_t  mode       = rctx->mode;
    const bool     is_neox    = (mode & HTP_ROPE_TYPE_NEOX) || (mode & HTP_ROPE_TYPE_MROPE);
    const bool     is_vision  = (mode == HTP_ROPE_TYPE_VISION);
    const uint32_t ne         = is_vision ? ne00 : (uint32_t) rctx->n_dims;
    const uint32_t n_offs     = (uint32_t) rctx->n_offs;
    const size_t   row_bytes  = rctx->src0_row_size;
    const size_t   tok_bytes  = rctx->tb_tok_src_bytes;

    for (uint32_t t = 0; t < nt; ++t) {
        rope_fill_theta_cache(rctx, theta_cache, pos, blk_start + t, ne02, ne);
        uint8_t * tok_ptr = cur_spad + (size_t) t * tok_bytes;
        if (rctx->rms_weight) {
            hvx_fast_rms_norm_mul_f32_inplace_rows(
                tok_ptr, (const uint8_t *) rctx->rms_weight, ne01, row_bytes,
                (int) ne00, rctx->rms_eps, rctx->rms_scale);
        }
        for (uint32_t h = 0; h < ne01; ++h) {
            float * s = (float *) (tok_ptr + (size_t) h * row_bytes);
            if (is_neox || is_vision) {
                hvx_rope_neox_f32_uu(s + n_offs, s + n_offs, ne, theta_cache);
            } else {
                hvx_rope_f32_uu(s + n_offs, s + n_offs, ne, theta_cache);
            }
            if (rctx->hadamard_n) {
                hvx_fwht_blocks_f32_inplace((uint8_t *) s, ne00, rctx->hadamard_n);
            }
        }
    }
}

// Cross-token DMA-pipelined F32 ROPE worker for contiguous-head tokens (e.g. ViT Qcur [72,16,4032]):
// batches up to 16 whole tokens per 2D read / 1D write DMA using 4-slot [wr, rd] interleaving.
static void rope_token_block_job_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context  * octx = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const uint32_t ne02 = src0->ne[2];
    const size_t   nb02 = src0->nb[2];
    const size_t   nb2  = dst->nb[2];

    const uint32_t tok_start = rctx->tb_toks_per_hvx * ith;
    if (tok_start >= ne02) {
        return;
    }
    const uint32_t tok_end = MIN(tok_start + rctx->tb_toks_per_hvx, ne02);
    const uint32_t ntok    = tok_end - tok_start;
    const uint32_t tb      = rctx->tb_tok_block;
    const uint32_t n_blks  = (ntok + tb - 1u) / tb;

    uint8_t * hvx_base    = rctx->vtcm_base + (size_t) ith * rctx->spad_per_hvx;
    float   * theta_cache = (float *) hvx_base;
    uint8_t * spad_base   = hvx_base + rctx->theta_cache_offset;

    const size_t tok_bytes  = rctx->tb_tok_src_bytes;
    const size_t slot_bytes = rctx->tb_src_slot_bytes;
    const bool   dst_contig = (nb2 == tok_bytes);
    const int32_t * pos     = (const int32_t *) (uintptr_t) src1->data;

    dma_queue * dma_q            = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_blks && s < 2u; ++s) {
        const uint32_t   b_tok = tok_start + s * tb;
        const uint32_t   nt    = MIN(tb, tok_end - b_tok);
        uint8_t *        slot  = spad_base + (size_t) s * slot_bytes;
        const dma_addr_t saddr = src0->data + (dma_addr_t) ((uint64_t) b_tok * nb02);
        dma_queue_push(dma_q, dma_make_data(dst->data, slot), 0, 0, 0, 0);
        dma_queue_push(dma_q, dma_make_data(slot, saddr), tok_bytes, nb02, tok_bytes, nt);
    }

    for (uint32_t b = 0; b < n_blks; ++b) {
        const uint32_t b_tok = tok_start + b * tb;
        const uint32_t nt    = MIN(tb, tok_end - b_tok);

        dma_queue_pop(dma_q);
        uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, b_tok);
        rope_token_block_rotate_f32(rctx, cur_spad, theta_cache, pos, b_tok, nt, ne00, ne01, ne02);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, b_tok);

        const dma_addr_t daddr = dst->data + (dma_addr_t) ((uint64_t) b_tok * nb2);
        if (dst_contig) {
            const size_t nbytes = (size_t) nt * tok_bytes;
            dma_queue_push(dma_q, dma_make_data(daddr, cur_spad), nbytes, nbytes, nbytes, 1);
        } else {
            dma_queue_push(dma_q, dma_make_data(daddr, cur_spad), nb2, tok_bytes, tok_bytes, nt);
        }

        if (b + 2u < n_blks) {
            const uint32_t   p_tok  = tok_start + (b + 2u) * tb;
            const uint32_t   p_nt   = MIN(tb, tok_end - p_tok);
            uint8_t *        p_spad = spad_base + (size_t) ((b + 2u) & 3u) * slot_bytes;
            const dma_addr_t p_addr = src0->data + (dma_addr_t) ((uint64_t) p_tok * nb02);
            dma_queue_push(dma_q, dma_make_data(p_spad, p_addr), tok_bytes, nb02, tok_bytes, p_nt);
        }
    }

    dma_queue_flush(dma_q);
    FARF(HIGH, "rope-tokblk-f32: %d/%d: (%u:%u) tb=%u\n", ith, nth, tok_start, tok_end, tb);
}

static __attribute__((noinline)) void rope_permute_f16_block_compute(
        struct htp_rope_context * rctx, uint8_t * cur_dst, uint8_t * cur_src, float * theta_cache,
        const int32_t * pos, uint32_t blk_start, uint32_t nt,
        uint32_t ne00, uint32_t ne01, uint32_t ne02) {
    const int32_t  mode           = rctx->mode;
    const bool     is_neox        = (mode & HTP_ROPE_TYPE_NEOX) || (mode & HTP_ROPE_TYPE_MROPE);
    const bool     is_vision      = (mode == HTP_ROPE_TYPE_VISION);
    const uint32_t ne             = is_vision ? ne00 : (uint32_t) rctx->n_dims;
    const uint32_t n_offs         = (uint32_t) rctx->n_offs;
    const size_t   row_bytes      = rctx->src0_row_size;
    const size_t   tok_bytes      = rctx->tb_tok_src_bytes;
    const size_t   head_f16_bytes = (size_t) ne00 * sizeof(uint16_t);
    const size_t   dst_head_bytes = rctx->tb_dst_head_bytes;

    for (uint32_t t = 0; t < nt; ++t) {
        rope_fill_theta_cache(rctx, theta_cache, pos, blk_start + t, ne02, ne);
        uint8_t * tok_ptr = cur_src + (size_t) t * tok_bytes;
        if (rctx->rms_weight) {
            hvx_fast_rms_norm_mul_f32_inplace_rows(
                tok_ptr, (const uint8_t *) rctx->rms_weight, ne01, row_bytes,
                (int) ne00, rctx->rms_eps, rctx->rms_scale);
        }
        for (uint32_t h = 0; h < ne01; ++h) {
            float * s = (float *) (tok_ptr + (size_t) h * row_bytes);
            if (is_neox || is_vision) {
                hvx_rope_neox_f32_uu(s + n_offs, s + n_offs, ne, theta_cache);
            } else {
                hvx_rope_f32_uu(s + n_offs, s + n_offs, ne, theta_cache);
            }
            if (rctx->hadamard_n) {
                hvx_fwht_blocks_f32_inplace((uint8_t *) s, ne00, rctx->hadamard_n);
            }
            uint8_t * d = cur_dst + (size_t) h * dst_head_bytes + (size_t) t * head_f16_bytes;
            hvx_copy_f16_f32_uu(d, (const uint8_t *) s, ne00);
        }
    }
}

// Fused [RMS_NORM_MUL +] ROPE + PERMUTE(0,2,1,3) + CPY(F32->F16) worker (e.g. ViT Kcur):
// reads T_blk whole tokens in 1 2D DMA, rotates + converts F32->F16 head-major in VTCM,
// and writes all H heads in 1 2D DMA, eliminating the full F32 DDR roundtrip.
static void rope_permute_f16_job_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context  * octx = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const uint32_t ne02 = src0->ne[2];
    const size_t   nb02 = src0->nb[2];
    const size_t   nb1  = dst->nb[1];
    const size_t   nb2  = dst->nb[2];

    const uint32_t tok_start = rctx->tb_toks_per_hvx * ith;
    if (tok_start >= ne02) {
        return;
    }
    const uint32_t tok_end = MIN(tok_start + rctx->tb_toks_per_hvx, ne02);
    const uint32_t ntok    = tok_end - tok_start;
    const uint32_t tb      = rctx->tb_tok_block;
    const uint32_t n_blks  = (ntok + tb - 1u) / tb;

    uint8_t * hvx_base    = rctx->vtcm_base + (size_t) ith * rctx->spad_per_hvx;
    float   * theta_cache = (float *) hvx_base;
    uint8_t * src_spad0   = hvx_base + rctx->theta_cache_offset;
    uint8_t * dst_spad0   = src_spad0 + 2u * rctx->tb_src_slot_bytes;

    const size_t tok_bytes      = rctx->tb_tok_src_bytes;
    const size_t src_slot_bytes = rctx->tb_src_slot_bytes;
    const size_t dst_head_bytes = rctx->tb_dst_head_bytes;
    const size_t dst_slot_bytes = rctx->tb_dst_slot_bytes;
    const size_t head_f16_bytes = (size_t) ne00 * sizeof(uint16_t);
    const int32_t * pos         = (const int32_t *) (uintptr_t) src1->data;

    dma_queue * dma_q            = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    for (uint32_t s = 0; s < n_blks && s < 2u; ++s) {
        const uint32_t   b_tok = tok_start + s * tb;
        const uint32_t   nt    = MIN(tb, tok_end - b_tok);
        const dma_addr_t saddr = src0->data + (dma_addr_t) ((uint64_t) b_tok * nb02);
        dma_queue_push(dma_q, dma_make_data(dst->data, dst_spad0 + (size_t) s * dst_slot_bytes),
                       nb2, dst_head_bytes, (size_t) nt * head_f16_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(src_spad0 + (size_t) s * src_slot_bytes, saddr),
                       tok_bytes, nb02, tok_bytes, nt);
    }

    for (uint32_t b = 0; b < n_blks; ++b) {
        const uint32_t b_tok = tok_start + b * tb;
        const uint32_t nt    = MIN(tb, tok_end - b_tok);

        uint8_t * cur_dst = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * cur_src = (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, b_tok);
        rope_permute_f16_block_compute(rctx, cur_dst, cur_src, theta_cache, pos, b_tok, nt, ne00, ne01, ne02);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, b_tok);

        const dma_addr_t daddr = dst->data + (dma_addr_t) ((uint64_t) b_tok * nb1);
        dma_queue_push(dma_q, dma_make_data(daddr, cur_dst),
                       nb2, dst_head_bytes, (size_t) nt * head_f16_bytes, ne01);

        if (b + 2u < n_blks) {
            const uint32_t   p_tok = tok_start + (b + 2u) * tb;
            const uint32_t   p_nt  = MIN(tb, tok_end - p_tok);
            const dma_addr_t paddr = src0->data + (dma_addr_t) ((uint64_t) p_tok * nb02);
            dma_queue_push(dma_q, dma_make_data(cur_src, paddr),
                           tok_bytes, nb02, tok_bytes, p_nt);
        }
    }

    dma_queue_flush(dma_q);
    FARF(HIGH, "rope-permute-f16: %d/%d: (%u:%u) tb=%u\n", ith, nth, tok_start, tok_end, tb);
}

static int execute_op_rope_f32(struct htp_ops_context * octx) {
    int err = HTP_STATUS_OK;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const struct htp_rope_kernel_params * kparams = (const struct htp_rope_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (htp_tensor_is_extended(src1)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t fuse_flags     = kparams->fuse_flags;
    const bool     has_rms        = (fuse_flags & HTP_ROPE_FUSE_RMS_NORM_MUL) != 0;
    const bool     has_sr         = (fuse_flags & HTP_ROPE_FUSE_SET_ROWS) != 0;
    const bool     has_pf16       = (fuse_flags & HTP_ROPE_FUSE_PERMUTE_F16) != 0;
    const bool     has_post_scale = (fuse_flags & HTP_ROPE_FUSE_POST_SCALE) != 0;
    const bool     has_hadamard   = (fuse_flags & HTP_ROPE_FUSE_HADAMARD) != 0;
    const struct htp_tensor * src_ff = (fuse_flags == 0u || (fuse_flags & HTP_ROPE_FUSE_HAS_FF)) ? octx->src[2] : NULL;
    if ((has_sr && has_pf16) || (has_post_scale && (has_sr || has_pf16))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint32_t hadamard_n = 0u;
    if (has_hadamard) {
        hadamard_n = kparams->hadamard_n;
        if (hadamard_n < 32u || (hadamard_n & (hadamard_n - 1u)) != 0u ||
            (src0->ne[0] & 31u) != 0u || (src0->ne[0] % hadamard_n) != 0u) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    const struct htp_tensor * src_post_scale = NULL;
    size_t post_scale_bytes = 0u;
    if (has_post_scale) {
        if (kparams->post_scale_slot >= HTP_OP_MAX_INPUTS) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        src_post_scale = octx->src[kparams->post_scale_slot];
        if (!src_post_scale || src_post_scale->type != HTP_TYPE_F32 ||
            src_post_scale->ne[0] != src0->ne[0] || src_post_scale->ne[1] != src0->ne[1] ||
            src_post_scale->ne[2] != 1u || src_post_scale->ne[3] != 1u ||
            (src0->ne[0] & 31u) != 0u ||
            !htp_tensor_is_contiguous(src_post_scale, sizeof(float))) {
            return HTP_STATUS_NO_SUPPORT;
        }
        post_scale_bytes = (size_t) src0->ne[0] * (size_t) src0->ne[1] * sizeof(float);
    }

    const struct htp_tensor * src_rms_w = NULL;
    if (has_rms) {
        if (kparams->rms_weight_slot >= HTP_OP_MAX_INPUTS) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        src_rms_w = octx->src[kparams->rms_weight_slot];
        if (!src_rms_w || src_rms_w->type != HTP_TYPE_F32 || src_rms_w->ne[0] != src0->ne[0]) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const struct htp_tensor * src_row_idx = NULL;
    if (has_sr) {
        if (octx->ctx->mdev.count > 1) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (kparams->row_idx_slot >= HTP_OP_MAX_INPUTS) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        src_row_idx = octx->src[kparams->row_idx_slot];
        if (!src_row_idx || htp_tensor_is_extended(src_row_idx)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (src_row_idx->type != HTP_TYPE_I32 && src_row_idx->type != HTP_TYPE_I64) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (src0->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if ((uint64_t) src0->ne[0] * (uint64_t) src0->ne[1] != (uint64_t) dst->ne[0]) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16 &&
            dst->type != HTP_TYPE_Q8_0 && dst->type != HTP_TYPE_Q4_0 &&
            dst->type != HTP_TYPE_TQ4_0 && dst->type != HTP_TYPE_TQ3_0) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if ((dst->type == HTP_TYPE_Q8_0 || dst->type == HTP_TYPE_Q4_0) && (src0->ne[0] < 32u || (src0->ne[0] & 31u) != 0)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if ((dst->type == HTP_TYPE_TQ4_0 || dst->type == HTP_TYPE_TQ3_0) && (src0->ne[0] < 128u || (src0->ne[0] & 127u) != 0)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        const uint32_t ne02 = src0->ne[2];
        if (ne02 == 0) {
            return HTP_STATUS_OK;
        }
        const uint32_t idx_elem = (src_row_idx->type == HTP_TYPE_I64) ? 8u : 4u;
        if (src_row_idx->ne[0] < ne02 || src_row_idx->nb[0] < idx_elem ||
            (uint64_t) (ne02 - 1u) * (uint64_t) src_row_idx->nb[0] + (uint64_t) idx_elem > (uint64_t) src_row_idx->size) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    const uint32_t n_hvx = octx->n_hvx;
    const size_t src0_row_size   = (size_t) src0->ne[0] * sizeof(float);
    const size_t src0_row_stride = src0->nb[1];

    struct htp_rope_context rctx;
    memset(&rctx, 0, sizeof(struct htp_rope_context));
    rctx.octx       = octx;
    rctx.hadamard_n = hadamard_n;

    const int32_t * op_params = &octx->op_params[0];
    rctx.n_dims     = ((const int32_t *) op_params)[1];
    rctx.mode       = ((const int32_t *) op_params)[2];
    rctx.n_ctx_orig = ((const int32_t *) op_params)[4];
    rctx.n_offs     = ((const int32_t *) op_params)[15];

    memcpy(&rctx.freq_base,   (int32_t *) op_params + 5,  sizeof(float));
    memcpy(&rctx.freq_scale,  (int32_t *) op_params + 6,  sizeof(float));
    memcpy(&rctx.ext_factor,  (int32_t *) op_params + 7,  sizeof(float));
    memcpy(&rctx.attn_factor, (int32_t *) op_params + 8,  sizeof(float));
    memcpy(&rctx.beta_fast,   (int32_t *) op_params + 9,  sizeof(float));
    memcpy(&rctx.beta_slow,   (int32_t *) op_params + 10, sizeof(float));
    memcpy(&rctx.sections,    (int32_t *) op_params + 11, sizeof(int) * 4);

    rctx.theta_scale = powf(rctx.freq_base, -2.0f / rctx.n_dims);
    rctx.theta_powers[0] = 1.0f;
    for (int j = 1; j < 32; j++) {
        rctx.theta_powers[j] = rctx.theta_powers[j - 1] * rctx.theta_scale;
    }
    rctx.theta_scale_32 = rctx.theta_powers[31] * rctx.theta_scale;

    if (rctx.mode == HTP_ROPE_TYPE_VISION &&
        rctx.sections[0] >= 0 && rctx.sections[1] >= 0 && rctx.sections[2] >= 0 && rctx.sections[3] >= 0) {
        const uint32_t n_pairs_op = src0->ne[0] / 2u;
        const int      sect_dims  = rctx.sections[0] + rctx.sections[1] + rctx.sections[2] + rctx.sections[3];
        if (sect_dims > 0 && n_pairs_op > 0u && n_pairs_op <= 128u && n_pairs_op <= (uint32_t) sect_dims) {
            const int s0    = rctx.sections[0];
            const int sec_w = s0 + rctx.sections[1];
            const int sec_e = sec_w + rctx.sections[2];
            float cur = 1.0f;
            for (uint32_t k = 0; k < n_pairs_op; ++k) {
                if ((int) k == 0 || (int) k == s0 || (int) k == sec_w || (int) k == sec_e) {
                    cur = 1.0f;
                }
                rctx.vis_theta_powers[k] = cur;
                cur *= rctx.theta_scale;
            }
            rctx.vis_fast_ok = true;
        }
    }

    rope_corr_dims(rctx.n_dims, rctx.n_ctx_orig, rctx.freq_base, rctx.beta_fast, rctx.beta_slow, rctx.corr_dims);

    rctx.src0_row_size   = src0_row_size;
    rctx.src0_row_stride = src0_row_stride;

    if (has_sr) {
        struct htp_rope_set_rows_vtcm_layout sr_layout;
        htp_rope_set_rows_vtcm_layout_build(
            &sr_layout, src0->ne[0], src0->ne[1], dst->type,
            n_hvx, src_ff ? src_ff->ne[0] : 0u, has_rms);
        if (sr_layout.total_bytes == 0u) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (octx->ctx->vtcm_size < sr_layout.total_bytes || octx->ctx->vtcm_size < kparams->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        if ((size_t) dst->nb[1] < sr_layout.dst_row_bytes) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        rctx.vtcm_base             = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, sr_layout.off_spad);
        rctx.spad_per_hvx          = sr_layout.bytes_per_hvx;
        rctx.theta_cache_offset    = sr_layout.theta_cache_size_aligned;
        rctx.src0_row_size_aligned = sr_layout.src0_row_size_aligned;
        rctx.row_idx               = src_row_idx;
        rctx.sr_src0_slot_bytes    = sr_layout.src0_slot_bytes;
        rctx.sr_head_dst_bytes     = sr_layout.head_dst_bytes;
        rctx.sr_dst_row_bytes      = sr_layout.dst_row_bytes;
        rctx.sr_dst_slot_bytes     = sr_layout.dst_slot_bytes;
        rctx.sr_toks_per_hvx       = fastdiv(src0->ne[2] + n_hvx - 1u, &octx->n_hvx_div);

        dma_queue * dma_q = octx->ctx->dma[0];
        if (src_ff) {
            const size_t ff_size = (size_t) src_ff->ne[0] * sizeof(float);
            float * vtcm_ff = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, sr_layout.off_freq_factors);
            dma_queue_push(dma_q, dma_make_data(vtcm_ff, src_ff->data),
                           sr_layout.freq_factors_size_aligned, ff_size, ff_size, 1);
            rctx.freq_factors = vtcm_ff;
        }
        if (has_rms) {
            float * vtcm_w = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, sr_layout.off_rms_weight);
            dma_queue_push(dma_q, dma_make_data(vtcm_w, src_rms_w->data),
                           sr_layout.rms_weight_size_aligned, src0_row_size, src0_row_size, 1);
            rctx.rms_weight = vtcm_w;
            rctx.rms_eps    = kparams->rms_eps;
            rctx.rms_scale  = kparams->rms_scale;
        }
        if (src_ff || has_rms) {
            dma_queue_flush(dma_q);
        }

        hex_l2fetch_block((const void *) (uintptr_t) src_row_idx->data, (size_t) src_row_idx->size);

        FARF(HIGH, "rope-set-rows-f32 n-tok %u n-head %u ne00 %u dst-type %u rms %d\n",
             src0->ne[2], src0->ne[1], src0->ne[0], dst->type, (int) has_rms);

        work_queue_run(octx->ctx->hvx_queue, rope_set_rows_job_f32, &rctx, n_hvx);
        return err;
    }

    if (has_pf16) {
        if (octx->ctx->mdev.count > 1) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (src0->ne[3] != 1u || dst->ne[3] != 1u || dst->type != HTP_TYPE_F16) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (dst->ne[0] != src0->ne[0] || dst->ne[1] != src0->ne[2] || dst->ne[2] != src0->ne[1]) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (src0->ne[2] == 0u) {
            return HTP_STATUS_OK;
        }
        const size_t tok_src_bytes = (size_t) src0->ne[1] * src0_row_size;
        const size_t head_f16_bytes = (size_t) src0->ne[0] * sizeof(uint16_t);
        if (src0->nb[0] != sizeof(float) || src0->nb[1] != src0_row_size || src0->nb[2] < tok_src_bytes ||
            dst->nb[0] != sizeof(uint16_t) || dst->nb[1] != head_f16_bytes ||
            dst->nb[2] < (size_t) src0->ne[2] * head_f16_bytes) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (has_rms && (src0->ne[0] & 31u) != 0u) {
            return HTP_STATUS_NO_SUPPORT;
        }

        struct htp_rope_token_blk_vtcm_layout pf_layout;
        if (!htp_rope_token_blk_vtcm_layout_build(
                &pf_layout, src0->ne[0], src0->ne[1], src0->ne[2],
                n_hvx, src_ff ? src_ff->ne[0] : 0u, has_rms, /*has_permute_f16=*/true,
                octx->ctx->vtcm_size) ||
            octx->ctx->vtcm_size < kparams->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        rctx.vtcm_base          = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, pf_layout.off_spad);
        rctx.spad_per_hvx       = pf_layout.bytes_per_hvx;
        rctx.theta_cache_offset = pf_layout.theta_cache_size_aligned;
        rctx.tb_tok_block       = pf_layout.tok_block;
        rctx.tb_toks_per_hvx    = fastdiv(src0->ne[2] + n_hvx - 1u, &octx->n_hvx_div);
        rctx.tb_tok_src_bytes   = pf_layout.tok_src_bytes;
        rctx.tb_src_slot_bytes  = pf_layout.src_slot_bytes;
        rctx.tb_dst_head_bytes  = pf_layout.dst_head_bytes;
        rctx.tb_dst_slot_bytes  = pf_layout.dst_slot_bytes;

        dma_queue * dma_q = octx->ctx->dma[0];
        if (src_ff) {
            const size_t ff_size = (size_t) src_ff->ne[0] * sizeof(float);
            float * vtcm_ff = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, pf_layout.off_freq_factors);
            dma_queue_push(dma_q, dma_make_data(vtcm_ff, src_ff->data),
                           pf_layout.freq_factors_size_aligned, ff_size, ff_size, 1);
            rctx.freq_factors = vtcm_ff;
        }
        if (has_rms) {
            float * vtcm_w = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, pf_layout.off_rms_weight);
            dma_queue_push(dma_q, dma_make_data(vtcm_w, src_rms_w->data),
                           pf_layout.rms_weight_size_aligned, src0_row_size, src0_row_size, 1);
            rctx.rms_weight = vtcm_w;
            rctx.rms_eps    = kparams->rms_eps;
            rctx.rms_scale  = kparams->rms_scale;
        }
        if (src_ff || has_rms) {
            dma_queue_flush(dma_q);
        }

        FARF(HIGH, "rope-permute-f16 n-tok %u n-head %u ne00 %u tb %u rms %d\n",
             src0->ne[2], src0->ne[1], src0->ne[0], pf_layout.tok_block, (int) has_rms);

        work_queue_run(octx->ctx->hvx_queue, rope_permute_f16_job_f32, &rctx, n_hvx);
        return err;
    }

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_data_row_size = (size_t) dst->ne[0] * sizeof(float);

    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), (uint32_t) dst_data_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t ne0 = dst->ne[0];
    const size_t dst_row_size   = (size_t) dst->ne[0] * sizeof(float);
    const size_t dst_row_stride = dst->nb[1];

    // Fast path for contiguous-head multi-token F32 ROPE (e.g. ViT Qcur [72,16,4032]):
    // cross-token DMA pipelining with batched 2D reads and 1D/2D writes.
    if (!has_post_scale && octx->ctx->mdev.count <= 1 && src0->ne[3] == 1u && src0->ne[2] >= n_hvx * 2u && src0->ne[1] <= 32u &&
        src0->nb[0] == sizeof(float) && src0->nb[1] == src0_row_size &&
        src0->nb[2] >= (size_t) src0->ne[1] * src0_row_size &&
        dst->nb[0] == sizeof(float) && dst->nb[1] == dst_row_size &&
        dst->nb[2] >= (size_t) dst->ne[1] * dst_row_size &&
        (!has_rms || (src0->ne[0] & 31u) == 0u)) {
        struct htp_rope_token_blk_vtcm_layout tb_layout;
        if (htp_rope_token_blk_vtcm_layout_build(
                &tb_layout, src0->ne[0], src0->ne[1], src0->ne[2],
                n_hvx, src_ff ? src_ff->ne[0] : 0u, has_rms, /*has_permute_f16=*/false,
                octx->ctx->vtcm_size) &&
            tb_layout.tok_block >= 2u) {
            rctx.vtcm_base          = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, tb_layout.off_spad);
            rctx.spad_per_hvx       = tb_layout.bytes_per_hvx;
            rctx.theta_cache_offset = tb_layout.theta_cache_size_aligned;
            rctx.tb_tok_block       = tb_layout.tok_block;
            rctx.tb_toks_per_hvx    = fastdiv(src0->ne[2] + n_hvx - 1u, &octx->n_hvx_div);
            rctx.tb_tok_src_bytes   = tb_layout.tok_src_bytes;
            rctx.tb_src_slot_bytes  = tb_layout.src_slot_bytes;

            dma_queue * dma_q = octx->ctx->dma[0];
            if (src_ff) {
                const size_t ff_size = (size_t) src_ff->ne[0] * sizeof(float);
                float * vtcm_ff = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, tb_layout.off_freq_factors);
                dma_queue_push(dma_q, dma_make_data(vtcm_ff, src_ff->data),
                               tb_layout.freq_factors_size_aligned, ff_size, ff_size, 1);
                rctx.freq_factors = vtcm_ff;
            }
            if (has_rms) {
                float * vtcm_w = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, tb_layout.off_rms_weight);
                dma_queue_push(dma_q, dma_make_data(vtcm_w, src_rms_w->data),
                               tb_layout.rms_weight_size_aligned, src0_row_size, src0_row_size, 1);
                rctx.rms_weight = vtcm_w;
                rctx.rms_eps    = kparams->rms_eps;
                rctx.rms_scale  = kparams->rms_scale;
            }
            if (src_ff || has_rms) {
                dma_queue_flush(dma_q);
            }

            FARF(HIGH, "rope-tokblk-f32 n-tok %u n-head %u ne0 %u tb %u rms %d\n",
                 src0->ne[2], src0->ne[1], ne0, tb_layout.tok_block, (int) has_rms);

            work_queue_run(octx->ctx->hvx_queue, rope_token_block_job_f32, &rctx, n_hvx);
            return err;
        }
    }

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build_ex2(&layout, src0->ne[0], n_hvx, src_ff ? src_ff->ne[0] : 0u, has_rms, post_scale_bytes);
    if (octx->ctx->vtcm_size < layout.total_bytes || octx->ctx->vtcm_size < kparams->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    rctx.vtcm_base          = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, layout.off_spad);
    rctx.spad_per_hvx       = layout.bytes_per_hvx;
    rctx.theta_cache_offset = layout.theta_cache_size_aligned;

    dma_queue * dma_q = octx->ctx->dma[0];
    if (src_ff) {
        const size_t ff_size = (size_t) src_ff->ne[0] * sizeof(float);
        float * vtcm_freq_factors = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, layout.off_freq_factors);
        dma_queue_push(dma_q, dma_make_data(vtcm_freq_factors, src_ff->data),
                       layout.freq_factors_size_aligned, ff_size, ff_size, 1);
        rctx.freq_factors = vtcm_freq_factors;
    }
    if (has_rms) {
        float * vtcm_w = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, layout.off_rms_weight);
        dma_queue_push(dma_q, dma_make_data(vtcm_w, src_rms_w->data),
                       layout.rms_weight_size_aligned, src0_row_size, src0_row_size, 1);
        rctx.rms_weight = vtcm_w;
        rctx.rms_eps    = kparams->rms_eps;
        rctx.rms_scale  = kparams->rms_scale;
    }
    if (has_post_scale) {
        float * vtcm_ps = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, layout.off_post_scale);
        dma_queue_push(dma_q, dma_make_data(vtcm_ps, src_post_scale->data),
                       layout.post_scale_size_aligned, post_scale_bytes, post_scale_bytes, 1);
        rctx.post_scale = vtcm_ps;
    }
    if (src_ff || has_rms || has_post_scale) {
        dma_queue_flush(dma_q);
    }

    rctx.dst_row_size          = dst_row_size;
    rctx.dst_row_stride        = dst_row_stride;
    rctx.src0_row_size_aligned = layout.src0_row_size_aligned;

    rctx.src0_nrows            = nrows;
    rctx.nrows                 = nrows;
    rctx.row_start             = row_start;
    rctx.src0_nrows_per_hvx    = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    rctx.div_ne2_ne1           = kparams->div_ne2_ne1;
    rctx.div_ne1               = kparams->div_ne1;

    FARF(HIGH, "rope-f32 n-rows %u n-dims %d ne0 %u rms %d ext-factor %.6f theta-scale %.6f attn-factor %.6f\n",
         rctx.src0_nrows, rctx.n_dims, ne0, (int) has_rms, rctx.ext_factor, rctx.theta_scale, rctx.attn_factor);

    work_queue_run(octx->ctx->hvx_queue, rope_job_f32, &rctx, n_hvx);

    return err;
}

int op_rope(struct htp_ops_context * octx) {
    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
            return execute_op_rope_f32(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
