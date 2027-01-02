#ifndef __SD_MODEL_VAE_AUDIO_UPCONV_FUSED_HPP__
#define __SD_MODEL_VAE_AUDIO_UPCONV_FUSED_HPP__

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "ggml-backend.h"
#include "ggml.h"

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
#include <arm_neon.h>
#define SD_AUDIO_ACT_NEON 1
#else
#define SD_AUDIO_ACT_NEON 0
#endif

// Fused replacement for the LTXV::Activation1D upsample chain plus its
// SnakeBeta1D activation:
//
//   replicate_pad_1d(x, pad, pad)
//   -> depthwise_conv_transpose1d(x, filter, stride)
//   -> slice(dim0, pad_left, out_time - pad_right)
//   -> SnakeBeta1D(x, alpha, beta)
//
// for even kernels with stride 2.  The CPU fallback path of the baseline graph
// materializes a replicated/padded activation, an 11-deep CONCAT chain that
// reverses the filter, a zero-inserted input, an FP16 im2col matrix of
// `kernel_size` copies per output row and then a CPU F16 x F32 matvec that
// rounds the filter to FP16, multiplies the exact FP16 pairs in FP32 and
// accumulates in double.  It then runs the elementwise SnakeBeta1D chain,
// where the expensive sinf() always stays on the CPU and the surrounding
// elementwise ops alternate between the accelerator and CPU fallbacks,
// splitting the graph into several host<->DSP round trips per activation.
// This op performs the same arithmetic directly from the padded activation and
// the original filter, then applies the SnakeBeta1D formula in registers:
//   - upsampling: the input is rounded to FP16 (same conversion as the im2col
//     path) and the filter to FP16 (same conversion as the CPU matvec); for
//     each output only the non-zero taps of the reversed filter are summed
//     (the zero-inserted positions contribute exact zeros), in the same k
//     ascending order, with exact FP32 products accumulated in double, then
//     cast to FP32 and scaled by the stride, matching the baseline conv
//     output, slice and scale bit for bit;
//   - activation: per element, xv * alpha, sinf(), squaring, division by
//     (beta + eps) and the residual add xv + q, using the same FP32 rounding
//     as the baseline elementwise ops.  alpha/beta are produced by the
//     baseline ggml_exp nodes (kept in the graph so the compute backend's EXP
//     result is unchanged).  The baseline division is not a single IEEE
//     operation: the accelerator scalar-broadcast kernel multiplies by
//     RN(1/(beta + eps)), while the CPU fallback divides.  `div_recip` records
//     what the baseline DIV node would have used on this backend/shape (see
//     htp_supports_baseline_div), so both paths match the original graph.
// The zero-inserted product is exactly +-0 and adding it to a double sum that
// starts at +0.0 never changes any bit, so skipping it is exact.

namespace audio_upconv_fused {

    struct Params {
        int32_t kernel_size = 0;
        int32_t stride      = 0;
        int32_t pad         = 0;
        int32_t pad_left    = 0;
        int32_t pad_right   = 0;
        int32_t div_recip   = 0;  // 1: baseline DIV = x * RN(1/denom), 0: x / denom
        float   eps         = 0.0f;
    };

    // The baseline ggml_vec_dot_f16 switches to its vectorized F16/F32 FMA path
    // at GGML_F16_STEP (16 or 32 lanes depending on the ARM target flags); the
    // scalar double-accumulation tail used here is only taken below 16.  The
    // Activation1D kernels in use are 12-tap, so keep the guard conservative.
    static constexpr int kMaxKernel = 14;
    static constexpr int kMaxTaps   = kMaxKernel / 2;
    static constexpr int kBlock      = 1024;
    static constexpr int kMaxWindow  = kBlock / 2 + kMaxKernel + 8;

    static constexpr size_t kOpParamsOffset = 32;
    static_assert(kOpParamsOffset + sizeof(Params) <= GGML_MAX_OP_PARAMS,
                  "audio_upconv_fused::Params does not fit in ggml_tensor::op_params");

    inline bool enabled() {
        static const bool on = [] {
            const char* env = std::getenv("SD_H3_AUDIO_UPCONV_FUSED");  // ci-allow-env: bisect toggle for fused Audio VAE upsample+SnakeBeta1D
            return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
        }();
        return on;
    }

    inline float round_f16(float v) {
#if defined(__ARM_FP16_FORMAT_IEEE)
        const __fp16 h = (__fp16) v;
        return (float) h;
#else
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
#endif
    }

    inline int64_t tap_base(int kernel_size, int pad_left, int64_t j) {
        const int64_t o = (int64_t) pad_left + j;
        const int k_start = (int) (((kernel_size - 1) ^ o) & 1);
        return (o - (kernel_size - 1) + k_start) >> 1;
    }

    inline bool match(const ggml_tensor* x,
                      const ggml_tensor* filter,
                      int kernel_size,
                      int ratio,
                      int pad,
                      int pad_left,
                      int pad_right,
                      Params* out) {
        if (out == nullptr || x == nullptr || filter == nullptr) {
            return false;
        }
        if (ratio != 2 || kernel_size < 4 || kernel_size > kMaxKernel || (kernel_size & 1) != 0) {
            return false;
        }
        const int p = kernel_size / 2 - 1;
        // Closed form of the Activation1D pad/slice constants for even kernels.
        if (pad != p || pad_left != 3 * p || pad_right != 3 * p) {
            return false;
        }
        if (x->type != GGML_TYPE_F32 || filter->type != GGML_TYPE_F32) {
            return false;
        }
        if (filter->ne[0] != kernel_size || filter->ne[1] != 1 || filter->ne[2] != 1 || filter->ne[3] != 1 ||
            filter->nb[0] != sizeof(float)) {
            return false;
        }
        const int64_t T = x->ne[0];
        const int64_t C = x->ne[1];
        if (T < 1 || C < 1 || T > 0x3FFFFFFF || C > 0x3FFFFFFF) {
            return false;
        }
        if (x->ne[2] != 1 || x->ne[3] != 1) {
            return false;
        }
        if (x->nb[0] != sizeof(float) || x->nb[1] < (size_t) T * sizeof(float) || (x->nb[1] % sizeof(float)) != 0) {
            return false;
        }
        // Baseline output length for this chain must collapse to the fused 2*T shape.
        const int64_t time_pad = T + 2 * p;
        const int64_t out_time = (time_pad - 1) * ratio + kernel_size;
        const int64_t tout     = out_time - pad_left - pad_right;
        if (tout != 2 * T) {
            return false;
        }
        // Every tap must address an in-range padded position (im2col zero
        // padding would otherwise be needed at the ends of the window).
        const int64_t taps      = kernel_size / 2;
        const int64_t base_min  = tap_base(kernel_size, pad_left, 0);
        const int64_t base_max  = tap_base(kernel_size, pad_left, tout - 1) + taps - 1;
        if (base_min < 0 || base_max > time_pad - 1) {
            return false;
        }
        // Keep the probe shape well inside 32-bit tensor dimensions.
        const int64_t OW = time_pad * ratio + kernel_size - 1;
        if (OW <= 0 || OW > 0x3FFFFFFF / C) {
            return false;
        }
        out->kernel_size = kernel_size;
        out->stride      = ratio;
        out->pad         = pad;
        out->pad_left    = pad_left;
        out->pad_right   = pad_right;
        return true;
    }

    // Reconstructs the baseline ggml_conv_1d MUL_MAT metadata (im2col reshaped
    // to [K, OW*C] F16 times the reshaped filter [K, 1] F32) and asks the
    // backend whether it would execute that matvec on the accelerator.  The
    // probe tensors are only metadata and never enter the graph.
    inline bool htp_supports_baseline_mul_mat(ggml_backend_t backend,
                                              const Params& prm,
                                              int64_t T,
                                              int64_t C) {
        if (backend == nullptr || T <= 0 || C <= 0) {
            return true;
        }
        const int64_t time_pad = T + 2 * prm.pad;
        const int64_t OW       = time_pad * prm.stride + prm.kernel_size - 1;
        if (OW <= 0 || OW > 0x3FFFFFFF / C) {
            return true;
        }
        ggml_init_params ip{ 64 * 1024, nullptr, true };
        ggml_context* pctx = ggml_init(ip);
        if (pctx == nullptr) {
            return true;
        }
        const int64_t M = OW * C;
        ggml_tensor* a  = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, prm.kernel_size, M, 1, 1);
        ggml_tensor* b  = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, prm.kernel_size, 1, 1, 1);
        ggml_tensor* mm = (a && b) ? ggml_mul_mat(pctx, a, b) : nullptr;
        const bool supp = (mm != nullptr) ? ggml_backend_supports_op(backend, mm) : true;
        ggml_free(pctx);
        return supp;
    }

    // Reconstructs the baseline SnakeBeta1D DIV node metadata (oscillation
    // [Tout, C] F32 divided by the broadcast (beta + eps) [1, C] F32) and asks
    // the backend whether the accelerator would run it.  The accelerator
    // scalar-broadcast DIV kernel multiplies by RN(1/val); the CPU fallback
    // performs IEEE division.  Returns 1 for the accelerator path, 0 for the
    // CPU IEEE division, and -1 when the probe cannot be built (out-of-range
    // shape metadata or context allocation failure): the caller then keeps
    // the baseline graph instead of guessing a division rounding.
    inline int htp_supports_baseline_div(ggml_backend_t backend, int64_t tout, int64_t channels) {
        if (backend == nullptr || tout <= 0 || channels <= 0 || tout > 0x3FFFFFFF / channels) {
            return -1;
        }
        ggml_init_params ip{ 64 * 1024, nullptr, true };
        ggml_context* pctx = ggml_init(ip);
        if (pctx == nullptr) {
            return -1;
        }
        ggml_tensor* a = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, tout, channels, 1, 1);
        ggml_tensor* b = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, 1, channels, 1, 1);
        ggml_tensor* d = ggml_div(pctx, a, b);
        const bool supp = ggml_backend_supports_op(backend, d);
        ggml_free(pctx);
        return supp ? 1 : 0;
    }

    // Small 4-lane FP32 / 2-lane FP64 helpers shared by the vectorized
    // up-conv and Snake loops.  Every operation is a single IEEE-754 binary32
    // or binary64 instruction per lane (no FMA contraction, no reassociation),
    // so the lane-wise results match the scalar formulation bit for bit; the
    // non-aarch64 build uses an equivalent per-lane scalar implementation.
#if SD_AUDIO_ACT_NEON
    using v4f = float32x4_t;
    using v2d = float64x2_t;
    inline v4f v4_load(const float* p) { return vld1q_f32(p); }
    inline void v4_store(float* p, v4f v) { vst1q_f32(p, v); }
    inline v4f v4_splat(float x) { return vdupq_n_f32(x); }
    inline v4f v4_mul(v4f a, v4f b) { return vmulq_f32(a, b); }
    inline v4f v4_add(v4f a, v4f b) { return vaddq_f32(a, b); }
    inline v4f v4_div(v4f a, v4f b) { return vdivq_f32(a, b); }
    inline v4f v4_round16(v4f a) { return vcvt_f32_f16(vcvt_f16_f32(a)); }
    inline v2d v4_lo_to_f64(v4f a) { return vcvt_f64_f32(vget_low_f32(a)); }
    inline v2d v4_hi_to_f64(v4f a) { return vcvt_f64_f32(vget_high_f32(a)); }
    inline v2d v2d_zero() { return vdupq_n_f64(0.0); }
    inline v2d v2d_add(v2d a, v2d b) { return vaddq_f64(a, b); }
    inline v4f v4_from_f64(v2d lo, v2d hi) {
        return vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi));
    }
    inline v4f v4_zip_lo(v4f a, v4f b) { return vzip1q_f32(a, b); }
    inline v4f v4_zip_hi(v4f a, v4f b) { return vzip2q_f32(a, b); }
#else
    struct v4f {
        float v[4];
    };
    struct v2d {
        double v[2];
    };
    inline v4f v4_load(const float* p) {
        v4f r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = p[i];
        }
        return r;
    }
    inline void v4_store(float* p, v4f a) {
        for (int i = 0; i < 4; ++i) {
            p[i] = a.v[i];
        }
    }
    inline v4f v4_splat(float x) {
        v4f r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = x;
        }
        return r;
    }
    inline v4f v4_mul(v4f a, v4f b) {
        v4f r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = a.v[i] * b.v[i];
        }
        return r;
    }
    inline v4f v4_add(v4f a, v4f b) {
        v4f r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = a.v[i] + b.v[i];
        }
        return r;
    }
    inline v4f v4_div(v4f a, v4f b) {
        v4f r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = a.v[i] / b.v[i];
        }
        return r;
    }
    inline v4f v4_round16(v4f a) {
        v4f r;
        for (int i = 0; i < 4; ++i) {
            r.v[i] = round_f16(a.v[i]);
        }
        return r;
    }
    inline v2d v4_lo_to_f64(v4f a) {
        v2d r;
        r.v[0] = (double) a.v[0];
        r.v[1] = (double) a.v[1];
        return r;
    }
    inline v2d v4_hi_to_f64(v4f a) {
        v2d r;
        r.v[0] = (double) a.v[2];
        r.v[1] = (double) a.v[3];
        return r;
    }
    inline v2d v2d_zero() {
        v2d r;
        r.v[0] = 0.0;
        r.v[1] = 0.0;
        return r;
    }
    inline v2d v2d_add(v2d a, v2d b) {
        v2d r;
        r.v[0] = a.v[0] + b.v[0];
        r.v[1] = a.v[1] + b.v[1];
        return r;
    }
    inline v4f v4_from_f64(v2d lo, v2d hi) {
        v4f r;
        r.v[0] = (float) lo.v[0];
        r.v[1] = (float) lo.v[1];
        r.v[2] = (float) hi.v[0];
        r.v[3] = (float) hi.v[1];
        return r;
    }
    inline v4f v4_zip_lo(v4f a, v4f b) {
        v4f r = { { a.v[0], b.v[0], a.v[1], b.v[1] } };
        return r;
    }
    inline v4f v4_zip_hi(v4f a, v4f b) {
        v4f r = { { a.v[2], b.v[2], a.v[3], b.v[3] } };
        return r;
    }
#endif

    // Fills the rounded FP16 window for one (channel, block) task.  Window
    // samples outside [0, T) replicate the edge sample exactly like the
    // baseline replicate_pad_1d; the interior is converted four samples at a
    // time with the same round-to-nearest-even FP32->FP16->FP32 conversion.
    inline void fill_window(float* xr,
                            const float* xc,
                            int64_t T,
                            int64_t base_first,
                            int pad,
                            int64_t win_len) {
        const int64_t raw_start = base_first - pad;
        int64_t i               = 0;
        if (raw_start < 0) {
            int64_t cnt = -raw_start;
            if (cnt > win_len) {
                cnt = win_len;
            }
            const float v = round_f16(xc[0]);
            for (; i < cnt; ++i) {
                xr[i] = v;
            }
        }
        int64_t mid_end = win_len;
        if (raw_start + win_len > T) {
            mid_end = T - raw_start;
            if (mid_end < i) {
                mid_end = i;
            }
        }
        if (i < mid_end) {
            const int64_t cnt = mid_end - i;
            const float* src  = xc + (raw_start + i);
            int64_t k         = 0;
            for (; k + 4 <= cnt; k += 4) {
                v4_store(xr + i + k, v4_round16(v4_load(src + k)));
            }
            for (; k < cnt; ++k) {
                xr[i + k] = round_f16(src[k]);
            }
            i = mid_end;
        }
        if (i < win_len) {
            const float v = round_f16(xc[T - 1]);
            for (; i < win_len; ++i) {
                xr[i] = v;
            }
        }
    }

    // Up-conv for one block: computes xblk[0..n) = scaled conv-transpose
    // outputs for j in [j0, j0+n).  Eight consecutive outputs are produced per
    // step: the even-offset group (j0+2t) and odd-offset group (j0+1+2t) use
    // the two reversed-filter parity tap sets, and their taps are contiguous
    // in the rounded window (tap bases advance by one per same-parity step).
    // Each output keeps the original per-tap order: FP32 product, exact
    // widening to double, ascending accumulation, FP32 cast, then scale.
    template <int MM>
    inline void upconv_block_m(float* xblk,
                               const float* xr,
                               int64_t n,
                               int64_t j0,
                               int K,
                               int pad_left,
                               int64_t base_first,
                               const float wf[2][kMaxTaps],
                               float scale) {
        const v4f vscale = v4_splat(scale);
        const int par_a  = (int) (((K - 1) ^ (pad_left + j0)) & 1);
        const float* wa  = wf[par_a];
        const float* wb  = wf[par_a ^ 1];
        int64_t ba       = tap_base(K, pad_left, j0) - base_first;
        int64_t bb       = tap_base(K, pad_left, j0 + 1) - base_first;
        int64_t g        = 0;
        for (; g + 8 <= n; g += 8) {
            const float* pa = xr + ba;
            const float* pb = xr + bb;
            v2d a0 = v2d_zero(), a1 = v2d_zero(), b0 = v2d_zero(), b1 = v2d_zero();
            for (int m = 0; m < MM; ++m) {
                const v4f wa_m = v4_splat(wa[m]);
                const v4f wb_m = v4_splat(wb[m]);
                const v4f pra  = v4_mul(v4_load(pa + m), wa_m);
                const v4f prb  = v4_mul(v4_load(pb + m), wb_m);
                a0             = v2d_add(a0, v4_lo_to_f64(pra));
                a1             = v2d_add(a1, v4_hi_to_f64(pra));
                b0             = v2d_add(b0, v4_lo_to_f64(prb));
                b1             = v2d_add(b1, v4_hi_to_f64(prb));
            }
            const v4f ra = v4_from_f64(a0, a1);
            const v4f rb = v4_from_f64(b0, b1);
            v4_store(xblk + g, v4_mul(v4_zip_lo(ra, rb), vscale));
            v4_store(xblk + g + 4, v4_mul(v4_zip_hi(ra, rb), vscale));
            ba += 4;
            bb += 4;
        }
        for (int64_t j = j0 + g; j < j0 + n; ++j) {
            const int par    = (int) (((K - 1) ^ (pad_left + j)) & 1);
            const float* w   = wf[par];
            const int64_t of = tap_base(K, pad_left, j) - base_first;
            double s         = 0.0;
            for (int m = 0; m < MM; ++m) {
                const float pv = xr[of + m] * w[m];
                s += (double) pv;
            }
            xblk[j - j0] = (float) s * scale;
        }
    }

    inline void upconv_block(float* xblk,
                             const float* xr,
                             int64_t n,
                             int64_t j0,
                             int K,
                             int M,
                             int pad_left,
                             int64_t base_first,
                             const float wf[2][kMaxTaps],
                             float scale) {
        switch (M) {
            case 2: upconv_block_m<2>(xblk, xr, n, j0, K, pad_left, base_first, wf, scale); break;
            case 3: upconv_block_m<3>(xblk, xr, n, j0, K, pad_left, base_first, wf, scale); break;
            case 4: upconv_block_m<4>(xblk, xr, n, j0, K, pad_left, base_first, wf, scale); break;
            case 5: upconv_block_m<5>(xblk, xr, n, j0, K, pad_left, base_first, wf, scale); break;
            case 6: upconv_block_m<6>(xblk, xr, n, j0, K, pad_left, base_first, wf, scale); break;
            case 7: upconv_block_m<7>(xblk, xr, n, j0, K, pad_left, base_first, wf, scale); break;
            default:
                GGML_ASSERT(false);
                break;
        }
    }

    inline void snake_apply(float* out,
                            const float* in,
                            int64_t n,
                            float alpha,
                            float beta,
                            float eps,
                            bool div_recip) {
        const float denom = beta + eps;
        const v4f valpha  = v4_splat(alpha);
        int64_t i         = 0;
        if (div_recip) {
            const float recip = 1.0f / denom;
            const v4f vrecip = v4_splat(recip);
            for (; i + 8 <= n; i += 8) {
                const v4f y0 = v4_load(in + i);
                const v4f y1 = v4_load(in + i + 4);
                float zb[8];
                v4_store(zb, v4_mul(y0, valpha));
                v4_store(zb + 4, v4_mul(y1, valpha));
                float sb[8];
                sb[0] = sinf(zb[0]);
                sb[1] = sinf(zb[1]);
                sb[2] = sinf(zb[2]);
                sb[3] = sinf(zb[3]);
                sb[4] = sinf(zb[4]);
                sb[5] = sinf(zb[5]);
                sb[6] = sinf(zb[6]);
                sb[7] = sinf(zb[7]);
                const v4f s0 = v4_load(sb);
                const v4f s1 = v4_load(sb + 4);
                const v4f q0 = v4_mul(v4_mul(s0, s0), vrecip);
                const v4f q1 = v4_mul(v4_mul(s1, s1), vrecip);
                v4_store(out + i, v4_add(y0, q0));
                v4_store(out + i + 4, v4_add(y1, q1));
            }
            for (; i < n; ++i) {
                const float xv = in[i];
                const float z  = xv * alpha;
                const float sv = sinf(z);
                const float s2 = sv * sv;
                const float q  = s2 * recip;
                out[i]         = xv + q;
            }
        } else {
            const v4f vdenom = v4_splat(denom);
            for (; i + 8 <= n; i += 8) {
                const v4f y0 = v4_load(in + i);
                const v4f y1 = v4_load(in + i + 4);
                float zb[8];
                v4_store(zb, v4_mul(y0, valpha));
                v4_store(zb + 4, v4_mul(y1, valpha));
                float sb[8];
                sb[0] = sinf(zb[0]);
                sb[1] = sinf(zb[1]);
                sb[2] = sinf(zb[2]);
                sb[3] = sinf(zb[3]);
                sb[4] = sinf(zb[4]);
                sb[5] = sinf(zb[5]);
                sb[6] = sinf(zb[6]);
                sb[7] = sinf(zb[7]);
                const v4f s0 = v4_load(sb);
                const v4f s1 = v4_load(sb + 4);
                const v4f q0 = v4_div(v4_mul(s0, s0), vdenom);
                const v4f q1 = v4_div(v4_mul(s1, s1), vdenom);
                v4_store(out + i, v4_add(y0, q0));
                v4_store(out + i + 4, v4_add(y1, q1));
            }
            for (; i < n; ++i) {
                const float xv = in[i];
                const float z  = xv * alpha;
                const float sv = sinf(z);
                const float s2 = sv * sv;
                const float q  = s2 / denom;
                out[i]         = xv + q;
            }
        }
    }

    inline void compute(ggml_tensor* dst, int ith, int nth, void* userdata) {
        (void) userdata;
        Params prm_val;
        std::memcpy(&prm_val, reinterpret_cast<const char*>(dst->op_params) + kOpParamsOffset, sizeof(prm_val));
        const Params* prm     = &prm_val;
        const ggml_tensor* f  = dst->src[0];
        const ggml_tensor* x  = dst->src[1];
        const ggml_tensor* a  = dst->src[2];
        const ggml_tensor* b  = dst->src[3];

        const int K        = prm->kernel_size;
        const int M        = K / 2;
        const int pad      = prm->pad;
        const int pad_left = prm->pad_left;
        const float scale  = static_cast<float>(prm->stride);

        const int64_t T    = x->ne[0];
        const int64_t C    = x->ne[1];
        const int64_t Tout = dst->ne[0];

        const float* fdata = static_cast<const float*>(f->data);
        const char* xbase  = static_cast<const char*>(x->data);
        const size_t x_nb1 = x->nb[1];
        const char* abase  = static_cast<const char*>(a->data);
        const size_t a_nb0 = a->nb[0];
        const char* bbase  = static_cast<const char*>(b->data);
        const size_t b_nb0 = b->nb[0];
        char* dbase        = static_cast<char*>(dst->data);
        const size_t d_nb1 = dst->nb[1];

        float wf[2][kMaxTaps];
        for (int par = 0; par < 2; ++par) {
            for (int m = 0; m < M; ++m) {
                const int k = par + 2 * m;
                wf[par][m]  = round_f16(fdata[K - 1 - k]);
            }
        }

        const int64_t nblk  = (Tout + kBlock - 1) / kBlock;
        const int64_t total = C * nblk;
        float xr[kMaxWindow];
        float xblk[kBlock];

        for (int64_t u = ith; u < total; u += nth) {
            const int64_t c  = u / nblk;
            const int64_t bq = u % nblk;
            const int64_t j0 = bq * kBlock;
            const int64_t j1 = j0 + kBlock < Tout ? j0 + kBlock : Tout;
            const int64_t base_first = tap_base(K, pad_left, j0);
            const int64_t base_last  = tap_base(K, pad_left, j1 - 1);
            const int64_t win_len    = base_last - base_first + M;
            GGML_ASSERT(win_len > 0 && win_len <= kMaxWindow);
            const float* xc = reinterpret_cast<const float*>(xbase + static_cast<size_t>(c) * x_nb1);
            fill_window(xr, xc, T, base_first, pad, win_len);
            upconv_block(xblk, xr, j1 - j0, j0, K, M, pad_left, base_first, wf, scale);
            float* out = reinterpret_cast<float*>(dbase + static_cast<size_t>(c) * d_nb1) + j0;
            const float alpha_c = *reinterpret_cast<const float*>(abase + static_cast<size_t>(c) * a_nb0);
            const float beta_c  = *reinterpret_cast<const float*>(bbase + static_cast<size_t>(c) * b_nb0);
            snake_apply(out, xblk, j1 - j0, alpha_c, beta_c, prm->eps, prm->div_recip != 0);
        }
    }

    inline ggml_tensor* build(ggml_context* ctx,
                              ggml_tensor* x,
                              ggml_tensor* filter,
                              ggml_tensor* alpha,
                              ggml_tensor* beta,
                              const Params& params) {
        const int64_t T = x->ne[0];
        const int64_t C = x->ne[1];
        ggml_tensor* args[4] = {filter, x, alpha, beta};
        ggml_tensor* out = ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * T, C, 1, 1, args, 4, compute, GGML_N_TASKS_MAX, nullptr);
        if (out != nullptr) {
            std::memcpy(reinterpret_cast<char*>(out->op_params) + kOpParamsOffset, &params, sizeof(params));
        }
        return out;
    }

}  // namespace audio_upconv_fused

#undef SD_AUDIO_ACT_NEON

#endif  // __SD_MODEL_VAE_AUDIO_UPCONV_FUSED_HPP__
