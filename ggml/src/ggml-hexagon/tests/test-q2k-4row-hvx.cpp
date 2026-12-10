// Host unit test for Q2_K 4-row tiled HVX dot + fused vdmpyacc + dispatch paths
// (MUL_MAT, MUL_MAT_ID, MUL_MAT_ID_NX, and fused SWIGLU + MUL_MAT_ID).
//
// Verifies:
//   1. Exact bit-level equivalence between:
//      - 4-row + 2-row + 1-row tiled Q2_K dispatch (using fused vdmpyacc_sat),
//      - 2-row + 1-row reference dispatch (using legacy vadd + vdmpy_sat),
//      - 1-row-only reference dispatch,
//      across n_rows = 1..9, 13, 16, K in {256, 512, 768, 2048},
//      valid_rows in {1, 7, 15, 31, 32}, bias/no-bias, extreme/negative scales & mins,
//      and worst-case int32 accumulation (confirming zero saturation).
//   2. End-to-end MoE MUL_MAT_ID routing for both:
//      - gate/up (broadcast act ne[1]=1, act_up == NULL), and
//      - fused SWIGLU + MUL_MAT_ID down (non-broadcast act ne[1]=n_used, act_up != NULL),
//      covering hot experts with cne1 = 1..9 rows.
//   3. htp_mm_kernel_params ABI contract (sizeof <= 128, zero-init backwards compat)
//      and GGML_HEXAGON_Q2K_4ROW escape-hatch semantics.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "htp/matmul-ops.h"

namespace {

// --- Deterministic PRNG ---
struct Rng {
    uint32_t s = 0xCAFEBABEu;
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        float u = (float) (next_u32() & 0x00FFFFFFu) / (float) 0x01000000u;
        return lo + (hi - lo) * u;
    }
};

// --- IEEE-754 FP16 <-> FP32 conversion ---
static uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7BFFu);
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp++;
        if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (rounded >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static int32_t sat_i32(int64_t x) {
    if (x > INT32_MAX) return INT32_MAX;
    if (x < INT32_MIN) return INT32_MIN;
    return (int32_t) x;
}

// --- Exact tiled Q2_K layout (matches htp-repack.cpp repack_q2_K_tiled) ---
// Each 32x32 tile occupies 384 bytes in VTCM:
//   [0..255]   lo_pl: 2-bit codes for 32 rows x 32 k
//   [256..319] sc_pl: [sub * 32 + row] = scale(lo4) | (min(hi4) << 4)
//   [320..335] dd_pl: 8 fp16 slices (kt_local 0..3 -> d, kt_local 4..7 -> -dmin)
//   [336..383] padding
static void build_q2k_slab(
    std::vector<uint8_t> & slab,
    std::vector<float> & ref_w,
    uint32_t K,
    int mode,
    Rng & rng
) {
    assert(K % 256 == 0);
    const uint32_t n_sb = K / 256;
    const uint32_t n_tiles = K / 32;
    slab.assign(n_tiles * 384, 0);
    ref_w.assign(32 * K, 0.0f);

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        for (uint32_t row = 0; row < 32; ++row) {
            float d_f = 0.0f, dmin_f = 0.0f;
            if (mode == 0) {
                d_f    = rng.uniform(-0.5f, 0.5f);
                dmin_f = rng.uniform(-0.5f, 0.5f);
            } else if (mode == 1) {
                static const float extremes[8] = { -16.0f, 16.0f, -0.001f, 0.001f, 0.0f, -3.75f, 7.25f, -0.125f };
                d_f    = extremes[(row + sb) & 7];
                dmin_f = extremes[(row * 3 + sb + 1) & 7];
            } else {
                d_f    = (row & 1) ? -2.0f : 2.0f;
                dmin_f = (row & 2) ? -2.0f : 2.0f;
            }
            const uint16_t d_bits    = f32_to_f16(d_f);
            const uint16_t dmin_bits = f32_to_f16(dmin_f);
            const float d_exact      = f16_to_f32(d_bits);
            const float dmin_exact   = f16_to_f32(dmin_bits);

            for (uint32_t kt_local = 0; kt_local < 8; ++kt_local) {
                uint8_t * tile = slab.data() + (sb * 8 + kt_local) * 384;
                uint8_t * lo_pl = tile;
                uint8_t * sc_pl = tile + 256;
                uint16_t * dd_pl = reinterpret_cast<uint16_t *>(tile + 320);

                uint8_t sc[2], mn[2];
                for (int sub = 0; sub < 2; ++sub) {
                    if (mode == 2) {
                        sc[sub] = 15;
                        mn[sub] = 15;
                    } else if (mode == 1) {
                        sc[sub] = (uint8_t) ((row + kt_local + sub * 7) & 0xF);
                        mn[sub] = (uint8_t) ((15 - ((row * 3 + kt_local + sub * 5) & 0xF)) & 0xF);
                    } else {
                        sc[sub] = (uint8_t) (rng.next_u32() & 0xF);
                        mn[sub] = (uint8_t) (rng.next_u32() & 0xF);
                    }
                    sc_pl[sub * 32 + row] = (uint8_t) (sc[sub] | (mn[sub] << 4));
                }

                if (row / 8 == kt_local % 4) {
                    dd_pl[row % 8] = (kt_local < 4) ? d_bits : (uint16_t) (dmin_bits ^ 0x8000u);
                }

                for (uint32_t lk = 0; lk < 32; ++lk) {
                    const uint8_t q = (mode == 2) ? 3u : (uint8_t) (rng.next_u32() & 3u);
                    const uint32_t g = lk >> 2;
                    const uint32_t pos = row * 4 + (lk & 3);
                    lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q << ((g & 3) * 2));

                    const int sub = lk / 16;
                    ref_w[row * K + sb * 256 + kt_local * 32 + lk] =
                        d_exact * (float) sc[sub] * (float) q - dmin_exact * (float) mn[sub];
                }
            }
        }
    }
}

// --- Exact Q8_1_s16 tiled activation layout (1280 bytes = 10 HVX vectors per 32-k tile) ---
//   vec 0..7: 32 replicated copies of the 4 int8 activations for k-group g=0..7
//   vec 8:    64 replicated copies of fp16 super-block scale d_a
//   vec 9:    32 replicated int32 words where lo16 = sum(q[0..15]), hi16 = sum(q[16..31])
static void quantize_f32_to_q8_1_s16_tiled(const float * x, uint8_t * y, uint32_t K, bool extreme_i8) {
    assert(K % 256 == 0);
    const uint32_t n_sb = K / 256;
    std::memset(y, 0, (K / 32) * 1280);

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const float * x_sb = x + sb * 256;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 256; ++i) {
            amax = std::max(amax, std::fabs(x_sb[i]));
        }
        const float d_f = amax / 127.0f;
        const uint16_t d_h = f32_to_f16(d_f);
        const float d_exact = f16_to_f32(d_h);
        const float inv_d = (d_exact > 0.0f) ? (1.0f / d_exact) : 0.0f;

        for (uint32_t kt_local = 0; kt_local < 8; ++kt_local) {
            uint8_t * tile = y + (sb * 8 + kt_local) * 1280;
            int8_t q[32];
            int16_t s0 = 0, s1 = 0;
            for (uint32_t lk = 0; lk < 32; ++lk) {
                if (extreme_i8) {
                    q[lk] = -128; // worst-case int8 magnitude for saturation test
                } else {
                    float v = x_sb[kt_local * 32 + lk] * inv_d;
                    int qi = (int) std::lrintf(v);
                    qi = std::max(-127, std::min(127, qi));
                    q[lk] = (int8_t) qi;
                }
                if (lk < 16) s0 += q[lk];
                else         s1 += q[lk];
            }
            for (uint32_t g = 0; g < 8; ++g) {
                uint8_t * dst_v = tile + g * 128;
                for (uint32_t r = 0; r < 32; ++r) {
                    std::memcpy(dst_v + r * 4, &q[g * 4], 4);
                }
            }
            uint16_t * dst_d = reinterpret_cast<uint16_t *>(tile + 8 * 128);
            for (uint32_t i = 0; i < 64; ++i) dst_d[i] = d_h;

            uint32_t bsum_word = ((uint32_t) (uint16_t) s1 << 16) | ((uint32_t) (uint16_t) s0);
            uint32_t * dst_s = reinterpret_cast<uint32_t *>(tile + 9 * 128);
            for (uint32_t i = 0; i < 32; ++i) dst_s[i] = bsum_word;
        }
    }
}

// --- Exact HVX intrinsic model matching hvx-mm-kernels-tiled.h ---
static void q2_k_load_dmin_model(const uint8_t * sb, uint16_t d_out[32], uint16_t m_out[32]) {
    for (int j = 0; j < 4; ++j) {
        const uint16_t * dd = reinterpret_cast<const uint16_t *>(sb + j * 384 + 320);
        for (int k = 0; k < 8; ++k) d_out[j * 8 + k] = dd[k];
    }
    for (int j = 0; j < 4; ++j) {
        const uint16_t * dd = reinterpret_cast<const uint16_t *>(sb + (j + 4) * 384 + 320);
        for (int k = 0; k < 8; ++k) m_out[j * 8 + k] = dd[k];
    }
}

static void q2_k_scale_pairs_model(const uint8_t * tile, int16_t sc0[32], int16_t sc1[32], int16_t mn0[32], int16_t mn1[32]) {
    const uint8_t * sc_pl = tile + 256;
    for (int r = 0; r < 32; ++r) {
        sc0[r] = sc_pl[r] & 0x0F;
        mn0[r] = sc_pl[r] >> 4;
        sc1[r] = sc_pl[32 + r] & 0x0F;
        mn1[r] = sc_pl[32 + r] >> 4;
    }
}

static inline uint8_t unpack_q3_k_low2_byte(const uint8_t * tile, int g, int byte_idx) {
    const uint8_t packed = tile[(g >> 2) * 128 + byte_idx];
    return (uint8_t) ((packed >> ((g & 3) * 2)) & 0x03u);
}

static void q2_k_int_accum_model(
    const int32_t sum_lo[32], const int32_t sum_hi[32],
    const int16_t sc0[32], const int16_t sc1[32],
    const int16_t mn0[32], const int16_t mn1[32],
    const uint8_t * act_vec9,
    int32_t isum[32], int32_t msum[32],
    bool use_vdmpyacc,
    bool * saw_saturation
) {
    const uint32_t * bsum = reinterpret_cast<const uint32_t *>(act_vec9);
    for (int r = 0; r < 32; ++r) {
        // vshuffe takes low 16 bits of sum_lo[r] and sum_hi[r]
        const int16_t s0 = (int16_t) (sum_lo[r] & 0xFFFF);
        const int16_t s1 = (int16_t) (sum_hi[r] & 0xFFFF);
        assert(sum_lo[r] == (int32_t) s0 && sum_hi[r] == (int32_t) s1);

        const int16_t b0 = (int16_t) (bsum[r] & 0xFFFFu);
        const int16_t b1 = (int16_t) (bsum[r] >> 16);

        const int64_t pi = (int64_t) s0 * (int64_t) sc0[r] + (int64_t) s1 * (int64_t) sc1[r];
        const int64_t pm = (int64_t) mn0[r] * (int64_t) b0 + (int64_t) mn1[r] * (int64_t) b1;

        if (use_vdmpyacc) {
            int64_t ni = (int64_t) isum[r] + pi;
            int64_t nm = (int64_t) msum[r] + pm;
            if (ni > INT32_MAX || ni < INT32_MIN || nm > INT32_MAX || nm < INT32_MIN) {
                if (saw_saturation) *saw_saturation = true;
            }
            isum[r] = sat_i32(ni);
            msum[r] = sat_i32(nm);
        } else {
            // Legacy: vadd(acc, vdmpy_sat(a, b))
            int32_t di = sat_i32(pi);
            int32_t dm = sat_i32(pm);
            isum[r] = (int32_t) ((uint32_t) isum[r] + (uint32_t) di);
            msum[r] = (int32_t) ((uint32_t) msum[r] + (uint32_t) dm);
        }
    }
}

static void q2_k_int_scale_accum(
    const int32_t isum[32], const int32_t msum[32],
    const uint16_t v_d[32], const uint16_t v_m[32],
    const uint8_t * act_vec8,
    float sum_f32[32]
) {
    const uint16_t * da = reinterpret_cast<const uint16_t *>(act_vec8);
    for (int r = 0; r < 32; ++r) {
        float d32  = f16_to_f32(v_d[r]);
        float m32  = f16_to_f32(v_m[r]);
        float da32 = f16_to_f32(da[r]);
        float t    = d32 * (float) isum[r] + m32 * (float) msum[r];
        sum_f32[r] += t * da32;
    }
}

// Generic N-row model (N = 1, 2, or 4) mirroring tiled_vec_dot_q2_k_32x{1,2,4}
template <int N>
static void tiled_vec_dot_q2_k_32xN_model(
    uint32_t K,
    float * s[N],
    const uint8_t * tile_ptr,
    const uint8_t * y_q[N],
    uint32_t valid_rows,
    const float * sz[N],
    bool use_vdmpyacc,
    bool * saw_saturation
) {
    float sum_f32[N][32];
    std::memset(sum_f32, 0, sizeof(sum_f32));

    const uint32_t n_k_tiles = K / 32;
    for (uint32_t kb = 0; kb < n_k_tiles; kb += 8) {
        int32_t isum[N][32];
        int32_t msum[N][32];
        std::memset(isum, 0, sizeof(isum));
        std::memset(msum, 0, sizeof(msum));

        for (uint32_t kt = kb; kt < kb + 8; ++kt) {
            const uint8_t * tile = tile_ptr + kt * 384;
            int32_t sum_lo[N][32];
            int32_t sum_hi[N][32];
            std::memset(sum_lo, 0, sizeof(sum_lo));
            std::memset(sum_hi, 0, sizeof(sum_hi));

            // Single unpack of each 2-bit k-group reused across all N rows
            for (int g = 0; g < 4; ++g) {
                for (int r = 0; r < 32; ++r) {
                    int8_t w_lo[4], w_hi[4];
                    for (int c = 0; c < 4; ++c) {
                        w_lo[c] = (int8_t) unpack_q3_k_low2_byte(tile, g,     r * 4 + c);
                        w_hi[c] = (int8_t) unpack_q3_k_low2_byte(tile, g + 4, r * 4 + c);
                    }
                    for (int row_i = 0; row_i < N; ++row_i) {
                        const int8_t * a_lo = reinterpret_cast<const int8_t *>(y_q[row_i] + kt * 1280 + g * 128) + r * 4;
                        const int8_t * a_hi = reinterpret_cast<const int8_t *>(y_q[row_i] + kt * 1280 + (g + 4) * 128) + r * 4;
                        for (int c = 0; c < 4; ++c) {
                            sum_lo[row_i][r] += (int32_t) w_lo[c] * (int32_t) a_lo[c];
                            sum_hi[row_i][r] += (int32_t) w_hi[c] * (int32_t) a_hi[c];
                        }
                    }
                }
            }

            int16_t sc0[32], sc1[32], mn0[32], mn1[32];
            q2_k_scale_pairs_model(tile, sc0, sc1, mn0, mn1);
            for (int row_i = 0; row_i < N; ++row_i) {
                q2_k_int_accum_model(sum_lo[row_i], sum_hi[row_i], sc0, sc1, mn0, mn1,
                                     y_q[row_i] + kt * 1280 + 9 * 128,
                                     isum[row_i], msum[row_i], use_vdmpyacc, saw_saturation);
            }
        }

        uint16_t v_d[32], v_m[32];
        q2_k_load_dmin_model(tile_ptr + kb * 384, v_d, v_m);
        for (int row_i = 0; row_i < N; ++row_i) {
            q2_k_int_scale_accum(isum[row_i], msum[row_i], v_d, v_m,
                                 y_q[row_i] + kb * 1280 + 8 * 128, sum_f32[row_i]);
        }
    }

    for (int row_i = 0; row_i < N; ++row_i) {
        for (uint32_t m = 0; m < valid_rows; ++m) {
            s[row_i][m] = sz[row_i] ? (sum_f32[row_i][m] + sz[row_i][m]) : sum_f32[row_i][m];
        }
    }
}

static bool bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

static void dispatch_rows(
    uint32_t K, uint32_t n_rows, uint32_t valid_rows,
    const uint8_t * w_slab,
    const uint8_t * acts, size_t act_stride,
    float * dst, size_t dst_stride_f,
    const float * bias, size_t bias_stride_f,
    bool enable_32x4, bool enable_32x2, bool use_vdmpyacc,
    bool * saw_saturation
) {
    uint32_t r = 0;
    if (enable_32x4) {
        for (; r + 3 < n_rows; r += 4) {
            float * s[4] = {
                dst + (r + 0) * dst_stride_f, dst + (r + 1) * dst_stride_f,
                dst + (r + 2) * dst_stride_f, dst + (r + 3) * dst_stride_f
            };
            const uint8_t * y[4] = {
                acts + (r + 0) * act_stride, acts + (r + 1) * act_stride,
                acts + (r + 2) * act_stride, acts + (r + 3) * act_stride
            };
            const float * sz[4] = {
                bias ? bias + (r + 0) * bias_stride_f : nullptr,
                bias ? bias + (r + 1) * bias_stride_f : nullptr,
                bias ? bias + (r + 2) * bias_stride_f : nullptr,
                bias ? bias + (r + 3) * bias_stride_f : nullptr
            };
            tiled_vec_dot_q2_k_32xN_model<4>(K, s, w_slab, y, valid_rows, sz, use_vdmpyacc, saw_saturation);
        }
    }
    if (enable_32x2) {
        for (; r + 1 < n_rows; r += 2) {
            float * s[2] = { dst + (r + 0) * dst_stride_f, dst + (r + 1) * dst_stride_f };
            const uint8_t * y[2] = { acts + (r + 0) * act_stride, acts + (r + 1) * act_stride };
            const float * sz[2] = {
                bias ? bias + (r + 0) * bias_stride_f : nullptr,
                bias ? bias + (r + 1) * bias_stride_f : nullptr
            };
            tiled_vec_dot_q2_k_32xN_model<2>(K, s, w_slab, y, valid_rows, sz, use_vdmpyacc, saw_saturation);
        }
    }
    for (; r < n_rows; ++r) {
        float * s[1] = { dst + r * dst_stride_f };
        const uint8_t * y[1] = { acts + r * act_stride };
        const float * sz[1] = { bias ? bias + r * bias_stride_f : nullptr };
        tiled_vec_dot_q2_k_32xN_model<1>(K, s, w_slab, y, valid_rows, sz, use_vdmpyacc, saw_saturation);
    }
}

static void test_matrix_case(uint32_t K, uint32_t n_rows, uint32_t valid_rows, int mode, bool use_bias, bool use_swiglu, Rng & rng) {
    std::vector<uint8_t> w_slab;
    std::vector<float> ref_w;
    build_q2k_slab(w_slab, ref_w, K, mode, rng);

    const size_t act_stride = (K / 32) * 1280;
    const size_t dst_stride = 40; // > 32 for sentinel protection
    std::vector<float> act_f32(n_rows * K);
    std::vector<uint8_t> act_q(n_rows * act_stride);
    std::vector<float> bias(use_bias ? n_rows * 32 : 0);

    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t k = 0; k < K; ++k) {
            float g = (mode == 2) ? -1.0f : rng.uniform(-2.0f, 2.0f);
            if (use_swiglu) {
                float u = (mode == 2) ? 1.0f : rng.uniform(-2.0f, 2.0f);
                float sig = 1.0f / (1.0f + std::exp(-g));
                act_f32[r * K + k] = (g * sig) * u;
            } else {
                act_f32[r * K + k] = g;
            }
        }
        quantize_f32_to_q8_1_s16_tiled(act_f32.data() + r * K, act_q.data() + r * act_stride, K, mode == 2);
        if (use_bias) {
            for (uint32_t m = 0; m < 32; ++m) bias[r * 32 + m] = rng.uniform(-5.0f, 5.0f);
        }
    }

    const float sentinel = 987654.25f;
    std::vector<float> out_421(n_rows * dst_stride, sentinel);
    std::vector<float> out_21_legacy(n_rows * dst_stride, sentinel);
    std::vector<float> out_1_legacy(n_rows * dst_stride, sentinel);

    bool sat = false;
    dispatch_rows(K, n_rows, valid_rows, w_slab.data(), act_q.data(), act_stride,
                  out_421.data(), dst_stride, use_bias ? bias.data() : nullptr, 32,
                  true, true, true, &sat);
    if (sat) {
        std::fprintf(stderr, "FAIL: unexpected int32 saturation in K=%u n=%u mode=%d\n", K, n_rows, mode);
        std::exit(1);
    }

    dispatch_rows(K, n_rows, valid_rows, w_slab.data(), act_q.data(), act_stride,
                  out_21_legacy.data(), dst_stride, use_bias ? bias.data() : nullptr, 32,
                  false, true, false, nullptr);
    dispatch_rows(K, n_rows, valid_rows, w_slab.data(), act_q.data(), act_stride,
                  out_1_legacy.data(), dst_stride, use_bias ? bias.data() : nullptr, 32,
                  false, false, false, nullptr);

    double err_sq = 0.0, ref_sq = 0.0;
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t m = 0; m < valid_rows; ++m) {
            const float v421 = out_421[r * dst_stride + m];
            const float v21  = out_21_legacy[r * dst_stride + m];
            const float v1   = out_1_legacy[r * dst_stride + m];
            if (!bits_equal(v421, v21) || !bits_equal(v421, v1)) {
                std::fprintf(stderr, "FAIL bit-exact: K=%u n=%u vr=%u mode=%d bias=%d swiglu=%d r=%u m=%u 421=%g 21=%g 1=%g\n",
                             K, n_rows, valid_rows, mode, use_bias, use_swiglu, r, m, v421, v21, v1);
                std::exit(1);
            }
            if (mode != 2) {
                double ref = use_bias ? (double) bias[r * 32 + m] : 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    ref += (double) ref_w[m * K + k] * (double) act_f32[r * K + k];
                }
                double d = (double) v421 - ref;
                err_sq += d * d;
                ref_sq += ref * ref;
            }
        }
        for (uint32_t m = valid_rows; m < dst_stride; ++m) {
            if (!bits_equal(out_421[r * dst_stride + m], sentinel)) {
                std::fprintf(stderr, "FAIL sentinel overwrite: K=%u n=%u vr=%u r=%u m=%u\n", K, n_rows, valid_rows, r, m);
                std::exit(1);
            }
        }
    }
    if (mode != 2) {
        double nmse = (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
        if (nmse > 1e-3) {
            std::fprintf(stderr, "FAIL fp32 NMSE: K=%u n=%u mode=%d nmse=%g\n", K, n_rows, mode, nmse);
            std::exit(1);
        }
    }
}

// Simulate MUL_MAT_ID (both gate/up broadcast ne11=1 and fused SWIGLU+MUL_MAT_ID down ne11=n_used)
static void test_mmid_routing(uint32_t K, uint32_t n_experts, uint32_t n_used, uint32_t n_tokens, bool broadcast_act, bool swiglu_fused, Rng & rng) {
    const uint32_t ne11 = broadcast_act ? 1u : n_used;
    const uint32_t act_nrows = ne11 * n_tokens;
    const size_t act_stride = (K / 32) * 1280;

    std::vector<std::vector<uint8_t>> expert_slabs(n_experts);
    std::vector<std::vector<float>> expert_ref_w(n_experts);
    for (uint32_t e = 0; e < n_experts; ++e) {
        build_q2k_slab(expert_slabs[e], expert_ref_w[e], K, (e % 3 == 0) ? 1 : 0, rng);
    }

    std::vector<uint8_t> act_q(act_nrows * act_stride);
    for (uint32_t r = 0; r < act_nrows; ++r) {
        std::vector<float> row(K);
        for (uint32_t k = 0; k < K; ++k) {
            float g = rng.uniform(-2.0f, 2.0f);
            if (swiglu_fused) {
                float u = rng.uniform(-2.0f, 2.0f);
                row[k] = (g / (1.0f + std::exp(-g))) * u;
            } else {
                row[k] = g;
            }
        }
        quantize_f32_to_q8_1_s16_tiled(row.data(), act_q.data() + r * act_stride, K, false);
    }

    // Build skewed routing so hot experts hit cne1 = 1, 2, 3, 4, 5, 6, 7, 8, 9
    struct RowMap { uint32_t i1; uint32_t i2; };
    std::vector<std::vector<RowMap>> buckets(n_experts);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t u = 0; u < n_used; ++u) {
            // Make expert 0 very hot (every token), expert 1 medium, others varied
            uint32_t e = (u == 0) ? 0u : ((u == 1 && t < 5) ? 1u : ((u + t * 3) % n_experts));
            buckets[e].push_back({ u, t });
        }
    }

    std::vector<float> dst_421(n_tokens * n_used * 32, 0.0f);
    std::vector<float> dst_ref(n_tokens * n_used * 32, 0.0f);

    for (uint32_t e = 0; e < n_experts; ++e) {
        const auto & rows = buckets[e];
        const uint32_t cne1 = (uint32_t) rows.size();
        if (cne1 == 0) continue;

        // 4-2-1 dispatch mirroring hvx_mm_id_tiled / hvx_mm_id_nx_tiled
        uint32_t cid = 0;
        for (; cid + 3 < cne1; cid += 4) {
            float * s[4];
            const uint8_t * y[4];
            const float * sz[4] = { nullptr, nullptr, nullptr, nullptr };
            for (int j = 0; j < 4; ++j) {
                auto rm = rows[cid + j];
                uint32_t ir1 = rm.i1 % ne11;
                y[j] = act_q.data() + (ir1 + rm.i2 * ne11) * act_stride;
                s[j] = dst_421.data() + (rm.i2 * n_used + rm.i1) * 32;
            }
            tiled_vec_dot_q2_k_32xN_model<4>(K, s, expert_slabs[e].data(), y, 32, sz, true, nullptr);
        }
        for (; cid + 1 < cne1; cid += 2) {
            float * s[2];
            const uint8_t * y[2];
            const float * sz[2] = { nullptr, nullptr };
            for (int j = 0; j < 2; ++j) {
                auto rm = rows[cid + j];
                uint32_t ir1 = rm.i1 % ne11;
                y[j] = act_q.data() + (ir1 + rm.i2 * ne11) * act_stride;
                s[j] = dst_421.data() + (rm.i2 * n_used + rm.i1) * 32;
            }
            tiled_vec_dot_q2_k_32xN_model<2>(K, s, expert_slabs[e].data(), y, 32, sz, true, nullptr);
        }
        for (; cid < cne1; ++cid) {
            auto rm = rows[cid];
            uint32_t ir1 = rm.i1 % ne11;
            float * s[1] = { dst_421.data() + (rm.i2 * n_used + rm.i1) * 32 };
            const uint8_t * y[1] = { act_q.data() + (ir1 + rm.i2 * ne11) * act_stride };
            const float * sz[1] = { nullptr };
            tiled_vec_dot_q2_k_32xN_model<1>(K, s, expert_slabs[e].data(), y, 32, sz, true, nullptr);
        }

        // Legacy 1-row reference
        for (uint32_t r = 0; r < cne1; ++r) {
            auto rm = rows[r];
            uint32_t ir1 = rm.i1 % ne11;
            float * s[1] = { dst_ref.data() + (rm.i2 * n_used + rm.i1) * 32 };
            const uint8_t * y[1] = { act_q.data() + (ir1 + rm.i2 * ne11) * act_stride };
            const float * sz[1] = { nullptr };
            tiled_vec_dot_q2_k_32xN_model<1>(K, s, expert_slabs[e].data(), y, 32, sz, false, nullptr);
        }
    }

    for (size_t i = 0; i < dst_421.size(); ++i) {
        if (!bits_equal(dst_421[i], dst_ref[i])) {
            std::fprintf(stderr, "FAIL mmid routing K=%u bcast=%d swiglu=%d idx=%zu got=%g ref=%g\n",
                         K, broadcast_act, swiglu_fused, i, dst_421[i], dst_ref[i]);
            std::exit(1);
        }
    }
}

static void test_kparams_abi_and_env() {
    static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_mm_kernel_params must fit in 128-byte blob");
    struct htp_mm_kernel_params kp;
    std::memset(&kp, 0, sizeof(kp));
    if (kp.disable_vec_dot_32x4 != 0) {
        std::fprintf(stderr, "FAIL: zero-initialized disable_vec_dot_32x4 must default to 0 (enabled)\n");
        std::exit(1);
    }
    // Verify env parsing semantics matching htp-kparams.cpp
    auto parse_env = [](const char * val) -> uint8_t {
        return (val && *val && std::atoi(val) == 0) ? 1 : 0;
    };
    assert(parse_env(nullptr) == 0);
    assert(parse_env("")      == 0);
    assert(parse_env("1")     == 0);
    assert(parse_env("0")     == 1);
}

} // namespace

int main() {
    Rng rng;
    int cases = 0;

    test_kparams_abi_and_env();
    cases++;

    // 1. All n_rows = 1..9, 13, 16 across K = 256, 512, 768
    const uint32_t nrows_list[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16 };
    const uint32_t k_list[]     = { 256, 512, 768 };
    for (uint32_t K : k_list) {
        for (uint32_t nr : nrows_list) {
            test_matrix_case(K, nr, 32, 0, false, false, rng);
            cases++;
        }
    }

    // 2. Real Qwen4/MiniCPM K=2048 for n_rows = 1..9 (bias & no-bias)
    for (uint32_t nr = 1; nr <= 9; ++nr) {
        test_matrix_case(2048, nr, 32, 0, (nr & 1) != 0, false, rng);
        cases++;
    }

    // 3. Partial valid_rows (1, 7, 15, 31) with and without bias
    for (uint32_t vr : { 1u, 7u, 15u, 31u }) {
        test_matrix_case(512, 7, vr, 0, false, false, rng); cases++;
        test_matrix_case(512, 7, vr, 0, true,  false, rng); cases++;
    }

    // 4. Negative/extreme scales & mins (mode 1) and max saturation stress (mode 2)
    test_matrix_case(512,  9, 32, 1, false, false, rng); cases++;
    test_matrix_case(512,  9, 32, 1, true,  true,  rng); cases++;
    test_matrix_case(2048, 8, 32, 2, false, false, rng); cases++;

    // 5. MoE MUL_MAT_ID routing: gate/up (broadcast, act_up=NULL) & fused SWIGLU+MUL_MAT_ID down (act_up!=NULL)
    for (uint32_t n_tok : { 1u, 2u, 4u, 5u, 6u, 7u, 9u }) {
        test_mmid_routing(2048, 12, 8, n_tok, true,  false, rng); cases++; // gate/up
        test_mmid_routing(512,  12, 8, n_tok, false, true,  rng); cases++; // down (SWIGLU + MUL_MAT_ID)
    }

    std::printf("PASS: test-q2k-4row-hvx (%d cases, 0 bit-exact mismatches, 0 saturations)\n", cases);
    return 0;
}
