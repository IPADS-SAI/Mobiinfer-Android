// Host C++17 reference, bit-layout parity, accuracy/KL/NIAH evaluation, and QJL
// unbiasedness test for Hexagon HVX TurboQuant KV-Cache compression (hvx-turboquant.h).
//
// Evaluates:
//   - Q8_0 (8.50 b/v)
//   - Q4_0 raw (4.50 b/v, no Hadamard)
//   - Hadamard + Q4_0 (4.50 b/v)
//   - TurboQuant-4bit (TQ4_0: 4-bit Gaussian Lloyd-Max + 1 FP16 norm, 4.0625 b/v @ d=256)
//   - TurboQuant-3bit MSE (TQ3_0: 3-bit Gaussian Lloyd-Max + 1 FP16 norm, 3.0625 b/v @ d=256)
//   - TurboQuant-3bit + QJL (TQ3_QJL: 2-bit MSE + 1-bit QJL, 3.125 b/v @ d=256)
//   - TurboQuant-4bit + QJL (TQ4_QJL: 3-bit MSE + 1-bit QJL, 4.125 b/v @ d=256)
// across d = 128, 256 and n_kv = 2048 on isotropic Gaussian, heavy-outlier (sink/RoPE),
// and Needle-in-a-Haystack (NIAH) KV distributions.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "arg.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                  \
        }                                                                                  \
    } while (0)

// Exact IEEE-754 binary16 <-> binary32 software conversion (round-to-nearest-even)
static uint16_t f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 128) { // Inf / NaN
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) { // Overflow -> Inf
        return (uint16_t) (sign | 0x7C00u);
    }
    if (exp >= -14) { // Normal
        uint32_t h_exp  = (uint32_t) (exp + 15) << 10;
        uint32_t round  = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
        return (uint16_t) (sign | (h_exp + round));
    }
    if (exp >= -24) { // Subnormal
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t) (-14 - exp + 13);
        uint32_t half  = 1u << (shift - 1u);
        uint32_t round = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t) (sign | round);
    }
    return (uint16_t) sign;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u    = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Exact bit-compatible Lloyd-Max FP16 tables matching ggml/src/ggml-hexagon/htp/hvx-turboquant.h
static constexpr uint16_t kTQ4LutF16[16] = {
    0x301du, 0x3638u, 0x3943u, 0x3b8cu, 0x3d08u, 0x3e7au, 0x4024u, 0x4178u,
    0xb01du, 0xb638u, 0xb943u, 0xbb8cu, 0xbd08u, 0xbe7au, 0xc024u, 0xc178u,
};
static constexpr uint16_t kTQ4ThreshF16[7] = {
    0x3423u, 0x382fu, 0x3a67u, 0x3c67u, 0x3dc1u, 0x3f61u, 0x40ceu,
};

static constexpr uint16_t kTQ3LutF16[8] = {
    0x33d8u, 0x3a0du, 0x3d60u, 0x404eu,
    0xb3d8u, 0xba0du, 0xbd60u, 0xc04eu,
};
static constexpr uint16_t kTQ3ThreshF16[3] = {
    0x3801u, 0x3c33u, 0x3efeu,
};

static constexpr uint16_t kTQ2LutF16[4] = {
    0x373fu, 0x3e0bu, 0xb73fu, 0xbe0bu,
};
static constexpr uint16_t kTQ2ThreshF16 = 0x3bdbu;

static constexpr float kSqrtPiOver2 = 1.2533141373155001f;

static void fwht_row(std::vector<float> & y, const float * x, uint32_t d, const int8_t * signs = nullptr) {
    y.resize(d);
    for (uint32_t i = 0; i < d; ++i) {
        y[i] = signs ? (x[i] * (float) signs[i]) : x[i];
    }
    for (uint32_t h = 1; h < d; h <<= 1) {
        for (uint32_t i = 0; i < d; i += (h << 1)) {
            for (uint32_t j = 0; j < h; ++j) {
                float a = y[i + j];
                float b = y[i + j + h];
                y[i + j]     = a + b;
                y[i + j + h] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) d);
    for (uint32_t i = 0; i < d; ++i) {
        y[i] *= inv;
    }
}

static void inv_fwht_row(std::vector<float> & x, const float * y, uint32_t d, const int8_t * signs = nullptr) {
    fwht_row(x, y, d, nullptr);
    if (signs) {
        for (uint32_t i = 0; i < d; ++i) {
            x[i] *= (float) signs[i];
        }
    }
}

static uint16_t row_rms_f16(const float * src, uint32_t d, float & out_inv) {
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < d; ++i) sum_sq += (double) src[i] * (double) src[i];
    if (!(sum_sq > 0.0) || !std::isfinite(sum_sq)) {
        out_inv = 0.0f;
        return 0u;
    }
    float rms = (float) std::sqrt(sum_sq / (double) d);
    if (rms > 65504.0f) rms = 65504.0f;
    uint16_t sig = f32_to_f16(rms);
    if ((sig & 0x7FFFu) < 0x0400u || (sig & 0x7C00u) == 0x7C00u) {
        out_inv = 0.0f;
        return 0u;
    }
    float sig_q = f16_to_f32(sig);
    out_inv = (sig_q > 0.0f) ? (1.0f / sig_q) : 0.0f;
    return sig;
}

// --- Baseline Q8_0 (34 B / 32 elems = 8.50 b/val) ---
static void quant_dequant_q8_0(const float * src, float * dst, uint32_t d) {
    for (uint32_t b = 0; b < d; b += 32u) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(src[b + j]));
        uint16_t d16 = f32_to_f16(amax / 127.0f);
        float    sc  = f16_to_f32(d16);
        float    inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            int q = (int) std::lround(src[b + j] * inv);
            q = std::max(-127, std::min(127, q));
            dst[b + j] = (float) q * sc;
        }
    }
}

// --- Baseline Q4_0 (18 B / 32 elems = 4.50 b/val) ---
static void quant_dequant_q4_0(const float * src, float * dst, uint32_t d) {
    for (uint32_t b = 0; b < d; b += 32u) {
        float amax = 0.0f;
        float maxv = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            float av = std::fabs(src[b + j]);
            if (av > amax) { amax = av; maxv = src[b + j]; }
        }
        uint16_t d16 = f32_to_f16(maxv / -8.0f);
        float    sc  = f16_to_f32(d16);
        float    inv = (sc != 0.0f) ? (1.0f / sc) : 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            int q = (int) std::trunc(src[b + j] * inv + 8.5f);
            q = std::max(0, std::min(15, q));
            dst[b + j] = (float) (q - 8) * sc;
        }
    }
}

// --- Bit-exact TQ4_0 (d/2 + 2 bytes: qs[d/2] + sigma[2], 4.0625 b/v @ d=256) ---
static void tq4_encode(std::vector<uint8_t> & out, const float * y, uint32_t d) {
    out.assign(d / 2u + 2u, 0u);
    float inv = 0.0f;
    uint16_t sig = row_rms_f16(y, d, inv);

    uint8_t * qs = out.data();
    for (uint32_t base = 0; base < d; base += 128u) {
        uint8_t * cqs = qs + (base >> 1);
        for (uint32_t j = 0; j < 64u; ++j) {
            auto quant1 = [&](float v) -> uint8_t {
                uint16_t h    = f32_to_f16(v * inv);
                uint16_t absh = h & 0x7FFFu;
                uint8_t  mag  = 0u;
                for (int k = 0; k < 7; ++k) mag += (absh > kTQ4ThreshF16[k]) ? 1u : 0u;
                uint8_t  sgn  = (f16_to_f32(h) < 0.0f) ? 8u : 0u;
                return mag | sgn;
            };
            uint8_t lo = quant1(y[base + j]);
            uint8_t hi = quant1(y[base + 64u + j]);
            cqs[j] = (uint8_t) (lo | (hi << 4));
        }
    }
    std::memcpy(out.data() + (d >> 1), &sig, 2);
}

static void tq4_decode(float * dst, const uint8_t * in, uint32_t d) {
    uint16_t sig = 0;
    std::memcpy(&sig, in + (d >> 1), 2);
    float sc = f16_to_f32(sig);
    const uint8_t * qs = in;
    for (uint32_t base = 0; base < d; base += 128u) {
        const uint8_t * cqs = qs + (base >> 1);
        for (uint32_t j = 0; j < 64u; ++j) {
            uint8_t lo = cqs[j] & 0x0Fu;
            uint8_t hi = (cqs[j] >> 4) & 0x0Fu;
            dst[base + j]       = f16_to_f32(f32_to_f16(f16_to_f32(kTQ4LutF16[lo]) * sc));
            dst[base + 64u + j] = f16_to_f32(f32_to_f16(f16_to_f32(kTQ4LutF16[hi]) * sc));
        }
    }
}

// --- Bit-exact TQ3_0 (3*d/8 + 2 bytes: lo2[d/4] + hi1[d/8] + sigma[2], 3.0625 b/v @ d=256) ---
static void tq3_encode(std::vector<uint8_t> & out, const float * y, uint32_t d) {
    out.assign((3u * d) / 8u + 2u, 0u);
    float inv = 0.0f;
    uint16_t sig = row_rms_f16(y, d, inv);

    uint8_t * lo2 = out.data();
    uint8_t * hi1 = out.data() + (d >> 2);
    for (uint32_t base = 0; base < d; base += 128u) {
        uint8_t * cl = lo2 + (base >> 2);
        uint8_t * ch = hi1 + (base >> 3);
        for (uint32_t j = 0; j < 64u; ++j) {
            auto quant1 = [&](float v, uint8_t & mag, uint8_t & sgn) {
                uint16_t h    = f32_to_f16(v * inv);
                uint16_t absh = h & 0x7FFFu;
                mag = 0u;
                for (int k = 0; k < 3; ++k) mag += (absh > kTQ3ThreshF16[k]) ? 1u : 0u;
                sgn = (f16_to_f32(h) < 0.0f) ? 1u : 0u;
            };
            uint8_t m0, s0, m1, s1;
            quant1(y[base + j],       m0, s0);
            quant1(y[base + 64u + j], m1, s1);
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            cl[k] |= (uint8_t) ((m0 << sh0) | (m1 << sh1));
            uint32_t idx0 = 2u * j;
            uint32_t idx1 = 2u * j + 1u;
            if (s0) ch[idx0 >> 3] |= (uint8_t) (1u << (idx0 & 7u));
            if (s1) ch[idx1 >> 3] |= (uint8_t) (1u << (idx1 & 7u));
        }
    }
    std::memcpy(out.data() + (3u * d >> 3), &sig, 2);
}

static void tq3_decode(float * dst, const uint8_t * in, uint32_t d) {
    uint16_t sig = 0;
    std::memcpy(&sig, in + (3u * d >> 3), 2);
    float sc = f16_to_f32(sig);
    const uint8_t * lo2 = in;
    const uint8_t * hi1 = in + (d >> 2);
    for (uint32_t base = 0; base < d; base += 128u) {
        const uint8_t * cl = lo2 + (base >> 2);
        const uint8_t * ch = hi1 + (base >> 3);
        for (uint32_t j = 0; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t m0 = (cl[k] >> sh0) & 3u;
            uint8_t m1 = (cl[k] >> sh1) & 3u;
            uint32_t idx0 = 2u * j;
            uint32_t idx1 = 2u * j + 1u;
            uint8_t s0 = (ch[idx0 >> 3] >> (idx0 & 7u)) & 1u;
            uint8_t s1 = (ch[idx1 >> 3] >> (idx1 & 7u)) & 1u;
            dst[base + j]       = f16_to_f32(f32_to_f16(f16_to_f32(kTQ3LutF16[m0 | (s0 << 2)]) * sc));
            dst[base + 64u + j] = f16_to_f32(f32_to_f16(f16_to_f32(kTQ3LutF16[m1 | (s1 << 2)]) * sc));
        }
    }
}

// --- Bit-exact QJL 1-bit residual encode/dot ---
static uint16_t qjl_encode_residual(std::vector<uint8_t> & bits, const float * r, uint32_t d, const int8_t * qjl_signs) {
    std::vector<float> u;
    fwht_row(u, r, d, qjl_signs);
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < d; ++i) sum_sq += (double) u[i] * (double) u[i];
    uint16_t gamma_pi = 0u;
    if (sum_sq > 0.0 && std::isfinite(sum_sq)) {
        float g = kSqrtPiOver2 * (float) std::sqrt(sum_sq / (double) d);
        if (g > 65504.0f) g = 65504.0f;
        gamma_pi = f32_to_f16(g);
    }
    bits.assign(d / 8u, 0u);
    for (uint32_t j = 0; j < d; ++j) {
        if (u[j] >= 0.0f) bits[j >> 3] |= (uint8_t) (1u << (j & 7u));
    }
    return gamma_pi;
}

static float qjl_dot(const float * q_qjl, const uint8_t * bits, uint16_t gamma_pi, uint32_t d) {
    float g = f16_to_f32(gamma_pi);
    if (g == 0.0f) return 0.0f;
    float acc = 0.0f;
    for (uint32_t j = 0; j < d; ++j) {
        int b = (bits[j >> 3] >> (j & 7u)) & 1;
        acc += (b ? 1.0f : -1.0f) * q_qjl[j];
    }
    return g * acc;
}

// --- Bit-exact TQ3_QJL (2-bit MSE + 1-bit QJL: 4 + 3*d/8 bytes = 3.125 b/v @ d=256) ---
struct TQ3QJLRow {
    uint16_t             sigma = 0;
    uint16_t             gamma_pi = 0;
    std::vector<uint8_t> mse2;
    std::vector<uint8_t> qjl1;
};

static void tq3_qjl_encode(TQ3QJLRow & row, const float * y, uint32_t d, const int8_t * qjl_signs) {
    float inv = 0.0f;
    row.sigma = row_rms_f16(y, d, inv);
    float sc = f16_to_f32(row.sigma);
    row.mse2.assign(d / 4u, 0u);
    std::vector<float> res(d, 0.0f);

    for (uint32_t base = 0; base < d; base += 128u) {
        uint8_t * cl = row.mse2.data() + (base >> 2);
        for (uint32_t j = 0; j < 64u; ++j) {
            auto quant1 = [&](float v) -> uint8_t {
                uint16_t h    = f32_to_f16(v * inv);
                uint16_t absh = h & 0x7FFFu;
                uint8_t  mag  = (absh > kTQ2ThreshF16) ? 1u : 0u;
                uint8_t  sgn  = (f16_to_f32(h) < 0.0f) ? 2u : 0u;
                return mag | sgn;
            };
            uint8_t c0 = quant1(y[base + j]);
            uint8_t c1 = quant1(y[base + 64u + j]);
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            cl[k] |= (uint8_t) ((c0 << sh0) | (c1 << sh1));
            float y0_hat = f16_to_f32(f32_to_f16(f16_to_f32(kTQ2LutF16[c0]) * sc));
            float y1_hat = f16_to_f32(f32_to_f16(f16_to_f32(kTQ2LutF16[c1]) * sc));
            res[base + j]       = y[base + j]       - y0_hat;
            res[base + 64u + j] = y[base + 64u + j] - y1_hat;
        }
    }
    row.gamma_pi = qjl_encode_residual(row.qjl1, res.data(), d, qjl_signs);
}

static void tq3_qjl_decode_mse(float * dst, const TQ3QJLRow & row, uint32_t d) {
    float sc = f16_to_f32(row.sigma);
    for (uint32_t base = 0; base < d; base += 128u) {
        const uint8_t * cl = row.mse2.data() + (base >> 2);
        for (uint32_t j = 0; j < 64u; ++j) {
            uint32_t k   = j & 31u;
            uint32_t sh0 = (j < 32u) ? 0u : 4u;
            uint32_t sh1 = (j < 32u) ? 2u : 6u;
            uint8_t c0 = (cl[k] >> sh0) & 3u;
            uint8_t c1 = (cl[k] >> sh1) & 3u;
            dst[base + j]       = f16_to_f32(f32_to_f16(f16_to_f32(kTQ2LutF16[c0]) * sc));
            dst[base + 64u + j] = f16_to_f32(f32_to_f16(f16_to_f32(kTQ2LutF16[c1]) * sc));
        }
    }
}

struct TQ4QJLRow {
    std::vector<uint8_t> tq3;
    uint16_t             gamma_pi = 0;
    std::vector<uint8_t> qjl1;
};

static void tq4_qjl_encode(TQ4QJLRow & row, const float * y, uint32_t d, const int8_t * qjl_signs) {
    tq3_encode(row.tq3, y, d);
    std::vector<float> y_hat(d);
    tq3_decode(y_hat.data(), row.tq3.data(), d);
    std::vector<float> res(d);
    for (uint32_t i = 0; i < d; ++i) res[i] = y[i] - y_hat[i];
    row.gamma_pi = qjl_encode_residual(row.qjl1, res.data(), d, qjl_signs);
}

static float dot_f32(const float * a, const float * b, uint32_t d) {
    double acc = 0.0;
    for (uint32_t i = 0; i < d; ++i) acc += (double) a[i] * (double) b[i];
    return (float) acc;
}

static void softmax_row(std::vector<float> & p, const std::vector<float> & s) {
    const size_t n = s.size();
    p.resize(n);
    float mx = s[0];
    for (size_t i = 1; i < n; ++i) mx = std::max(mx, s[i]);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        p[i] = std::exp(s[i] - mx);
        sum += p[i];
    }
    float inv = (float) (1.0 / sum);
    for (size_t i = 0; i < n; ++i) p[i] *= inv;
}

struct EvalMetrics {
    double k_rel_mse = 0.0;
    double k_max_abs = 0.0;
    double s_cos     = 0.0;
    double s_rmse    = 0.0;
    double s_slope   = 0.0;
    double kl_div    = 0.0;
    double o_rel_l2  = 0.0;
};

static EvalMetrics evaluate_attention(
        const std::vector<std::vector<float>> & S_true,
        const std::vector<std::vector<float>> & S_hat,
        const std::vector<std::vector<float>> & O_true,
        const std::vector<std::vector<float>> & O_hat,
        double k_rel_mse, double k_max_abs) {
    EvalMetrics m;
    m.k_rel_mse = k_rel_mse;
    m.k_max_abs = k_max_abs;
    const size_t n_q  = S_true.size();
    const size_t n_kv = S_true[0].size();
    const size_t d    = O_true[0].size();

    double cos_sum = 0.0, sq_err = 0.0, st_sh = 0.0, st_st = 0.0, kl_sum = 0.0;
    double o_err = 0.0, o_norm = 0.0;

    std::vector<float> pt, ph;
    for (size_t qi = 0; qi < n_q; ++qi) {
        double dot = 0.0, nt = 0.0, nh = 0.0;
        for (size_t ki = 0; ki < n_kv; ++ki) {
            double a = S_true[qi][ki];
            double b = S_hat[qi][ki];
            CHECK(std::isfinite(b), "non-finite attention logit");
            dot    += a * b;
            nt     += a * a;
            nh     += b * b;
            sq_err += (a - b) * (a - b);
            st_sh  += a * b;
            st_st  += a * a;
        }
        cos_sum += dot / (std::sqrt(nt * nh) + 1e-18);

        softmax_row(pt, S_true[qi]);
        softmax_row(ph, S_hat[qi]);
        for (size_t ki = 0; ki < n_kv; ++ki) {
            double p0 = std::max(1e-12, (double) pt[ki]);
            double p1 = std::max(1e-12, (double) ph[ki]);
            kl_sum += p0 * std::log(p0 / p1);
        }

        for (size_t j = 0; j < d; ++j) {
            double diff = (double) O_true[qi][j] - (double) O_hat[qi][j];
            o_err  += diff * diff;
            o_norm += (double) O_true[qi][j] * (double) O_true[qi][j];
        }
    }

    m.s_cos    = cos_sum / (double) n_q;
    m.s_rmse   = std::sqrt(sq_err / (double) (n_q * n_kv));
    m.s_slope  = st_sh / (st_st + 1e-18);
    m.kl_div   = kl_sum / (double) n_q;
    m.o_rel_l2 = std::sqrt(o_err / (o_norm + 1e-18));
    return m;
}

static void run_suite(const char * label, uint32_t d, uint32_t n_kv, uint32_t n_q, bool heavy_outliers, bool plant_needle) {
    std::mt19937 rng(heavy_outliers ? 20261228u : 1337u + d);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> chan_scale_k(d, 1.0f);
    std::vector<float> chan_scale_v(d, 1.0f);
    if (heavy_outliers) {
        // Model Qwen4 / Qwen3.5 RoPE + attention sink heavy channels
        chan_scale_k[0] = 15.0f;
        chan_scale_k[1] = 15.0f;
        chan_scale_k[d / 4] = 15.0f;
        chan_scale_k[d / 2 + 1] = 15.0f;
        for (uint32_t i = 2; i < 18 && i < d; ++i) chan_scale_k[i] = 4.0f;
        for (uint32_t i = 0; i < d; i += 23) chan_scale_v[i] = 4.0f;
    }

    std::vector<int8_t> s_pi(d), s_qjl(d);
    for (uint32_t i = 0; i < d; ++i) {
        s_pi[i]  = (rng() & 1u) ? 1 : -1;
        s_qjl[i] = (rng() & 1u) ? 1 : -1;
    }

    std::vector<std::vector<float>> K(n_kv, std::vector<float>(d));
    std::vector<std::vector<float>> V(n_kv, std::vector<float>(d));
    std::vector<std::vector<float>> Q(n_q,  std::vector<float>(d));
    std::vector<std::vector<float>> K_rot(n_kv), V_rot(n_kv), Q_rot(n_q), Q_qjl(n_q);

    for (uint32_t t = 0; t < n_kv; ++t) {
        float tok_mult = (heavy_outliers && (t % 50u == 0u)) ? 3.0f : 1.0f;
        for (uint32_t j = 0; j < d; ++j) {
            K[t][j] = gauss(rng) * chan_scale_k[j] * tok_mult;
            V[t][j] = gauss(rng) * chan_scale_v[j];
        }
    }
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        for (uint32_t j = 0; j < d; ++j) {
            Q[qi][j] = gauss(rng) * (chan_scale_k[j] > 1.0f ? 1.5f : 1.0f);
        }
        if (plant_needle) {
            uint32_t needle_pos = (qi * 31u + 17u) % n_kv;
            for (uint32_t j = 0; j < d; ++j) {
                Q[qi][j] = 0.5f * Q[qi][j] + 0.35f * K[needle_pos][j];
            }
        }
    }

    for (uint32_t t = 0; t < n_kv; ++t) {
        fwht_row(K_rot[t], K[t].data(), d, s_pi.data());
        fwht_row(V_rot[t], V[t].data(), d, s_pi.data());
    }
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        fwht_row(Q_rot[qi], Q[qi].data(), d, s_pi.data());
        fwht_row(Q_qjl[qi], Q_rot[qi].data(), d, s_qjl.data());
    }

    const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
    std::vector<std::vector<float>> S_true(n_q, std::vector<float>(n_kv));
    std::vector<std::vector<float>> O_true(n_q, std::vector<float>(d, 0.0f));
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        for (uint32_t ki = 0; ki < n_kv; ++ki) {
            S_true[qi][ki] = dot_f32(Q[qi].data(), K[ki].data(), d) * inv_sqrt_d;
        }
        std::vector<float> p;
        softmax_row(p, S_true[qi]);
        for (uint32_t ki = 0; ki < n_kv; ++ki) {
            for (uint32_t j = 0; j < d; ++j) O_true[qi][j] += p[ki] * V[ki][j];
        }
    }

    auto compute_k_err = [&](const std::vector<std::vector<float>> & ref,
                             const std::vector<std::vector<float>> & hat,
                             double & rel_mse, double & max_abs) {
        double err = 0.0, norm = 0.0, mx = 0.0;
        for (uint32_t t = 0; t < n_kv; ++t) {
            for (uint32_t j = 0; j < d; ++j) {
                double diff = (double) ref[t][j] - (double) hat[t][j];
                err  += diff * diff;
                norm += (double) ref[t][j] * (double) ref[t][j];
                mx    = std::max(mx, std::fabs(diff));
            }
        }
        rel_mse = err / (norm + 1e-18);
        max_abs = mx;
    };

    auto compute_out = [&](const std::vector<std::vector<float>> & S_hat,
                           const std::vector<std::vector<float>> & V_hat,
                           bool is_rotated) {
        std::vector<std::vector<float>> O_hat(n_q, std::vector<float>(d, 0.0f));
        std::vector<float> p, tmp;
        for (uint32_t qi = 0; qi < n_q; ++qi) {
            softmax_row(p, S_hat[qi]);
            std::vector<float> acc(d, 0.0f);
            for (uint32_t ki = 0; ki < n_kv; ++ki) {
                for (uint32_t j = 0; j < d; ++j) acc[j] += p[ki] * V_hat[ki][j];
            }
            if (is_rotated) {
                inv_fwht_row(O_hat[qi], acc.data(), d, s_pi.data());
            } else {
                O_hat[qi] = std::move(acc);
            }
        }
        return O_hat;
    };

    std::printf("\n=== Suite: %s (d=%u, n_kv=%u, n_q=%u) ===\n", label, d, n_kv, n_q);
    std::printf("%-26s | %5s | %8s | %8s | %8s | %7s | %7s | %8s | %8s\n",
                "Scheme", "b/val", "K_relMSE", "K_maxAbs", "S_cos", "S_rmse", "S_slope", "KL", "O_relL2");
    std::printf("---------------------------+-------+----------+----------+----------+---------+---------+----------+---------\n");

    auto report = [&](const char * name, double bpv, const EvalMetrics & m) {
        std::printf("%-26s | %5.2f | %8.5f | %8.3f | %8.6f | %7.4f | %7.5f | %8.5f | %8.5f\n",
                    name, bpv, m.k_rel_mse, m.k_max_abs, m.s_cos, m.s_rmse, m.s_slope, m.kl_div, m.o_rel_l2);
    };

    // 1. Q8_0 (raw)
    std::vector<std::vector<float>> K_q8(n_kv, std::vector<float>(d)), V_q8(n_kv, std::vector<float>(d));
    for (uint32_t t = 0; t < n_kv; ++t) {
        quant_dequant_q8_0(K[t].data(), K_q8[t].data(), d);
        quant_dequant_q8_0(V[t].data(), V_q8[t].data(), d);
    }
    std::vector<std::vector<float>> S_q8(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi)
        for (uint32_t ki = 0; ki < n_kv; ++ki)
            S_q8[qi][ki] = dot_f32(Q[qi].data(), K_q8[ki].data(), d) * inv_sqrt_d;
    double rm = 0, mx = 0;
    compute_k_err(K, K_q8, rm, mx);
    EvalMetrics m_q8 = evaluate_attention(S_true, S_q8, O_true, compute_out(S_q8, V_q8, false), rm, mx);
    report("Q8_0 (raw)", 8.50, m_q8);

    // 2. Q4_0 (raw, no Hadamard)
    std::vector<std::vector<float>> K_q4r(n_kv, std::vector<float>(d)), V_q4r(n_kv, std::vector<float>(d));
    for (uint32_t t = 0; t < n_kv; ++t) {
        quant_dequant_q4_0(K[t].data(), K_q4r[t].data(), d);
        quant_dequant_q4_0(V[t].data(), V_q4r[t].data(), d);
    }
    std::vector<std::vector<float>> S_q4r(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi)
        for (uint32_t ki = 0; ki < n_kv; ++ki)
            S_q4r[qi][ki] = dot_f32(Q[qi].data(), K_q4r[ki].data(), d) * inv_sqrt_d;
    compute_k_err(K, K_q4r, rm, mx);
    EvalMetrics m_q4r = evaluate_attention(S_true, S_q4r, O_true, compute_out(S_q4r, V_q4r, false), rm, mx);
    report("Q4_0 (raw, no Hadamard)", 4.50, m_q4r);

    // 3. Hadamard + Q4_0
    std::vector<std::vector<float>> K_hq4(n_kv, std::vector<float>(d)), V_hq4(n_kv, std::vector<float>(d));
    for (uint32_t t = 0; t < n_kv; ++t) {
        quant_dequant_q4_0(K_rot[t].data(), K_hq4[t].data(), d);
        quant_dequant_q4_0(V_rot[t].data(), V_hq4[t].data(), d);
    }
    std::vector<std::vector<float>> S_hq4(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi)
        for (uint32_t ki = 0; ki < n_kv; ++ki)
            S_hq4[qi][ki] = dot_f32(Q_rot[qi].data(), K_hq4[ki].data(), d) * inv_sqrt_d;
    compute_k_err(K_rot, K_hq4, rm, mx);
    EvalMetrics m_hq4 = evaluate_attention(S_true, S_hq4, O_true, compute_out(S_hq4, V_hq4, true), rm, mx);
    report("Hadamard + Q4_0", 4.50, m_hq4);

    // 4. TurboQuant-4bit (TQ4_0: 4.0625 b/v @ d=256)
    std::vector<std::vector<float>> K_tq4(n_kv, std::vector<float>(d)), V_tq4(n_kv, std::vector<float>(d));
    std::vector<uint8_t> buf;
    for (uint32_t t = 0; t < n_kv; ++t) {
        tq4_encode(buf, K_rot[t].data(), d);
        tq4_decode(K_tq4[t].data(), buf.data(), d);
        tq4_encode(buf, V_rot[t].data(), d);
        tq4_decode(V_tq4[t].data(), buf.data(), d);
    }
    std::vector<std::vector<float>> S_tq4(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi)
        for (uint32_t ki = 0; ki < n_kv; ++ki)
            S_tq4[qi][ki] = dot_f32(Q_rot[qi].data(), K_tq4[ki].data(), d) * inv_sqrt_d;
    compute_k_err(K_rot, K_tq4, rm, mx);
    EvalMetrics m_tq4 = evaluate_attention(S_true, S_tq4, O_true, compute_out(S_tq4, V_tq4, true), rm, mx);
    report("TurboQuant-4bit (TQ4_0)", 8.0 * (2.0 + d / 2.0) / d, m_tq4);

    // 5. TurboQuant-3bit pure MSE (TQ3_0: 3.0625 b/v @ d=256)
    std::vector<std::vector<float>> K_tq3(n_kv, std::vector<float>(d)), V_tq3(n_kv, std::vector<float>(d));
    for (uint32_t t = 0; t < n_kv; ++t) {
        tq3_encode(buf, K_rot[t].data(), d);
        tq3_decode(K_tq3[t].data(), buf.data(), d);
        tq3_encode(buf, V_rot[t].data(), d);
        tq3_decode(V_tq3[t].data(), buf.data(), d);
    }
    std::vector<std::vector<float>> S_tq3(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi)
        for (uint32_t ki = 0; ki < n_kv; ++ki)
            S_tq3[qi][ki] = dot_f32(Q_rot[qi].data(), K_tq3[ki].data(), d) * inv_sqrt_d;
    compute_k_err(K_rot, K_tq3, rm, mx);
    EvalMetrics m_tq3 = evaluate_attention(S_true, S_tq3, O_true, compute_out(S_tq3, V_tq3, true), rm, mx);
    report("TurboQuant-3bit (MSE)", 8.0 * (2.0 + 3.0 * d / 8.0) / d, m_tq3);

    // 6. TurboQuant-3bit + QJL (2-bit MSE + 1-bit QJL: 3.125 b/v @ d=256)
    std::vector<TQ3QJLRow> K_tq3qjl(n_kv);
    std::vector<std::vector<float>> K_tq2_mse(n_kv, std::vector<float>(d));
    for (uint32_t t = 0; t < n_kv; ++t) {
        tq3_qjl_encode(K_tq3qjl[t], K_rot[t].data(), d, s_qjl.data());
        tq3_qjl_decode_mse(K_tq2_mse[t].data(), K_tq3qjl[t], d);
    }
    std::vector<std::vector<float>> S_tq3qjl(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        for (uint32_t ki = 0; ki < n_kv; ++ki) {
            float mse_d = dot_f32(Q_rot[qi].data(), K_tq2_mse[ki].data(), d);
            float qjl_d = qjl_dot(Q_qjl[qi].data(), K_tq3qjl[ki].qjl1.data(), K_tq3qjl[ki].gamma_pi, d);
            S_tq3qjl[qi][ki] = (mse_d + qjl_d) * inv_sqrt_d;
        }
    }
    compute_k_err(K_rot, K_tq2_mse, rm, mx);
    EvalMetrics m_tq3qjl = evaluate_attention(S_true, S_tq3qjl, O_true, compute_out(S_tq3qjl, V_tq3, true), rm, mx);
    report("TQ3+QJL (2b MSE+1b QJL)", 8.0 * (4.0 + 3.0 * d / 8.0) / d, m_tq3qjl);

    // 7. TurboQuant-4bit + QJL (3-bit MSE + 1-bit QJL: 4.125 b/v @ d=256)
    std::vector<TQ4QJLRow> K_tq4qjl(n_kv);
    for (uint32_t t = 0; t < n_kv; ++t) {
        tq4_qjl_encode(K_tq4qjl[t], K_rot[t].data(), d, s_qjl.data());
    }
    std::vector<std::vector<float>> S_tq4qjl(n_q, std::vector<float>(n_kv));
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        for (uint32_t ki = 0; ki < n_kv; ++ki) {
            float mse_d = dot_f32(Q_rot[qi].data(), K_tq3[ki].data(), d);
            float qjl_d = qjl_dot(Q_qjl[qi].data(), K_tq4qjl[ki].qjl1.data(), K_tq4qjl[ki].gamma_pi, d);
            S_tq4qjl[qi][ki] = (mse_d + qjl_d) * inv_sqrt_d;
        }
    }
    compute_k_err(K_rot, K_tq3, rm, mx);
    EvalMetrics m_tq4qjl = evaluate_attention(S_true, S_tq4qjl, O_true, compute_out(S_tq4qjl, V_tq4, true), rm, mx);
    report("TQ4+QJL (3b MSE+1b QJL)", 8.0 * (4.0 + 4.0 * d / 8.0) / d, m_tq4qjl);

    // Quantitative assertions (theoretical TQ4 cosine on N(0,1) = sqrt(1 - D4) = 0.99524)
    CHECK(m_tq4.k_rel_mse < 0.012, "%s TQ4 rel_MSE too high: %.5f", label, m_tq4.k_rel_mse);
    CHECK(m_tq4.s_cos > (heavy_outliers ? 0.996 : 0.994), "%s TQ4 S_cos too low: %.6f", label, m_tq4.s_cos);
    if (heavy_outliers) {
        // Under heavy outliers, TurboQuant-4bit must massively beat raw Q4_0!
        CHECK(m_tq4.k_rel_mse < m_q4r.k_rel_mse * 0.5, "%s TQ4 did not beat raw Q4_0 MSE by >=2x", label);
        CHECK(m_tq4.kl_div    < m_q4r.kl_div    * 0.3, "%s TQ4 did not beat raw Q4_0 KL by >=3x", label);
    }
    // QJL eliminates shrinkage bias: slope must be much closer to 1.0 than pure MSE!
    CHECK(std::fabs(m_tq3qjl.s_slope - 1.0) < 0.015, "%s TQ3+QJL slope biased: %.5f", label, m_tq3qjl.s_slope);
    CHECK(std::fabs(m_tq4qjl.s_slope - 1.0) < 0.008, "%s TQ4+QJL slope biased: %.5f", label, m_tq4qjl.s_slope);
    CHECK(m_tq4qjl.kl_div < m_tq3.kl_div, "%s TQ4+QJL KL did not improve over pure TQ3 MSE", label);

    if (plant_needle) {
        auto top1_recall = [&](const std::vector<std::vector<float>> & S) {
            int hits = 0;
            for (uint32_t qi = 0; qi < n_q; ++qi) {
                size_t best_t = (size_t) (std::max_element(S_true[qi].begin(), S_true[qi].end()) - S_true[qi].begin());
                size_t best_h = (size_t) (std::max_element(S[qi].begin(), S[qi].end()) - S[qi].begin());
                if (best_t == best_h) hits++;
            }
            return 100.0 * (double) hits / (double) n_q;
        };
        std::printf("  [NIAH Top-1 Recall] Q8_0=%.1f%% | Q4_raw=%.1f%% | Had+Q4=%.1f%% | TQ4=%.1f%% | TQ3_MSE=%.1f%% | TQ3+QJL=%.1f%% | TQ4+QJL=%.1f%%\n",
                    top1_recall(S_q8), top1_recall(S_q4r), top1_recall(S_hq4),
                    top1_recall(S_tq4), top1_recall(S_tq3), top1_recall(S_tq3qjl), top1_recall(S_tq4qjl));
        CHECK(top1_recall(S_tq4) >= 95.0, "%s TQ4 NIAH top-1 recall < 95%%", label);
    }
}

static void test_qjl_unbiasedness_monte_carlo(uint32_t d) {
    std::mt19937 rng(9991u + d);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> y(d), q(d);
    for (uint32_t i = 0; i < d; ++i) {
        y[i] = gauss(rng);
        q[i] = 0.7f * y[i] + 0.5f * gauss(rng);
    }
    const double true_dot = (double) dot_f32(q.data(), y.data(), d);

    const int n_seeds = 256;
    double sum_tq3_mse = 0.0, sum_tq3_qjl = 0.0, sum_tq4_qjl = 0.0;
    for (int s = 0; s < n_seeds; ++s) {
        std::vector<int8_t> qjl_signs(d);
        for (uint32_t i = 0; i < d; ++i) qjl_signs[i] = (rng() & 1u) ? 1 : -1;
        std::vector<float> q_qjl;
        fwht_row(q_qjl, q.data(), d, qjl_signs.data());

        std::vector<uint8_t> tq3;
        tq3_encode(tq3, y.data(), d);
        std::vector<float> y3(d);
        tq3_decode(y3.data(), tq3.data(), d);
        sum_tq3_mse += (double) dot_f32(q.data(), y3.data(), d);

        TQ3QJLRow r3;
        tq3_qjl_encode(r3, y.data(), d, qjl_signs.data());
        std::vector<float> y2(d);
        tq3_qjl_decode_mse(y2.data(), r3, d);
        sum_tq3_qjl += (double) (dot_f32(q.data(), y2.data(), d) + qjl_dot(q_qjl.data(), r3.qjl1.data(), r3.gamma_pi, d));

        TQ4QJLRow r4;
        tq4_qjl_encode(r4, y.data(), d, qjl_signs.data());
        sum_tq4_qjl += (double) (dot_f32(q.data(), y3.data(), d) + qjl_dot(q_qjl.data(), r4.qjl1.data(), r4.gamma_pi, d));
    }

    double bias_mse = (sum_tq3_mse / n_seeds - true_dot) / true_dot;
    double bias_3q  = (sum_tq3_qjl / n_seeds - true_dot) / true_dot;
    double bias_4q  = (sum_tq4_qjl / n_seeds - true_dot) / true_dot;
    std::printf("\n[QJL Monte Carlo Unbiasedness d=%u, %d seeds] true=%.3f | TQ3_MSE rel_bias=%+.4f | TQ3+QJL rel_bias=%+.4f | TQ4+QJL rel_bias=%+.4f\n",
                d, n_seeds, true_dot, bias_mse, bias_3q, bias_4q);
    CHECK(std::fabs(bias_3q) < 0.015, "TQ3+QJL MC rel_bias too large: %.4f", bias_3q);
    CHECK(std::fabs(bias_4q) < 0.010, "TQ4+QJL MC rel_bias too large: %.4f", bias_4q);
}

static void test_edge_cases(void) {
    const uint32_t d = 256u;
    std::vector<int8_t> signs(d, 1);
    std::vector<float> v(d, 0.0f), out(d, 0.0f);
    std::vector<uint8_t> buf;

    // All zeros
    tq4_encode(buf, v.data(), d);
    tq4_decode(out.data(), buf.data(), d);
    for (float x : out) CHECK(x == 0.0f && std::isfinite(x), "TQ4 zero edge failed");

    tq3_encode(buf, v.data(), d);
    tq3_decode(out.data(), buf.data(), d);
    for (float x : out) CHECK(x == 0.0f && std::isfinite(x), "TQ3 zero edge failed");

    TQ3QJLRow r3;
    tq3_qjl_encode(r3, v.data(), d, signs.data());
    CHECK(r3.sigma == 0u && r3.gamma_pi == 0u, "TQ3+QJL zero edge failed");

    // Tiny subnormal scale (1e-8)
    for (uint32_t i = 0; i < d; ++i) v[i] = ((float) i - 128.0f) * 1e-8f;
    tq4_encode(buf, v.data(), d);
    tq4_decode(out.data(), buf.data(), d);
    for (float x : out) CHECK(std::isfinite(x), "TQ4 tiny edge non-finite");

    // Large magnitude (5000.0)
    for (uint32_t i = 0; i < d; ++i) v[i] = ((i & 1u) ? 5000.0f : -5000.0f);
    tq4_encode(buf, v.data(), d);
    tq4_decode(out.data(), buf.data(), d);
    for (float x : out) CHECK(std::isfinite(x), "TQ4 large edge non-finite");

    std::printf("[Edge cases] zero, subnormal, large: OK\n");
}

static void test_ggml_tq_e2e_cpu(void) {
    // Verify GGML type registration, block geometry, CLI parsing, validate_row_data,
    // quantize/dequantize bit-exact parity with standalone reference, and CPU FlashAttention.
    CHECK(std::string(ggml_type_name(GGML_TYPE_TQ4_0)) == "tq4_0", "ggml_type_name(TQ4_0)");
    CHECK(std::string(ggml_type_name(GGML_TYPE_TQ3_0)) == "tq3_0", "ggml_type_name(TQ3_0)");
    CHECK(ggml_blck_size(GGML_TYPE_TQ4_0) == 128 && ggml_type_size(GGML_TYPE_TQ4_0) == 66, "TQ4_0 geometry 66B/128");
    CHECK(ggml_blck_size(GGML_TYPE_TQ3_0) == 128 && ggml_type_size(GGML_TYPE_TQ3_0) == 50, "TQ3_0 geometry 50B/128");
    CHECK(ggml_is_quantized(GGML_TYPE_TQ4_0) && ggml_is_quantized(GGML_TYPE_TQ3_0), "TQ4_0/TQ3_0 is_quantized");
    {
        common_params params;
        char arg0[] = "test-turboquant";
        char arg1[] = "-m";
        char arg2[] = "dummy.gguf";
        char arg3[] = "-ctk";
        char arg4[] = "tq4_0";
        char arg5[] = "-ctv";
        char arg6[] = "tq3_0";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4, arg5, arg6 };
        CHECK(common_params_parse(7, argv, params, LLAMA_EXAMPLE_CLI), "CLI parses -ctk tq4_0 -ctv tq3_0");
        CHECK(params.cache_type_k == GGML_TYPE_TQ4_0, "CLI cache_type_k == TQ4_0");
        CHECK(params.cache_type_v == GGML_TYPE_TQ3_0, "CLI cache_type_v == TQ3_0");
    }

    // Bit-exact parity between GGML block-128 quantize/dequantize and standalone tq4_encode/tq3_encode (d=128)
    std::mt19937 rng(0xC0FFEE42u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(256);
    for (float & v : x) v = dist(rng);
    // Include edge-case zero & -0.0f lanes
    x[0] = 0.0f;
    x[1] = -0.0f;

    std::vector<uint8_t> ggml_q4(ggml_row_size(GGML_TYPE_TQ4_0, 256));
    std::vector<uint8_t> ggml_q3(ggml_row_size(GGML_TYPE_TQ3_0, 256));
    ggml_quantize_chunk(GGML_TYPE_TQ4_0, x.data(), ggml_q4.data(), 0, 1, 256, nullptr);
    ggml_quantize_chunk(GGML_TYPE_TQ3_0, x.data(), ggml_q3.data(), 0, 1, 256, nullptr);
    CHECK(ggml_validate_row_data(GGML_TYPE_TQ4_0, ggml_q4.data(), ggml_q4.size()), "validate_row_data(TQ4_0)");
    CHECK(ggml_validate_row_data(GGML_TYPE_TQ3_0, ggml_q3.data(), ggml_q3.size()), "validate_row_data(TQ3_0)");

    for (int blk = 0; blk < 2; ++blk) {
        std::vector<uint8_t> ref4, ref3;
        tq4_encode(ref4, x.data() + blk * 128, 128u);
        tq3_encode(ref3, x.data() + blk * 128, 128u);
        CHECK(std::memcmp(ggml_q4.data() + blk * 66, ref4.data(), 66) == 0, "GGML TQ4_0 block %d bit-exact vs standalone ref", blk);
        CHECK(std::memcmp(ggml_q3.data() + blk * 50, ref3.data(), 50) == 0, "GGML TQ3_0 block %d bit-exact vs standalone ref", blk);
    }

    // End-to-end GGML CPU FlashAttention with Hadamard-rotated K/V: F16 vs TQ4+TQ4 vs TQ4+TQ3
    const int64_t D = 256, S = 64, nh = 4, nkv = 2, M = 2;
    std::vector<float> q_raw(D * M * nh), k_raw(D * S * nkv), v_raw(D * S * nkv);
    std::vector<float> q_rot(D * M * nh), k_rot(D * S * nkv), v_rot(D * S * nkv);
    for (float & v : q_raw) v = dist(rng) * 0.5f;
    for (float & v : k_raw) v = dist(rng);
    for (float & v : v_raw) v = dist(rng);
    for (int64_t i = 0; i < M * nh; ++i) {
        std::vector<float> tmp;
        fwht_row(tmp, q_raw.data() + i * D, (uint32_t) D);
        std::memcpy(q_rot.data() + i * D, tmp.data(), D * sizeof(float));
    }
    for (int64_t i = 0; i < S * nkv; ++i) {
        std::vector<float> tk, tv;
        fwht_row(tk, k_raw.data() + i * D, (uint32_t) D);
        fwht_row(tv, v_raw.data() + i * D, (uint32_t) D);
        std::memcpy(k_rot.data() + i * D, tk.data(), D * sizeof(float));
        std::memcpy(v_rot.data() + i * D, tv.data(), D * sizeof(float));
    }

    auto run_cpu_fa = [&](ggml_type tk, ggml_type tv) -> std::vector<float> {
        const size_t mem_sz = 16u * 1024u * 1024u;
        std::vector<uint8_t> mem(mem_sz);
        ggml_init_params ip = { mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, M, nh, 1);
        ggml_tensor * tk_t = ggml_new_tensor_4d(ctx, tk, D, S, nkv, 1);
        ggml_tensor * tv_t = ggml_new_tensor_4d(ctx, tv, D, S, nkv, 1);
        std::memcpy(tq->data, q_rot.data(), q_rot.size() * sizeof(float));
        ggml_quantize_chunk(tk, k_rot.data(), tk_t->data, 0, S * nkv, D, nullptr);
        ggml_quantize_chunk(tv, v_rot.data(), tv_t->data, 0, S * nkv, D, nullptr);
        ggml_tensor * out = ggml_flash_attn_ext(ctx, tq, tk_t, tv_t, nullptr, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_graph_compute_with_ctx(ctx, gf, 1);
        std::vector<float> res((size_t) ggml_nelements(out));
        std::memcpy(res.data(), out->data, res.size() * sizeof(float));
        ggml_free(ctx);
        return res;
    };

    const auto out_f16     = run_cpu_fa(GGML_TYPE_F16,   GGML_TYPE_F16);
    const auto out_tq4_tq4 = run_cpu_fa(GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0);
    const auto out_tq4_tq3 = run_cpu_fa(GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0);

    auto rel_l2 = [](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) a[i] * (double) a[i];
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    const double err_tq4 = rel_l2(out_f16, out_tq4_tq4);
    const double err_tq3 = rel_l2(out_f16, out_tq4_tq3);
    std::printf("[GGML CPU FA E2E D=256 S=64] TQ4+TQ4 rel_L2=%.4f | TQ4+TQ3 rel_L2=%.4f\n", err_tq4, err_tq3);
    CHECK(std::isfinite(err_tq4) && err_tq4 < 0.15, "GGML CPU FA TQ4+TQ4 rel_L2 too large: %.4f", err_tq4);
    CHECK(std::isfinite(err_tq3) && err_tq3 < 0.22, "GGML CPU FA TQ4+TQ3 rel_L2 too large: %.4f", err_tq3);
}

} // namespace

int main() {
    test_edge_cases();
    test_ggml_tq_e2e_cpu();
    test_qjl_unbiasedness_monte_carlo(128u);
    test_qjl_unbiasedness_monte_carlo(256u);
    run_suite("Isotropic Gaussian",          128u, 2048u, 64u, false, false);
    run_suite("Heavy-Outlier (Sink + RoPE)", 128u, 2048u, 64u, true,  false);
    run_suite("Isotropic Gaussian",          256u, 2048u, 64u, false, false);
    run_suite("Heavy-Outlier (Sink + RoPE)", 256u, 2048u, 64u, true,  false);
    run_suite("Heavy-Outlier + NIAH",        256u, 2048u, 64u, true,  true);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nPASS: all host TurboQuant accuracy & unbiasedness tests passed\n");
    return 0;
}
