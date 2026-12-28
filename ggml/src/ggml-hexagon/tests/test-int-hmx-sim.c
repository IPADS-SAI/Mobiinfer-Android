// Exercise the real HVX packers against independent scalar references.
// Hardware matrix execution is covered by tests/test-hexagon-int-hmx.cpp.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-sigmoid.h"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "q3k-compact.h"

static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq4nl_lut[128] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0,
    0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0, 0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0,
};
static const uint8_t kvalues_mxfp4_lut[128] __attribute__((aligned(128))) = {0};
static const uint8_t expand_x32_e8m0[128]   __attribute__((aligned(128))) = {0};

#include "hvx-mm-kernels-tiled.h"
#include "hmx-mm-kernels-tiled.h"
#include "hmx-w8a8-kernels.h"
#include "hmx-w8a8-pack.h"

#define ALIGNED __attribute__((aligned(128)))
#define EXPECT(c, ...) do { if (!(c)) { printf(__VA_ARGS__); return 1; } } while (0)

// In units of the least positive UE5M3 subnormal. Use integer arithmetic to
// make exact ties independent of both the simulator and host rounding mode.
static uint64_t decode(unsigned d) {
    return d < 8 ? d : (uint64_t)(8 + d % 8) << (d / 8 - 1);
}

static int ratio(unsigned d, unsigned peak) {
    const uint64_t den = decode(peak);
    return den ? (int) ((254 * decode(d) + den) / (2 * den)) : 0;
}

static int check_ratios(void) {
    uint8_t d[128] ALIGNED, peaks[128] ALIGNED, out[128] ALIGNED;
    for (int peak = 0; peak < 248; ++peak) {
        for (int start = 0; start <= peak; start += 128) {
            for (int i = 0; i < 128; ++i) {
                peaks[i] = (uint8_t) peak;
                d[i] = (uint8_t) ((start + i) % (peak + 1));
            }
            HVX_Vector p = hvx_vmem(peaks);
            hvx_vmem(out) = w8_g16_mult(hvx_vmem(d), w8_g16_exp(p), w8_g16_recip(p));
            for (int i = 0; i < 128; ++i) {
                int want = ratio(d[i], peak);
                EXPECT(out[i] == want, "ratio %d/%d got=%d want=%d\n", d[i], peak, out[i], want);
            }
        }
    }
    return 0;
}

static void transform(int * x) {
    for (int h = 1; h < 32; h *= 2) {
        for (int j = 0; j < 32; j += 2*h) {
            for (int i = j; i < j + h; ++i) {
                int a = x[i], b = x[i+h];
                x[i] = a + b;
                x[i+h] = a - b;
            }
        }
    }
}

static int check_fwht(void) {
    float x[2][32] ALIGNED, out[2][32] ALIGNED;
    int ref[2][32];
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 32; ++i) {
            ref[r][i] = (i*i + i * 5 + 13*r) % 17 - 8;
            x[r][i] = (float) ref[r][i];
        }
        transform(ref[r]);
    }
    HVX_VectorPair z = hvx_w8a8_fwht32_pair_f32(hvx_vmem(x[0]), hvx_vmem(x[1]));
    hvx_vmem(out[0]) = Q6_V_lo_W(z);
    hvx_vmem(out[1]) = Q6_V_hi_W(z);
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 32; ++i) {
            EXPECT(fabsf(out[r][i] - ref[r][i]) < 1e-4f, "FWHT row %d lane %d got=%f want=%d\n",
                   r, i, (double)out[r][i], ref[r][i]);
        }
    }
    return 0;
}

static int check_a8(void) {
    static uint8_t tile[4096] ALIGNED;
    float x[4][64] ALIGNED, scales[4];
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < 64; ++i) {
            x[r][i] = r == 0 ? 0 : (float) (r * (i == 0 ? -127 : i == 63 ? 127 : i - 31));
        }
    }
    // Both values round to 31.5 in FP16 but belong in different A8 bins.
    x[1][4] = 31.496f;
    x[1][5] = 31.504f;
    for (int n = 1; n <= 4; ++n) {
        memset(tile, 0x55, sizeof(tile));
        w8_quantize_quad(tile, scales, x[0], x[1], x[2], x[3], 7, 0, 2, n);
        for (int r = 0; r < 4; ++r) {
            const int mult = r < n ? r : 0;
            EXPECT(fabsf(scales[r] - mult) < 1e-5f, "scale row=%d got=%f want=%d\n", r, (double)scales[r], mult);
            for (int i = 0; i < 64; ++i) {
                int want = 128 + (mult ? (int)floorf(x[r][i] / mult + 0.5f) : 0);
                int got = tile[(i/32) * 2048 + 7*128 + r*32 + i%32];
                EXPECT(got == want, "A8 n=%d row=%d i=%d got=%d want=%d\n", n, r, i, got, want);
            }
        }
        EXPECT(tile[7*128 - 1] == 0x55 && tile[2048 + 8*128] == 0x55, "A8 guard overwritten\n");
    }
    return 0;
}

// Write the physical hexagon-tiled-v1 representation directly. Return the
// signed codebook entry for an independent scalar rescale and butterfly.
static int put_code(uint8_t * raw, int type, int row, int k, unsigned code) {
    const int lane = row*4 + k%4;
    const int g = k/4 % 8;
    const int tile = k/32;
    switch (type) {
        case HTP_TYPE_IQ2_NL_G16:
            raw[(k/16)*128 + lane] |= (code & 3) << (g%4 * 2);
            return kvalues_iq2nl[code & 3];
        case HTP_TYPE_IQ3_NL_G16:
            raw[tile*384 + (k/16 % 2)*128 + lane] |= (code & 3) << (g%4 * 2);
            raw[tile*384 + 256 + lane] |= ((code >> 2) & 1) << g;
            return kvalues_iq3nl[code & 7];
        case HTP_TYPE_IQ5_NL_G16:
            raw[(k/8)*128 + lane] |= (code & 15) << (g%2 * 4);
            raw[1024 + tile*128 + lane] |= ((code >> 4) & 1) << g;
            return kvalues_iq5nl[code & 31];
        case HTP_TYPE_Q8_0:
            raw[tile*1152 + (k%32)/2*64 + row*2 + k%2] = code;
            return (int8_t) code;
        default:
            raw[tile*640 + (k%32)/2*32 + row] |= (code & 15) << (k%2 * 4);
            return type == HTP_TYPE_Q4_0 ? ((int)(code & 15) - 8)*16 : kvalues_iq4nl[code & 15];
    }
}

static int check_weight(int type, int fwht, int width) {
    enum { max_width = 2048 };
    static uint8_t raw[max_width/32 * 1152] ALIGNED;
    static int8_t packed[max_width/32 * 2048 + 128] ALIGNED;
    static int q[32][max_width];
    static int32_t bias[4][32] ALIGNED;
    static float scales[32] ALIGNED;
    EXPECT(width > 0 && width <= max_width && width % 64 == 0, "Bad group width %d\n", width);
    const int stride = htp_tensor_get_tile_padded_size(type);
    const int g16 = htp_tensor_get_tile_k(type) == 64;
    const int block = g16 ? 16 : 32;
    const int blocks = width / block;
    const int shift = type == HTP_TYPE_IQ2_NL_G16 || type == HTP_TYPE_IQ4_NL ? 7 : 6;
    float peak_sf[32];
    uint32_t state = 0xcafef00d;
    memset(raw, 0, (width / (g16 ? 64 : 32)) * stride);
    memset(packed, 0x55, width/32 * 2048 + 128);
    for (int row = 0; row < 32; ++row) {
        int mult[max_width/16];
        // Move the maximum between tiles, including the last scale of the group.
        const int max_block = row == 31 ? blocks - 1 : (row * 13) % blocks;
        if (g16) {
            // Independent G16 scales, a zero channel and subnormals.
            const unsigned peak = row == 0 ? 0 : row == 1 ? 5 : 19 + 7 * row;
            peak_sf[row] = (float) decode(peak) * 0x1p-17f;
            for (int b = 0; b < blocks; ++b) {
                unsigned sc = b == max_block ? peak : (peak * (b%4 + 1)) / 5;
                raw[(b/4 + 1)*stride - 128 + b%4*32 + row] = sc;
                mult[b] = ratio(sc, peak);
            }
        } else {
            // Alternate scale signs and use a 4:1 magnitude ratio.
            peak_sf[row] = row ? (float)(1 << (row%8)) / 1024.f : 0.f;
            for (int b = 0; b < blocks; ++b) {
                const int sign = (b ^ (row >> 1)) & 1 ? -1 : 1;
                const int large = b == max_block;
                __fp16 sc = (__fp16)(peak_sf[row] * sign * (large ? 1.f : 0.25f));
                memcpy(raw + (b+1)*stride - 128 + row*2, &sc, 2);
                mult[b] = row ? sign * (large ? 127 : 32) : 0;
            }
        }
        for (int k = 0; k < width; ++k) {
            state = state * 1664525u + 1013904223u;
            uint8_t * tile = raw + (k/64) * (g16 ? 1 : 2) * stride;
            unsigned code = state >> 24;
            if (type == HTP_TYPE_IQ2_NL_G16 && width > 64) {
                // All 256 packed bytes, rotating them past the zero channel.
                const unsigned byte = (row*4 + k%4 + (k/16)*128 + (k/64)*13) & 255;
                code = byte >> (2 * (k/4 % 4));
            }
            int product = put_code(tile, type, row, k%64, code) * mult[k/block];
            const int tie = k/4 % 2;
            if (fwht) {
                unsigned i = k % 32;
                int sign = __builtin_parity(i & (i >> 1)) ? -1 : 1;
                q[row][k] = (product * sign + 8 - tie) >> 4;
            } else {
                q[row][k] = (product + 64 - tie) >> 7;
            }
        }
        if (fwht) {
            for (int k = 0; k < width; k += 32) {
                transform(q[row] + k);
            }
            for (int k = 0; k < width; ++k) {
                int scaled = (q[row][k] + (1 << (shift - 1)) - (k/4 % 2)) >> shift;
                q[row][k] = scaled < -128 ? -128 : scaled > 127 ? 127 : scaled;
            }
        }
    }
    w8_pack_group(raw, type, width/32, (uint8_t *) packed, scales, (HVX_Vector *) bias, fwht);
    for (int i = 0; i < 128; ++i) {
        EXPECT(packed[width/32*2048 + i] == 0x55, "W8 group overrun at %d\n", i);
    }
    for (int row = 0; row < 32; ++row) {
        int sum = 0, l1 = 0;
        for (int k = 0; k < width; ++k) {
            int pos = k/32*2048 + (k%32)/4*128 + row*4 + k%4;
            int got = packed[pos];
            int want = q[row][k];
            EXPECT(got == want, "type=%d FWHT=%d width=%d r=%d k=%d got=%d want=%d\n",
                   type, fwht, width, row, k, got, want);
            EXPECT(packed[pos+1024] == 0x55, "Adjacent W8 tile overwritten\n");
            sum += want;
            l1 += abs(want);
        }
        int p = 0;
        while (l1 * 128 >= (32768 << p)) ++p;
        int ib = (32768 << p) + ((1 << p) >> 1) - sum * 128;
        EXPECT(bias[0][row] == (16-p)*1024 && bias[2][row] == (24-p)*1024 &&
               bias[1][row] == ib && bias[3][row] == ib, "type=%d bias r=%d p=%d ib=%d\n", type, row, p, ib);
        float dw = peak_sf[row] * (fwht ? (1 << (shift - 1)) : 128) * (1 << p) / 127.f;
        if (type == HTP_TYPE_Q4_0) dw /= 16;
        EXPECT(fabsf(scales[row] - dw) <= 1e-5f * fabsf(dw) + 1e-25f,
               "type=%d scale r=%d got=%g want=%g\n", type, row, (double)scales[row], (double)dw);
    }
    return 0;
}

// The routed epilogue replaces the four-vector F32 GLU in glu-ops.c. Even a
// one-ULP change here can affect top-k routing in a later layer.
#if __HVX_ARCH__ >= 79
static int check_routed_swiglu(void) {
    static const float edges[] = {-128, -85.01f, -85, -84.99f, -1, 0, 1, 17.99f, 18, 18.01f, 128};
    float gate[128] ALIGNED, up[128] ALIGNED, result[128] ALIGNED, ref[128] ALIGNED;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector min_x = hvx_vec_splat_f32(-85.0f);
    uint32_t rng = 1;
    for (int trial = 0; trial < 128; ++trial) {
        for (int i = 0; i < 128; ++i) {
            rng = rng * 1664525u + 1013904223u;
            gate[i] = trial == 0 ? edges[i % (sizeof(edges) / sizeof(edges[0]))]
                                 : ((int)(rng >> 8) - (1 << 23)) * (trial & 1 ? 0x1p-19f : 0x1p-16f);
            rng = rng * 1664525u + 1013904223u;
            up[i] = ((int)(rng >> 8) - (1 << 23)) * 0x1p-20f;
        }
        const HVX_Vector * g = (const HVX_Vector *) gate;
        const HVX_Vector * u = (const HVX_Vector *) up;
        HVX_Vector sig[4];
        hvx_vec_sigmoid_f32x4(g[0], g[1], g[2], g[3], &sig[0], &sig[1], &sig[2], &sig[3]);
        for (int i = 0; i < 4; ++i) {
            HVX_Vector gu = Q6_Vqf32_vmpy_VsfVsf(g[i], u[i]);
            HVX_Vector out = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(gu, Q6_Vqf32_vadd_VsfVsf(sig[i], zero)));
            hvx_vmem(ref + 32*i) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(g[i], min_x), out, zero);
        }
        for (int i = 0; i < 4; i += 2) {
            HVX_Vector a, b;
            hvx_vec_swiglu_f32_x2_impl(g[i], u[i], g[i+1], u[i+1], &a, &b, true);
            hvx_vmem(result + 32*i) = a;
            hvx_vmem(result + 32*(i+1)) = b;
        }
        for (int i = 0; i < 128; ++i) {
            EXPECT(memcmp(&result[i], &ref[i], sizeof(float)) == 0,
                   "routed SwiGLU trial=%d lane=%d gate=%g got=%g want=%g\n",
                   trial, i, (double) gate[i], (double) result[i], (double) ref[i]);
        }
    }
    return 0;
}
#endif

int main(void) {
#if __HVX_ARCH__ >= 79
    if (check_routed_swiglu()) return 1;
#endif
    if (check_ratios() || check_fwht() || check_a8()) return 1;
    const int types[] = {HTP_TYPE_IQ3_NL_G16, HTP_TYPE_IQ2_NL_G16, HTP_TYPE_IQ5_NL_G16,
                         HTP_TYPE_IQ4_NL, HTP_TYPE_Q4_0, HTP_TYPE_Q8_0};
    for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        // A single tile pair, a partial group, and the smallest full group.
        for (int fwht = 0; fwht <= 1; ++fwht) {
            if (check_weight(types[i], fwht, 64) || check_weight(types[i], fwht, 192) ||
                check_weight(types[i], fwht, 256)) return 1;
            if (types[i] == HTP_TYPE_IQ3_NL_G16 && check_weight(types[i], fwht, 2048)) return 1;
        }
    }
    puts("PASS: INT HMX packing for six types, bias, activation, FWHT and UE5M3 ratios");
    return 0;
}
