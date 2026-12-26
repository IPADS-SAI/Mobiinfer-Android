// Host-only unit test for non-32-aligned K (ne[0] % 32 != 0) unquantized float
// tiled weight repacking/unpacking (e.g., Qwen3-VL / Qwen3.5 / Qwen4 ViT ffn_down
// [4304, 1152] F16) and single-threaded / multi-threaded column-tile splitting.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "htp-repack.h"

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
void ggml_backend_tensor_memset(struct ggml_tensor *, uint8_t, size_t, size_t) {}
void ggml_backend_tensor_set(struct ggml_tensor *, const void *, size_t, size_t) {}
}

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char * msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static size_t tiled_alloc_bytes(const ggml_tensor * t) {
    const int64_t ne0 = (t->ne[0] + 31) & ~int64_t(31);
    const int64_t ne1 = (t->ne[1] + 31) & ~int64_t(31);
    const size_t tiled_size = htp_tiled_row_size(t->type, ne0) * (size_t) ne1 * (size_t) t->ne[2] * (size_t) t->ne[3];
    return std::max(tiled_size, ggml_nbytes(t));
}

static void verify_f16_tile_padding_zeros(const uint8_t * tiled_buf, int64_t ne0, int64_t ne1, const char * label) {
    const int n_col_tiles = (int) (((ne1 + 31) & ~int64_t(31)) / 32);
    const int n_k_tiles   = (int) (((ne0 + 31) & ~int64_t(31)) / 32);
    bool all_zero = true;
    for (int ct = 0; ct < n_col_tiles; ++ct) {
        for (int kt = 0; kt < n_k_tiles; ++kt) {
            const uint16_t * tile = (const uint16_t *) (tiled_buf + ((size_t) ct * n_k_tiles + kt) * HTP_TENSOR_TILE_SIZE_F16);
            for (int cp = 0; cp < 16; ++cp) {
                const int64_t c0 = (int64_t) kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; ++row) {
                    const int64_t r = (int64_t) ct * 32 + row;
                    if (r >= ne1 || c0 >= ne0) {
                        if (tile[cp * 64 + row * 2 + 0] != 0) {
                            all_zero = false;
                        }
                    }
                    if (r >= ne1 || c1 >= ne0) {
                        if (tile[cp * 64 + row * 2 + 1] != 0) {
                            all_zero = false;
                        }
                    }
                }
            }
        }
    }
    check(all_zero, label);
}

static void test_f16_roundtrip(ggml_context * ctx, int64_t ne0, int64_t ne1, bool single_thread, const char * label) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne0, ne1);
    ggml_set_name(t, "v.blk.0.ffn_down.weight");
    check(htp_is_tiled_weight_tensor(t), label);

    const size_t raw_bytes   = ggml_nbytes(t);
    const size_t alloc_bytes = tiled_alloc_bytes(t);
    std::vector<uint16_t> src((size_t) ne0 * (size_t) ne1);
    for (int64_t r = 0; r < ne1; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            const float val = std::sin((float) (r * 131 + c * 17) * 0.01f) * 2.5f;
            src[(size_t) r * (size_t) ne0 + (size_t) c] = ggml_fp32_to_fp16(val);
        }
    }

    // Fill destination with non-zero poison to prove padding slots are explicitly zeroed.
    std::vector<uint8_t> dst(alloc_bytes, 0xA5);
    t->data = dst.data();

    if (single_thread) {
        htp_repack_tensor_tiled_st(t, src.data(), raw_bytes);
    } else {
        htp_repack_tensor_tiled(t, src.data(), raw_bytes);
    }

    verify_f16_tile_padding_zeros(dst.data(), ne0, ne1, "F16 tiled padding slots are zeroed");

    std::vector<uint16_t> unpacked((size_t) ne0 * (size_t) ne1, 0xDEAD);
    htp_unpack_tensor_tiled(unpacked.data(), t, 0, raw_bytes);
    check(unpacked == src, "F16 repack/unpack bit-exact roundtrip");
}

static void test_f32_roundtrip(ggml_context * ctx, int64_t ne0, int64_t ne1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(t, "v.blk.0.proj.weight");
    check(htp_is_tiled_weight_tensor(t), "F32 non-32-aligned ne0 is tileable");

    const size_t raw_bytes   = ggml_nbytes(t);
    const size_t alloc_bytes = tiled_alloc_bytes(t);
    std::vector<float> src((size_t) ne0 * (size_t) ne1);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = std::cos((float) i * 0.037f) * 3.0f;
    }

    std::vector<uint8_t> dst(alloc_bytes, 0x5A);
    t->data = dst.data();
    htp_repack_tensor_tiled(t, src.data(), raw_bytes);
    verify_f16_tile_padding_zeros(dst.data(), ne0, ne1, "F32 tiled padding slots are zeroed");

    std::vector<float> unpacked(src.size(), 0.0f);
    htp_unpack_tensor_tiled(unpacked.data(), t, 0, raw_bytes);
    bool exact_fp16 = true;
    for (size_t i = 0; i < src.size(); ++i) {
        const float expected = ggml_fp16_to_fp32(ggml_fp32_to_fp16(src[i]));
        if (unpacked[i] != expected) {
            exact_fp16 = false;
            break;
        }
    }
    check(exact_fp16, "F32 repack/unpack matches exact FP16 conversion");
}

static void test_iq3_xxs_roundtrip(ggml_context * ctx, int64_t ne0, int64_t ne1, int64_t ne2, bool single_thread, const char * label) {
    ggml_tensor * t = (ne2 > 1)
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_XXS, ne0, ne1, ne2)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_XXS, ne0, ne1);
    ggml_set_name(t, ne2 > 1 ? "blk.0.ffn_gate_exps.weight" : "blk.0.attn_q.weight");
    check(htp_is_tiled_weight_tensor(t), label);
    check(htp_tiled_row_size(GGML_TYPE_IQ3_XXS, ne0) == ggml_row_size(GGML_TYPE_IQ3_XXS, ne0),
          "IQ3_XXS tiled row size has zero byte inflation");

    const size_t raw_bytes   = ggml_nbytes(t);
    const size_t alloc_bytes = tiled_alloc_bytes(t);
    std::vector<uint8_t> src(raw_bytes);
    uint32_t rng = (uint32_t) (0x9E3779B9u ^ (uint32_t) ne0 ^ ((uint32_t) ne1 << 8) ^ ((uint32_t) ne2 << 16));
    for (size_t i = 0; i < raw_bytes; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        src[i] = (uint8_t) (rng & 0xFFu);
    }

    std::vector<uint8_t> dst(alloc_bytes, 0xA5);
    t->data = dst.data();
    if (single_thread) {
        htp_repack_tensor_tiled_st(t, src.data(), raw_bytes);
    } else {
        htp_repack_tensor_tiled(t, src.data(), raw_bytes);
    }

    std::vector<uint8_t> unpacked(raw_bytes, 0x5A);
    htp_unpack_tensor_tiled(unpacked.data(), t, 0, raw_bytes);
    check(unpacked == src, label);
}

static void test_single_and_subtile_unpack(ggml_context * ctx, ggml_type qtype, int64_t ne0, int64_t ne1, const char * label) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, qtype, ne0, ne1);
    ggml_set_name(t, "output.weight");
    check(htp_is_tiled_weight_tensor(t), label);

    const size_t row_bytes   = ggml_row_size(qtype, ne0);
    const size_t raw_bytes   = ggml_nbytes(t);
    const size_t alloc_bytes = tiled_alloc_bytes(t);
    std::vector<uint8_t> src(raw_bytes);
    if (qtype == GGML_TYPE_Q3_K) {
        // Build valid Q3_K quantized blocks via ggml_quantize_chunk so FP16 scales are realistic
        std::vector<float> f32((size_t) ne0 * (size_t) ne1);
        for (size_t i = 0; i < f32.size(); ++i) {
            f32[i] = std::sin((float) (i * 17 + 3) * 0.013f) * 0.8f;
        }
        for (int64_t r = 0; r < ne1; ++r) {
            ggml_quantize_chunk(qtype, f32.data() + (size_t) r * (size_t) ne0, src.data() + (size_t) r * row_bytes, 0, 1, ne0, nullptr);
        }
    } else {
        uint32_t rng = (uint32_t) (0x243F6A88u ^ (uint32_t) ne0 ^ ((uint32_t) ne1 << 11) ^ ((uint32_t) qtype << 20));
        for (size_t i = 0; i < raw_bytes; ++i) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            src[i] = (uint8_t) (rng & 0xFFu);
        }
    }

    std::vector<uint8_t> tiled(alloc_bytes, 0xA5);
    t->data = tiled.data();
    htp_repack_tensor_tiled(t, src.data(), raw_bytes);

    // 1. Full tensor unpack
    std::vector<uint8_t> full_unpacked(raw_bytes, 0x5A);
    htp_unpack_tensor_tiled(full_unpacked.data(), t, 0, raw_bytes);
    if (qtype == GGML_TYPE_Q3_K) {
        // Q3_K tiled layout stores fp16(d * scale[j]), so verify dequantized values match closely
        const auto * traits = ggml_get_type_traits(qtype);
        std::vector<float> a((size_t) ne0), b((size_t) ne0);
        float max_diff = 0.0f;
        for (int64_t r = 0; r < ne1; ++r) {
            traits->to_float(src.data() + (size_t) r * row_bytes, a.data(), ne0);
            traits->to_float(full_unpacked.data() + (size_t) r * row_bytes, b.data(), ne0);
            for (int64_t c = 0; c < ne0; ++c) {
                max_diff = std::max(max_diff, std::fabs(a[c] - b[c]));
            }
        }
        check(max_diff < 1e-3f, "Q3_K full tiled unpack matches dequantized weights");
    } else {
        check(full_unpacked == src, label);
    }

    // 2. Single-row unpack for EVERY row matches full_unpacked bit-for-bit
    bool all_single_exact = true;
    std::vector<uint8_t> one_row(row_bytes);
    for (int64_t r = 0; r < ne1; ++r) {
        std::fill(one_row.begin(), one_row.end(), 0x3C);
        htp_unpack_tensor_tiled(one_row.data(), t, (size_t) r * row_bytes, row_bytes);
        if (std::memcmp(one_row.data(), full_unpacked.data() + (size_t) r * row_bytes, row_bytes) != 0) {
            all_single_exact = false;
            break;
        }
    }
    check(all_single_exact, label);

    // 3. Cross-tile sub-range unpack (rows [29..36), crossing ct=0 -> ct=1 boundary)
    if (ne1 >= 40) {
        const int64_t r_start = 29;
        const int64_t r_count = 7;
        std::vector<uint8_t> sub_rows((size_t) r_count * row_bytes, 0x7E);
        htp_unpack_tensor_tiled(sub_rows.data(), t, (size_t) r_start * row_bytes, (size_t) r_count * row_bytes);
        check(std::memcmp(sub_rows.data(), full_unpacked.data() + (size_t) r_start * row_bytes, (size_t) r_count * row_bytes) == 0,
              label);
    }

    // 4. Unaligned sub-row read (partial block slice inside a row) for all tested quant types
    if (row_bytes > 24 && ne1 >= 35) {
        const size_t sub_off = (size_t) 33 * row_bytes + 7;
        const size_t sub_len = row_bytes - 13;
        std::vector<uint8_t> sub_bytes(sub_len, 0x99);
        htp_unpack_tensor_tiled(sub_bytes.data(), t, sub_off, sub_len);
        check(std::memcmp(sub_bytes.data(), full_unpacked.data() + sub_off, sub_len) == 0,
              "unaligned sub-row unpack bit-exact");
    }
}

static void test_q4_0_single_and_subtile_unpack(ggml_context * ctx, int64_t ne0, int64_t ne1, const char * label) {
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q4_0, ne0, ne1, label);
}

int main() {
    ggml_init_params params { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "FATAL: ggml_init failed\n");
        return 1;
    }

    // Eligibility checks
    {
        ggml_tensor * f16_4304 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4304, 1152);
        ggml_set_name(f16_4304, "v.blk.0.ffn_down.weight");
        check(htp_is_tiled_weight_tensor(f16_4304), "F16 [4304, 1152] accepted");

        ggml_tensor * bf16_48 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 48, 33);
        ggml_set_name(bf16_48, "v.blk.0.bf16.weight");
        check(htp_is_tiled_weight_tensor(bf16_48), "BF16 [48, 33] accepted");

        ggml_tensor * f16_small = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 64);
        ggml_set_name(f16_small, "v.small.weight");
        check(!htp_is_tiled_weight_tensor(f16_small), "F16 ne0 < 32 rejected");

        ggml_tensor * f16_1d = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4304, 1);
        ggml_set_name(f16_1d, "v.vec.weight");
        check(!htp_is_tiled_weight_tensor(f16_1d), "F16 ne1 == 1 rejected");

        ggml_tensor * cache_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4304, 64);
        ggml_set_name(cache_f16, "cache_v_l0");
        check(!htp_is_tiled_weight_tensor(cache_f16), "cache_* F16 [4304, 64] still rejected");

        // Quantized non-32-aligned ne0 must stay rejected (note ggml_new_tensor_2d enforces
        // blck_size, so test Q4_0 with ne0=32 accepted and verify Q4_K ne0=256 accepted).
        ggml_tensor * q4_32 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 32);
        ggml_set_name(q4_32, "blk.0.q4.weight");
        check(htp_is_tiled_weight_tensor(q4_32), "Q4_0 [32, 32] accepted");
    }

    // Roundtrip + zero-padding tests across shapes (including prime/odd n_col_tiles & Qwen4 ViT shape)
    test_f16_roundtrip(ctx, 4304, 1152, false, "F16 [4304, 1152] MT");
    test_f16_roundtrip(ctx, 4304, 1152, true,  "F16 [4304, 1152] ST");
    test_f16_roundtrip(ctx, 47,   35,   false, "F16 [47, 35] MT (odd ne0 & ne1)");
    test_f16_roundtrip(ctx, 1152, 4304, false, "F16 [1152, 4304] MT (n_col_tiles=135, non-mult-of-4)");
    test_f32_roundtrip(ctx, 48,   65);
    test_iq3_xxs_roundtrip(ctx, 256,  32,  1, false, "IQ3_XXS [256, 32] MT");
    test_iq3_xxs_roundtrip(ctx, 512,  64,  1, true,  "IQ3_XXS [512, 64] ST");
    test_iq3_xxs_roundtrip(ctx, 2048, 35,  1, false, "IQ3_XXS [2048, 35] MT (non-32-aligned ne1)");
    test_iq3_xxs_roundtrip(ctx, 512,  64,  4, false, "IQ3_XXS [512, 64, 4] 3D MoE MT");
    test_q4_0_single_and_subtile_unpack(ctx, 2048, 70, "Q4_0 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_IQ2_NL,     2048, 70, "IQ2_NL [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_IQ3_NL,     2048, 70, "IQ3_NL [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_IQ2_NL_G16, 2048, 70, "IQ2_NL_G16 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_IQ3_NL_G16, 2048, 70, "IQ3_NL_G16 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_IQ5_NL_G16, 2048, 70, "IQ5_NL_G16 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q3_K,   2048, 70, "Q3_K [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q4_1,   2048, 70, "Q4_1 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q5_0,   2048, 70, "Q5_0 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q5_1,   2048, 70, "Q5_1 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_MXFP4,  2048, 70, "MXFP4 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q8_0,   2048, 70, "Q8_0 [2048, 70] single-row & cross-tile unpack");
    test_single_and_subtile_unpack(ctx, GGML_TYPE_Q1_0,   2048, 70, "Q1_0 [2048, 70] single-row & cross-tile unpack");

    ggml_free(ctx);

    std::printf("test-repack-unaligned-k: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
