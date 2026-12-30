// Pure-host unit & contract test for PR #603 correctness fixes:
//   1. htp_unpack_tensor_tiled non-row-aligned partial reads, cross-slice unaligned
//      reads, boundary lengths, unaligned dst buffers, and re-upload round-trips
//      across Q5_0 / Q5_1 and shared tiled formats (Q4_0, Q4_1, Q8_0, MXFP4, F16,
//      F32, BF16, Q2_K, Q4_K, Q5_K, Q6_K, Q1_0).
//   2. Small dense quantized MUL_MAT with F16 activations (including K=128, M=64, N=1):
//      eligible for HMX down to N=1 when HMX is available, and declined by HVX when
//      HMX is unavailable (forced HVX / n_hmx == 0).
//   3. Row-offset views into a tiled base tensor:
//      ggml_hexagon_tensor_find_tiled_base resolves the logical view offset;
//      GET_ROWS / GET_ROWS_TRANSPOSE / GET_ROWS_MEAN_POOL reject untiled views
//      into a tiled base while preserving direct tiled GET_ROWS and pre-tiled
//      alloc-only views.
//   4. Oversized QSA block-pick indices retain the DDR bypass after scheduler copies.

#include "ggml.h"
#include "ggml-backend.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp-repack.h"
#include "htp/get-rows-ops.h"
#include "htp/matmul-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// -----------------------------------------------------------------------------
// Minimal host stubs for symbols referenced by htp-kparams.cpp
// -----------------------------------------------------------------------------
int      opt_arch                       = 79;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 6;
int      opt_nhmx                       = 1;
size_t   opt_vmem                       = 0;
int      opt_etm                        = 0;
int      opt_verbose                    = 0;
int      opt_profile                    = 0;
bool     opt_hostbuf                    = false;
bool     opt_dma64                      = false;
int      opt_power_mode                 = 0;
size_t   opt_mbuf_dyn                   = 0;
size_t   opt_mbuf_static                = 0;
size_t   opt_mbuf_total                 = 0;
int      opt_mm_select                  = 2;
bool     opt_moe_hmx_pipeline           = false;
bool     opt_moe_hmx_serial             = false;
int      opt_mm_moe_hvx_first_max_nrows = 0;
int      opt_mm_dense_hvx_max_rows      = -1;
int      opt_fa_select                  = 2;
int      opt_fa_split                   = 1;
int      opt_li_select                  = 2;
int      opt_gdn_select                 = 2;
int      opt_ar_select                  = 2;
int      opt_ar_scatter                 = 1;
int      opt_opbatch                    = 0;
int      opt_opqueue                    = 0;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int      opt_rt_repack                  = 1;
int      opt_fuse_wnorm                 = 1;
int      opt_vtcm_pin                   = 0;

struct ggml_hexagon_session {
    const char * name       = "HTP0-host-test";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 6;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->name; }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return sess->vtcm_size; }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev_count; }
bool         htp_session_has_capability(const struct ggml_hexagon_session *, uint32_t) { return true; }
bool         htp_session_tensor_is_extended(const struct ggml_hexagon_session *, const struct ggml_tensor *) { return false; }

bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *);
bool ggml_hexagon_slab_nx_fuse_enabled();
void ggml_hexagon_slab_note_nx_fusion(bool);

bool ggml_hexagon_tensor_extra_is_owned(const struct ggml_tensor *) { return true; }
bool ggml_hexagon_tensor_is_pending_compact(const struct ggml_tensor *) { return false; }
bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) \
    do { \
        if (cond) { \
            ++g_pass; \
        } else { \
            ++g_fail; \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
    } while (0)

static size_t tiled_alloc_bytes(const ggml_tensor * t) {
    const int64_t ne0 = (t->ne[0] + 31) & ~int64_t(31);
    const int64_t ne1 = (t->ne[1] + 31) & ~int64_t(31);
    const size_t tiled_size = htp_tiled_row_size(t->type, ne0) * (size_t) ne1 *
                              (size_t) t->ne[2] * (size_t) t->ne[3];
    return (std::max)(tiled_size, ggml_nbytes(t));
}

static void fill_raw_tensor(ggml_type tp, int64_t K, int64_t rows, int64_t slices,
                            uint32_t seed, std::vector<uint8_t> & raw) {
    const size_t row_bytes = ggml_row_size(tp, K);
    const size_t total     = row_bytes * (size_t) rows * (size_t) slices;
    raw.resize(total);

    if (tp == GGML_TYPE_F32) {
        float * p = reinterpret_cast<float *>(raw.data());
        for (size_t i = 0; i < (size_t) K * rows * slices; ++i) {
            // Use values representable cleanly in FP16 so round-trip is exact.
            const int v = (int) ((i * 17u + seed * 31u) % 65u) - 32;
            p[i] = (float) v * 0.25f;
        }
    } else if (tp == GGML_TYPE_F16) {
        uint16_t * p = reinterpret_cast<uint16_t *>(raw.data());
        for (size_t i = 0; i < (size_t) K * rows * slices; ++i) {
            const float val = std::sin((float) (i * 11u + seed * 7u) * 0.03f) * 2.0f;
            p[i] = ggml_fp32_to_fp16(val);
        }
    } else if (tp == GGML_TYPE_BF16) {
        ggml_bf16_t * p = reinterpret_cast<ggml_bf16_t *>(raw.data());
        for (size_t i = 0; i < (size_t) K * rows * slices; ++i) {
            const int v = (int) ((i * 13u + seed * 19u) % 33u) - 16;
            p[i] = ggml_fp32_to_bf16((float) v * 0.5f);
        }
    } else if (ggml_get_type_traits(tp)->from_float_ref != nullptr) {
        std::vector<float> f32((size_t) K * rows * slices);
        for (size_t i = 0; i < f32.size(); ++i) {
            f32[i] = std::sin((float) (i * 13u + seed * 29u + 7u) * 0.031f) * 2.0f;
        }
        ggml_quantize_chunk(tp, f32.data(), raw.data(), 0, rows * slices, K, nullptr);
    } else {
        uint32_t x = 0x13579BDFu ^ (seed * 2654435761u);
        for (size_t i = 0; i < total; ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            raw[i] = (uint8_t) (x & 0xFFu);
        }
    }
}

// Verify exact byte-range unpack using an exact-sized heap allocation (so ASan catches
// any 1-byte overflow) PLUS an odd-aligned destination pointer (for UBSan).
static void verify_range(const ggml_tensor * t, const std::vector<uint8_t> & ref,
                         size_t off, size_t len, const char * tag) {
    if (len == 0) {
        uint8_t sentinel = 0x5A;
        htp_unpack_tensor_tiled(&sentinel, t, off, 0);
        CHECK(sentinel == 0x5A, "%s zero-len touched output", tag);
        return;
    }

    // 1. Exact-sized allocation for ASan OOB detection.
    std::vector<uint8_t> exact(len, 0xCC);
    htp_unpack_tensor_tiled(exact.data(), t, off, len);
    CHECK(std::memcmp(exact.data(), ref.data() + off, len) == 0,
          "%s exact-alloc mismatch (off=%zu len=%zu)", tag, off, len);

    // 2. Intentionally misaligned destination (+1 byte) + leading/trailing sentinels for UBSan.
    std::vector<uint8_t> padded(len + 2, 0xA5);
    htp_unpack_tensor_tiled(padded.data() + 1, t, off, len);
    CHECK(padded[0] == 0xA5 && padded[len + 1] == 0xA5 &&
          std::memcmp(padded.data() + 1, ref.data() + off, len) == 0,
          "%s unaligned-dst mismatch/overflow (off=%zu len=%zu)", tag, off, len);
}

static void test_partial_reads_for_type(ggml_context * ctx, ggml_type tp,
                                        int64_t K, int64_t rows, int64_t slices) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, tp, K, rows, slices);
    ggml_set_name(t, "blk.0.ffn_gate.weight");
    const size_t row_bytes   = ggml_row_size(tp, K);
    const size_t total_bytes = ggml_nbytes(t);

    std::vector<uint8_t> raw;
    fill_raw_tensor(tp, K, rows, slices, (uint32_t) (tp * 100 + K), raw);

    std::vector<uint8_t> tiled(tiled_alloc_bytes(t), 0xEE);
    t->data = tiled.data();
    htp_repack_tensor_tiled(t, raw.data(), total_bytes);

    // Baseline full reference unpack (handles lossy float/K-quant encodings consistently;
    // for lossless types verify ref == raw directly).
    std::vector<uint8_t> full(total_bytes, 0xDD);
    htp_unpack_tensor_tiled(full.data(), t, 0, total_bytes);
    if (tp == GGML_TYPE_Q5_0 || tp == GGML_TYPE_Q5_1 || tp == GGML_TYPE_Q4_0 ||
        tp == GGML_TYPE_Q4_1 || tp == GGML_TYPE_Q8_0 || tp == GGML_TYPE_MXFP4 ||
        tp == GGML_TYPE_F16  || tp == GGML_TYPE_F32  || tp == GGML_TYPE_BF16 ||
        tp == GGML_TYPE_Q1_0) {
        CHECK(full == raw, "%s K=%lld full round-trip", ggml_type_name(tp), (long long) K);
    }

    char tag[96];
    std::snprintf(tag, sizeof(tag), "%s K=%lld", ggml_type_name(tp), (long long) K);

    // Exact maintainer reproducer (PR #603): 35 rows x 2 slices, off = 36*row + 7, len = row - 13.
    if (rows == 35 && slices >= 2 && row_bytes > 13) {
        verify_range(t, full, 36 * row_bytes + 7, row_bytes - 13, tag);
    }

    // Zero-length reads at aligned and unaligned offsets.
    verify_range(t, full, 0, 0, tag);
    verify_range(t, full, total_bytes, 0, tag);
    if (total_bytes > 7) {
        verify_range(t, full, 7, 0, tag);
    }

    // 1-byte reads at start, middle, tile boundary, slice boundary, and final byte.
    verify_range(t, full, 0, 1, tag);
    verify_range(t, full, total_bytes - 1, 1, tag);
    if (rows > 32) {
        verify_range(t, full, 32 * row_bytes - 1, 1, tag);
        verify_range(t, full, 32 * row_bytes, 1, tag);
    }

    // Row-aligned 3-row cross-slice read (rows 33, 34 of slice 0 + row 0 of slice 1).
    if (rows >= 35 && slices >= 2) {
        verify_range(t, full, 33 * row_bytes, 3 * row_bytes, tag);
    }

    // Unaligned cross-tile read (spans ct=0 row 31 -> ct=1 row 33).
    if (rows >= 35 && row_bytes > 9) {
        verify_range(t, full, 31 * row_bytes + 5, 2 * row_bytes + 4, tag);
    }

    // Unaligned cross-slice read (starts inside last row of slice 0, ends inside row 1 of slice 1).
    if (slices >= 2 && row_bytes > 9) {
        const size_t cs_off = (size_t) (rows - 1) * row_bytes + (row_bytes - 5);
        const size_t cs_len = 5 + row_bytes + 3;
        if (cs_off + cs_len <= total_bytes) {
            verify_range(t, full, cs_off, cs_len, tag);
        }
    }

    // Unaligned read touching the very end of the tensor.
    if (total_bytes > 17) {
        verify_range(t, full, total_bytes - 17, 17, tag);
    }

    // Re-upload round-trip: repack a second distinct payload into the same tiled buffer.
    std::vector<uint8_t> raw2;
    fill_raw_tensor(tp, K, rows, slices, (uint32_t) (tp * 100 + K + 999), raw2);
    htp_repack_tensor_tiled(t, raw2.data(), total_bytes);
    std::vector<uint8_t> full2(total_bytes, 0xBB);
    htp_unpack_tensor_tiled(full2.data(), t, 0, total_bytes);
    if (tp == GGML_TYPE_Q5_0 || tp == GGML_TYPE_Q5_1 || tp == GGML_TYPE_Q4_0 ||
        tp == GGML_TYPE_Q4_1 || tp == GGML_TYPE_Q8_0) {
        CHECK(full2 == raw2, "%s K=%lld re-upload full round-trip", ggml_type_name(tp), (long long) K);
    }
    if (rows == 35 && slices >= 2 && row_bytes > 13) {
        verify_range(t, full2, 36 * row_bytes + 7, row_bytes - 13, tag);
    }
}

static void test_all_partial_reads() {
    ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr, "ggml_init failed");

    // 1. Exact maintainer matrix for Q5_0, Q5_1, plus shared block-32 and float types.
    const ggml_type b32_types[] = {
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4,
        GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16,
    };
    const int64_t ks_b32[] = { 32, 96, 896, 1056 };
    for (ggml_type tp : b32_types) {
        for (int64_t K : ks_b32) {
            test_partial_reads_for_type(ctx, tp, K, 35, 2);
        }
    }

    // 2. K-quants (QK_K = 256) and Q1_0 (QK1_0 = 128).
    const ggml_type kq_types[] = {
        GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    };
    for (ggml_type tp : kq_types) {
        test_partial_reads_for_type(ctx, tp, 256, 35, 2);
        test_partial_reads_for_type(ctx, tp, 512, 35, 2);
    }
    test_partial_reads_for_type(ctx, GGML_TYPE_Q1_0, 128, 35, 2);
    test_partial_reads_for_type(ctx, GGML_TYPE_Q1_0, 256, 35, 2);

    ggml_free(ctx);
}

static void test_matmul_f16_activation_dispatch() {
    ggml_init_params p = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_hexagon_session sess;

    const ggml_type quant_types[] = {
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
        GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    };
    const int64_t ns[] = { 1, 2, 4, 5, 33 };

    for (ggml_type wtype : quant_types) {
        const int64_t K = (wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q5_K || wtype == GGML_TYPE_Q6_K) ? 256 : 128;
        const int64_t M = 64;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype, K, M);
        ggml_set_name(w, "blk.0.attn_q.weight");

        for (int64_t N : ns) {
            ggml_tensor * act_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
            ggml_tensor * mm_f16  = ggml_mul_mat(ctx, w, act_f16);

            // (a) HMX enabled (opt_mm_select = 2, n_hmx = 1): must route to HMX even at N = 1.
            opt_arch = 79;
            opt_mm_select = 2;
            sess.n_hvx = 6;
            sess.n_hmx = 1;
            {
                htp_opnode op(HTP_OP_MUL_MAT, mm_f16);
                const bool ok = htp_kparams_solve(&sess, op);
                CHECK(ok, "HMX enabled: %s F16 act N=%lld must be supported",
                      ggml_type_name(wtype), (long long) N);
                CHECK(op.kparams<htp_mm_kernel_params>()->kernel_type == HTP_MM_KERNEL_HMX_2D,
                      "HMX enabled: %s F16 act N=%lld must select HMX_2D (got %d)",
                      ggml_type_name(wtype), (long long) N,
                      op.kparams<htp_mm_kernel_params>()->kernel_type);
            }

            // (b) Forced HVX (opt_mm_select = 1): must decline incompatible F16 activation on quantized weight.
            opt_mm_select = 1;
            {
                htp_opnode op(HTP_OP_MUL_MAT, mm_f16);
                const bool ok = htp_kparams_solve(&sess, op);
                CHECK(!ok, "Forced HVX: %s F16 act N=%lld must be declined",
                      ggml_type_name(wtype), (long long) N);
                CHECK(!htp_kparams_check(&sess, mm_f16),
                      "Forced HVX: htp_kparams_check must reject %s F16 act N=%lld",
                      ggml_type_name(wtype), (long long) N);
            }

            // (c) HMX unavailable in hardware (n_hmx = 0, opt_mm_select = 2): must also decline.
            opt_mm_select = 2;
            sess.n_hmx = 0;
            {
                htp_opnode op(HTP_OP_MUL_MAT, mm_f16);
                const bool ok = htp_kparams_solve(&sess, op);
                CHECK(!ok, "No HMX hw: %s F16 act N=%lld must be declined",
                      ggml_type_name(wtype), (long long) N);
            }
            sess.n_hmx = 1;
        }

        // (d) Control: F32 activations at N=1 still use HVX (including forced HVX).
        ggml_tensor * act_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * mm_f32  = ggml_mul_mat(ctx, w, act_f32);
        opt_mm_select = 2;
        {
            htp_opnode op(HTP_OP_MUL_MAT, mm_f32);
            CHECK(htp_kparams_solve(&sess, op), "%s F32 act N=1 must succeed", ggml_type_name(wtype));
            CHECK(op.kparams<htp_mm_kernel_params>()->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK,
                  "%s F32 act N=1 must stay on HVX_QUANT_BLOCK", ggml_type_name(wtype));
        }

        // (e) Batched (ne02 > 1) quantized weight + F16 act: HMX cannot serve tiled batched, HVX cannot serve F16 -> decline.
        ggml_tensor * wb      = ggml_new_tensor_3d(ctx, wtype, K, M, 2);
        ggml_tensor * act_b16 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, 1, 2);
        ggml_tensor * mm_b16  = ggml_mul_mat(ctx, wb, act_b16);
        opt_mm_select = 2;
        sess.n_hmx = 1;
        CHECK(!htp_kparams_check(&sess, mm_b16),
              "Batched tiled %s F16 act must be declined", ggml_type_name(wtype));
    }

    // (f) Control: F16 weights + F16 activations at N=1 remain supported even under forced HVX.
    {
        ggml_tensor * wf16   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 64);
        ggml_tensor * af16   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 1);
        ggml_tensor * mm_f16 = ggml_mul_mat(ctx, wf16, af16);
        opt_mm_select = 1;
        sess.n_hmx = 0;
        htp_opnode op(HTP_OP_MUL_MAT, mm_f16);
        CHECK(htp_kparams_solve(&sess, op), "F16 weight + F16 act N=1 must stay supported on HVX");
    }

    opt_mm_select = 2;
    ggml_free(ctx);
}

static void test_row_offset_view_and_get_rows_contracts() {
    ggml_init_params p = { 8u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_hexagon_session sess;
    sess.n_hvx = 6;
    sess.n_hmx = 1;

    const ggml_type types[] = { GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0 };
    for (ggml_type tp : types) {
        const int64_t K = 128, rows = 35;
        const size_t row_bytes = ggml_row_size(tp, K);

        ggml_tensor * base = ggml_new_tensor_2d(ctx, tp, K, rows);
        ggml_set_name(base, "blk.0.ffn_down.weight");
        ggml_tensor * view1 = ggml_view_2d(ctx, base, K, rows - 1, row_bytes, row_bytes);
        ggml_tensor * view2 = ggml_view_2d(ctx, view1, K, rows - 2, row_bytes, row_bytes);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * gr_base  = ggml_get_rows(ctx, base, idx);
        ggml_tensor * gr_view1 = ggml_get_rows(ctx, view1, idx);
        ggml_tensor * gr_view2 = ggml_get_rows(ctx, view2, idx);

        // 1. Before tiling: base and views are flat; GET_ROWS accepts both as FLAT.
        CHECK(ggml_hexagon_tensor_find_tiled_base(base, nullptr) == nullptr, "untiled base");
        CHECK(!ggml_hexagon_tensor_has_tiled_base(view1), "untiled view1");
        {
            htp_opnode op(HTP_OP_GET_ROWS, gr_view1);
            CHECK(htp_kparams_solve(&sess, op), "untiled view1 GET_ROWS accepted");
            CHECK(op.kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_FLAT,
                  "untiled view1 GET_ROWS is FLAT");
        }

        // 2. After tiling base:
        ggml_hexagon_tensor_set_flags(base, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);

        // 2a. find_tiled_base resolves exact logical view offset (1-level and 2-level views).
        size_t offs = 9999;
        CHECK(ggml_hexagon_tensor_find_tiled_base(base, &offs) == base && offs == 0,
              "tiled base resolves to self with offs=0");
        CHECK(ggml_hexagon_tensor_find_tiled_base(view1, &offs) == base && offs == row_bytes,
              "tiled view1 resolves to base with offs=row_bytes");
        CHECK(ggml_hexagon_tensor_find_tiled_base(view2, &offs) == base && offs == 2 * row_bytes,
              "tiled view2 resolves to base with offs=2*row_bytes");
        CHECK(ggml_hexagon_tensor_has_tiled_base(view1), "view1 has_tiled_base");
        CHECK(ggml_hexagon_tensor_has_tiled_base(view2), "view2 has_tiled_base");
        CHECK(!ggml_hexagon_tensor_has_tiled_base(base), "base itself is not untiled view");

        // 2b. Direct GET_ROWS on tiled base succeeds with TILED kernel.
        {
            htp_opnode op(HTP_OP_GET_ROWS, gr_base);
            CHECK(htp_kparams_solve(&sess, op), "tiled base GET_ROWS succeeds");
            CHECK(op.kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_TILED,
                  "tiled base GET_ROWS uses TILED kernel");
        }

        // 2c. GET_ROWS / GET_ROWS_TRANSPOSE / GET_ROWS_MEAN_POOL on raw view into tiled base MUST be declined.
        CHECK(!htp_kparams_check(&sess, gr_view1), "tiled view1 GET_ROWS must be declined");
        CHECK(!htp_kparams_check(&sess, gr_view2), "tiled view2 GET_ROWS must be declined");
        {
            ggml_tensor * idx32   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 32);
            ggml_tensor * dst_tr  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, K, 1);
            ggml_tensor * dst_mp  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 8);
            struct htp_get_rows_kernel_params kp {};
            CHECK(!htp_kparams_solve_get_rows_transpose(&sess, view1, idx32, dst_tr, &kp),
                  "tiled view1 GET_ROWS_TRANSPOSE must be declined");
            CHECK(!htp_kparams_solve_get_rows_mean_pool(&sess, view1, idx32, dst_mp, 4, 0.25f, &kp),
                  "tiled view1 GET_ROWS_MEAN_POOL must be declined");
            CHECK(htp_kparams_solve_get_rows_transpose(&sess, base, idx32, dst_tr, &kp),
                  "tiled base GET_ROWS_TRANSPOSE must remain supported");
        }

        // 2d. Pre-tiled alloc-only view (carries HTP_TENSOR_TILED directly) resolves to itself with offs=0.
        ggml_tensor * pre_tiled_view = ggml_view_2d(ctx, base, K, rows, row_bytes, 0);
        ggml_hexagon_tensor_set_flags(pre_tiled_view, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        offs = 9999;
        CHECK(ggml_hexagon_tensor_find_tiled_base(pre_tiled_view, &offs) == pre_tiled_view && offs == 0,
              "pre-tiled view resolves to self with offs=0");
        CHECK(!ggml_hexagon_tensor_has_tiled_base(pre_tiled_view),
              "pre-tiled view is not an untiled view over tiled base");
    }

    ggml_free(ctx);
}

static void test_qsa_block_pick_ddr_get_rows() {
    constexpr int64_t width = 2051;
    constexpr int64_t batch = 1024;
    const ggml_hexagon_session sess = { "HTP1" };
    ggml_context * ctx = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
    CHECK(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        return;
    }

    ggml_tensor * cells = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, 4096, batch);
    ggml_tensor * pick = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, width, batch);
    ggml_set_name(pick, "qsa_block_pick_idx");
    ggml_tensor * dst = ggml_get_rows(ctx, cells, pick);
    ggml_tensor * copy = ggml_dup_tensor(ctx, pick);
    CHECK(ggml_nbytes(pick) > sess.vtcm_size, "pick indices must exceed VTCM");
    CHECK(copy->view_src == nullptr, "scheduler copy must have no view source");

    const uint64_t saved_opfusion = opt_opfusion;
    opt_opfusion = HTP_FUSE_TOP_K_MASK;
    htp_get_rows_kernel_params direct = {};
    CHECK(htp_kparams_solve_repeat_get_rows(&sess, cells, pick, dst, &direct),
          "direct QSA pick should solve");
    CHECK(direct.kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE &&
          direct.flags == HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1 &&
          direct.vtcm_size == 0 && direct.n_hvx == sess.n_hvx && direct.total_tasks == width * batch,
          "direct QSA pick should use the SAMETYPE DDR bypass for all indices");

    ggml_set_name(copy, "HTP1#qsa_block_pick_idx#0");
    htp_get_rows_kernel_params copied = {};
    CHECK(htp_kparams_solve_repeat_get_rows(&sess, cells, copy, dst, &copied),
          "scheduler-copied QSA pick should solve");
    CHECK(std::memcmp(&direct, &copied, sizeof(direct)) == 0,
          "scheduler-copied QSA pick should have identical kernel parameters");

    for (const char * name : { "unrelated_idx", "HTP1#unrelated_idx#0", "HTP10#qsa_block_pick_idx#0",
                              "HTP1#qsa_block_pick_idx_extra#0", "HTP1#qsa_block_pick_idx#",
                              "HTP1#qsa_block_pick_idx#0extra" }) {
        ggml_set_name(copy, name);
        CHECK(!htp_kparams_solve_repeat_get_rows(&sess, cells, copy, dst, &copied),
              "oversized indices named %s should be rejected", name);
    }

    opt_opfusion = 0;
    ggml_set_name(copy, "HTP1#qsa_block_pick_idx#0");
    CHECK(!htp_kparams_solve_repeat_get_rows(&sess, cells, copy, dst, &copied),
          "scheduler-copied QSA pick should require TOP_K_MASK fusion to be enabled");
    opt_opfusion = saved_opfusion;
    ggml_free(ctx);
}

static void test_iq3_nl_g16_moe_hmx_hvx_occupancy() {
    CHECK(htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ2_NL_G16) == 8u,
          "IQ2_NL_G16 must return min_live_rows=8");
    CHECK(htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ3_NL) == 8u,
          "IQ3_NL must return min_live_rows=8");
    CHECK(htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ3_NL_G16) == 8u,
          "IQ3_NL_G16 must return min_live_rows=8");
    CHECK(htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ5_NL_G16) == 8u,
          "IQ5_NL_G16 must return min_live_rows=8");
    CHECK(htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ4_NL) == 7u,
          "IQ4_NL must return min_live_rows=7");
    CHECK(htp_mm_weight_uses_compact_q8(HTP_TYPE_IQ2_NL_G16) &&
          htp_mm_weight_uses_compact_q8(HTP_TYPE_IQ3_NL_G16) &&
          htp_mm_weight_uses_compact_q8(HTP_TYPE_IQ5_NL_G16),
          "IQ{2,3,5}_NL_G16 must use compact Q8 HVX activation layout");

    // Sparse tok=66 routed batch: average live rows/expert (~2.1) < 8 -> prefer HVX.
    const uint32_t sparse_66[] = { 2, 3, 1, 0, 4, 2, 7, 0 };
    CHECK(htp_mm_moe_prefer_hvx(sparse_66, 8, htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ3_NL_G16)),
          "sparse IQ3_NL_G16 batch (<8 live rows/tile) must prefer HVX");
    const uint32_t dense_66[] = { 8, 9, 10, 8 };
    CHECK(!htp_mm_moe_prefer_hvx(dense_66, 4, htp_mm_moe_hmx_min_live_rows(HTP_TYPE_IQ3_NL_G16)),
          "dense IQ3_NL_G16 batch (>=8 live rows/tile) keeps HMX");

    // Verify host kparams solver offers HVX fallback (n_prefetch > 0) alongside HMX for tok=66 IQ3_NL_G16.
    ggml_hexagon_session sess = { "HTP0-iq3nlg16", 8u * 1024u * 1024u, 8, 1, 1 };
    ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
    CHECK(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        return;
    }
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_NL_G16, 2048, 512, 256);
    ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, 66);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 66);
    ggml_tensor * dst = ggml_mul_mat_id(ctx, w, act, ids);
    ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);

    htp_opnode op(HTP_OP_MUL_MAT_ID, dst);
    const bool ok = htp_kparams_solve(&sess, op);
    const auto * kp = op.kparams<htp_mm_kernel_params>();
    CHECK(ok, "IQ3_NL_G16 MUL_MAT_ID tok=66 should solve");
    CHECK(kp->n_hmx == 1, "IQ3_NL_G16 tok=66 selects HMX primary plan");
    CHECK(kp->n_prefetch > 0,
          "IQ3_NL_G16 tok=66 must attach HVX fallback n_prefetch>0 for DSP occupancy selector (got %u)",
          (unsigned) kp->n_prefetch);
    ggml_free(ctx);
}

int main() {
    test_all_partial_reads();
    test_matmul_f16_activation_dispatch();
    test_row_offset_view_and_get_rows_contracts();
    test_qsa_block_pick_ddr_get_rows();
    test_iq3_nl_g16_moe_hmx_hvx_occupancy();

    if (g_fail > 0) {
        std::fprintf(stderr, "test-htp-repack-partial: %d passed, %d FAILED\n", g_pass, g_fail);
        return EXIT_FAILURE;
    }
    std::printf("test-htp-repack-partial: %d checks passed\n", g_pass);
    return EXIT_SUCCESS;
}
