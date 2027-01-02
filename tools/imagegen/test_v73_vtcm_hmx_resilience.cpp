// Host unit test for mid-range Hexagon v73 VTCM/HMX capability resilience:
//   1. HMX 2D VTCM mismatch re-solve & non-pipelined fallback on all
//      moss_image.text F16 shapes across 2 MB / 4 MB / 8 MB VTCM budgets.
//   2. Explicit VTCM-too-small error code (-2 -> HTP_STATUS_VTCM_TOO_SMALL)
//      on unsolvable tiny budgets instead of opaque INTERNAL_ERR.
//   3. HVX F16 fallback VTCM fit when HMX FP16 probe disables HMX (n_hmx=0).
//   4. HAP_compute_res valid single-page VTCM sizing (2 MB / 8 MB -> 0 best-fit).
//   5. FP16 HMX 32x32 tile self-probe verification (finite 0x5000 vs zeros,
//      unwritten sentinel, NaN, Inf, partial tail corruption).
//   6. FlashAttention unmasked_direct DDR scratchpad fallback before layout build.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ggml.h"
#if !defined(__hexagon__) && !defined(__aarch64__)
using __fp16 = ggml_fp16_t;
#endif
#include "htp-ops.h"
#include "matmul-ops.h"
#include "flash-attn-ops.h"
#include "htp-v73-resilience.h"

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do {                                              \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,     \
                     ##__VA_ARGS__);                                            \
        ++g_fail;                                                               \
    } else {                                                                    \
        ++g_pass;                                                               \
    }                                                                           \
} while (0)

struct MossTextShape {
    const char * name;
    uint32_t     k;
    uint32_t     n;
    bool         has_bias;
};

constexpr MossTextShape kMossTextShapes[] = {
    { "text_embedder.proj", 4096, 3072, true },
    { "text.attn.qkv",      3072, 9216, true },
    { "text.attn.proj",     3072, 3072, true },
    { "text.ffn.gate_up",   3072, 8192, true },
    { "text.ffn.down",      8192, 3072, true },
};

void test_vtcm_single_page_sizing() {
    // 2 MB (mid-range v73) and 8 MB are NOT valid single-page sizes in
    // HAP_compute_res_attr_set_vtcm_param_v2(); they must select 0 (best fit).
    CHECK(htp_vtcm_single_page_size(2u * 1024u * 1024u) == 0u, "2 MB -> best-fit (0)");
    CHECK(htp_vtcm_single_page_size(8u * 1024u * 1024u) == 0u, "8 MB -> best-fit (0)");
    CHECK(htp_vtcm_single_page_size(3u * 1024u * 1024u) == 0u, "3 MB -> best-fit (0)");
    CHECK(htp_vtcm_single_page_size(0u) == 0u, "0 -> 0");

    // Valid Qualcomm power-of-4 page sizes preserve exact single-page mapping.
    CHECK(htp_vtcm_single_page_size(4u * 1024u) == 4u * 1024u, "4 KB single-page");
    CHECK(htp_vtcm_single_page_size(16u * 1024u) == 16u * 1024u, "16 KB single-page");
    CHECK(htp_vtcm_single_page_size(64u * 1024u) == 64u * 1024u, "64 KB single-page");
    CHECK(htp_vtcm_single_page_size(256u * 1024u) == 256u * 1024u, "256 KB single-page");
    CHECK(htp_vtcm_single_page_size(1024u * 1024u) == 1024u * 1024u, "1 MB single-page");
    CHECK(htp_vtcm_single_page_size(4u * 1024u * 1024u) == 4u * 1024u * 1024u, "4 MB single-page");
    CHECK(htp_vtcm_single_page_size(16u * 1024u * 1024u) == 16u * 1024u * 1024u, "16 MB single-page");
}

void test_hmx_fp16_probe_verification() {
    std::vector<uint16_t> tile(1024, 0x5000u); // 32.0 in IEEE 754 FP16
    CHECK(htp_hmx_fp16_probe_verify(tile.data(), tile.size()) == 1, "valid 32.0 tile passes");

    // Unwritten sentinel (HMX no-op)
    std::vector<uint16_t> sentinel(1024, 0x5555u);
    CHECK(htp_hmx_fp16_probe_verify(sentinel.data(), sentinel.size()) == 0, "unwritten sentinel rejected");

    // All zeros (missing FP16 HMX hardware)
    std::vector<uint16_t> zeros(1024, 0x0000u);
    CHECK(htp_hmx_fp16_probe_verify(zeros.data(), zeros.size()) == 0, "all-zero output rejected");

    // Quiet NaN / +Inf / -Inf injected at arbitrary index
    for (uint16_t bad : { uint16_t(0x7e00u), uint16_t(0x7c00u), uint16_t(0xfc00u), uint16_t(0x3c00u) }) {
        std::vector<uint16_t> corrupted = tile;
        corrupted[1023] = bad;
        CHECK(htp_hmx_fp16_probe_verify(corrupted.data(), corrupted.size()) == 0,
              "tail corruption 0x%04x rejected", (unsigned) bad);
    }
    CHECK(htp_hmx_fp16_probe_verify(nullptr, 1024) == 0, "null output rejected");
    CHECK(htp_hmx_fp16_probe_verify(tile.data(), 0) == 0, "empty output rejected");
}

void test_moss_text_host_dsp_vtcm_mismatch_resolve() {
    constexpr size_t kVtcm8M = 8u * 1024u * 1024u;
    constexpr size_t kVtcm4M = 4u * 1024u * 1024u;
    constexpr size_t kVtcm2M = 2u * 1024u * 1024u;
    constexpr size_t kVtcmTiny = 512u * 1024u;

    const uint32_t token_lens[] = { 16u, 32u, 64u, 128u, 256u, 512u };
    const int thread_counts[] = { 2, 4 };

    // 1. Exact reproduction of host(8MB) -> DSP(2MB) mismatch on moss_image.text.
    //    Host solves for 8 MB VTCM; DSP only has 2 MB VTCM.
    //    Baseline hmx_mm_2d_f32 overflowed VTCM and returned -1 -> HTP_STATUS_INTERNAL_ERR.
    //    Fixed htp_mm_hmx_resolve_2d_layout_for_vtcm must re-solve cleanly (rc >= 0)
    //    and produce L.total_bytes <= 2 MB on EVERY moss_image.text shape (both raw & tiled F16).
    for (const auto & shape : kMossTextShapes) {
        const size_t bias_bytes = shape.has_bias ? (size_t) shape.n * sizeof(float) : 0u;
        for (uint32_t m : token_lens) {
            const uint32_t m_pad = hex_round_up(m > 32u ? m : 32u, 32);
            const bool init_pipe = htp_mm_hmx_pipeline(m);
            for (int n_threads : thread_counts) {
                for (bool weight_tiled : { false, true }) {
                    size_t host_mc = 0, host_nc = 0, host_vtcm = 0;
                    int host_act_threads = 0;
                    const bool host_ok = htp_mm_hmx_solve_2d_params(
                        HTP_TYPE_F16, shape.k, 0, shape.n, m_pad, m,
                        n_threads, init_pipe, false, 0, bias_bytes, weight_tiled,
                        kVtcm8M, HTP_MM_HMX_WREFILL_LEGACY, 0, 0,
                        &host_mc, &host_nc, &host_act_threads, &host_vtcm, 0, 0);
                    CHECK(host_ok, "host 8MB solve succeeds for %s m=%u thr=%d tiled=%d",
                          shape.name, m, n_threads, (int) weight_tiled);

                    // Check direct raw layout under 2MB to confirm overflow actually occurs on ffn_down
                    struct htp_mm_hmx_vtcm_layout raw_L;
                    htp_mm_hmx_vtcm_layout_build(
                        &raw_L, HTP_MM_KERNEL_HMX_2D, HTP_TYPE_F16, shape.k,
                        host_mc, host_nc, 1, init_pipe, (uint32_t) host_act_threads,
                        0, bias_bytes, weight_tiled);

                    size_t mc = host_mc, nc = host_nc;
                    int pipe = init_pipe ? 1 : 0;
                    int act_thr = host_act_threads;
                    struct htp_mm_hmx_vtcm_layout resolved_L;
                    const int rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
                        &resolved_L, HTP_TYPE_F16, m, shape.k, shape.n, n_threads,
                        0, bias_bytes, weight_tiled, 0, 0, kVtcm2M,
                        &mc, &nc, &pipe, &act_thr);
                    CHECK(rc >= 0 && resolved_L.total_bytes <= kVtcm2M,
                          "2MB resolve fits for %s m=%u thr=%d tiled=%d (rc=%d used=%zu)",
                          shape.name, m, n_threads, (int) weight_tiled, rc, resolved_L.total_bytes);
                    if (raw_L.total_bytes > kVtcm2M) {
                        CHECK(rc == 1, "overflowing host layout triggers re-solve (rc=1) for %s m=%u",
                              shape.name, m);
                    }
                    if (weight_tiled) {
                        CHECK((nc % 32u) == 0u, "tiled F16 re-solve preserves 32-col alignment (nc=%zu)", nc);
                    }

                    // Also verify 4 MB VTCM fits cleanly.
                    size_t mc4 = host_mc, nc4 = host_nc;
                    int pipe4 = init_pipe ? 1 : 0;
                    int act_thr4 = host_act_threads;
                    struct htp_mm_hmx_vtcm_layout L4;
                    const int rc4 = htp_mm_hmx_resolve_2d_layout_for_vtcm(
                        &L4, HTP_TYPE_F16, m, shape.k, shape.n, n_threads,
                        0, bias_bytes, weight_tiled, 0, 0, kVtcm4M,
                        &mc4, &nc4, &pipe4, &act_thr4);
                    CHECK(rc4 >= 0 && L4.total_bytes <= kVtcm4M,
                          "4MB resolve fits for %s m=%u thr=%d tiled=%d", shape.name, m, n_threads, (int) weight_tiled);
                }
            }
        }
    }

    // 2. Explicit proof that text.ffn.down (k=8192, n=3072, m=64, F16 raw) overflows
    //    pipelined 2 MB VTCM (baseline failure) and recovers via pipeline=0 fallback.
    {
        const uint32_t k = 8192u, n = 3072u, m = 64u;
        const size_t bias = (size_t) n * sizeof(float);
        size_t mc = 0, nc = 0, vtcm = 0;
        int act_thr = 0;
        const bool pipe_fits_2m = htp_mm_hmx_solve_2d_params(
            HTP_TYPE_F16, k, 0, n, 64u, m, 4, true, false, 0, bias, false,
            kVtcm2M, HTP_MM_HMX_WREFILL_LEGACY, 0, 0, &mc, &nc, &act_thr, &vtcm, 0, 0);
        CHECK(!pipe_fits_2m, "baseline: pipelined ffn_down raw F16 cannot fit 2 MB VTCM");

        // Supply 8MB-solved pipelined params into DSP resolver with 2 MB budget.
        CHECK(htp_mm_hmx_solve_2d_params(
            HTP_TYPE_F16, k, 0, n, 64u, m, 4, true, false, 0, bias, false,
            kVtcm8M, HTP_MM_HMX_WREFILL_LEGACY, 0, 0, &mc, &nc, &act_thr, &vtcm, 0, 0),
            "8MB host precompute succeeds");
        int pipe = 1;
        struct htp_mm_hmx_vtcm_layout L;
        const int rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, n, 4, 0, bias, false, 0, 0, kVtcm2M,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc == 1 && pipe == 0 && L.total_bytes <= kVtcm2M,
              "DSP resolver falls back to non-pipelined 2MB layout (rc=%d pipe=%d used=%zu)",
              rc, pipe, L.total_bytes);

        // Unsolvable 512 KB budget must return -2 (HTP_STATUS_VTCM_TOO_SMALL), never -1.
        pipe = 1;
        const int rc_tiny = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, n, 4, 0, bias, false, 0, 0, kVtcmTiny,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc_tiny == -2, "unsolvable 512 KB budget returns -2 (got %d)", rc_tiny);
    }

    // 3. QK-norm epilogue constraint preservation during 8MB -> 2MB re-solve.
    {
        const uint32_t k = 3072u, dim = 3072u, n = 9216u, head_dim = 128u, m = 64u;
        const size_t epi_bias = 2u * head_dim * sizeof(float);
        size_t mc = 0, nc = 0, vtcm = 0;
        int act_thr = 0;
        CHECK(htp_mm_hmx_solve_2d_params(
            HTP_TYPE_F16, k, 0, n, 64u, m, 4, true, false, 0, epi_bias, false,
            kVtcm8M, HTP_MM_HMX_WREFILL_LEGACY, 0, 0, &mc, &nc, &act_thr, &vtcm,
            head_dim, dim),
            "8MB qk-norm precompute succeeds");
        int pipe = 1;
        struct htp_mm_hmx_vtcm_layout L;
        const int rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, n, 4, 0, epi_bias, false, head_dim, dim, kVtcm2M,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc >= 0 && L.total_bytes <= kVtcm2M && (nc % head_dim) == 0u && (dim % nc) == 0u,
              "2MB qk-norm re-solve respects head_dim/dim constraints (rc=%d nc=%zu used=%zu)",
              rc, nc, L.total_bytes);
    }

    // 4. Malformed / out-of-contract host chunk params MUST NOT take the fast path
    //    (prevents DSP div-by-zero on m_chunk==0 / n_chunk==0 or unaligned tiled nc).
    {
        const uint32_t k = 3072u, n = 3072u, m = 64u;
        const size_t bias = (size_t) n * sizeof(float);
        struct htp_mm_hmx_vtcm_layout L;

        // 4a. n_chunk == 0 -> must re-solve (rc == 1) with valid nc > 0, never rc == 0.
        size_t mc = 64u, nc = 0u;
        int pipe = 1, act_thr = 4;
        int rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, n, 4, 0, bias, false, 0, 0, kVtcm2M,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc == 1 && mc > 0u && nc > 0u && act_thr > 0 && act_thr <= 4 && L.total_bytes <= kVtcm2M,
              "n_chunk=0 rejected on fast path and re-solved (rc=%d mc=%zu nc=%zu used=%zu)",
              rc, mc, nc, L.total_bytes);

        // 4b. m_chunk == 0 -> must re-solve (rc == 1) with valid mc > 0.
        mc = 0u; nc = 64u; pipe = 1; act_thr = 4;
        rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, n, 4, 0, bias, false, 0, 0, kVtcm2M,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc == 1 && mc > 0u && nc > 0u && L.total_bytes <= kVtcm2M,
              "m_chunk=0 rejected on fast path and re-solved (rc=%d mc=%zu nc=%zu)", rc, mc, nc);

        // 4c. act_threads == 0 and act_threads > n_threads -> must re-solve (rc == 1).
        for (int bad_thr : { 0, -1, 5 }) {
            mc = 64u; nc = 64u; pipe = 1; act_thr = bad_thr;
            rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
                &L, HTP_TYPE_F16, m, k, n, 4, 0, bias, false, 0, 0, kVtcm2M,
                &mc, &nc, &pipe, &act_thr);
            CHECK(rc == 1 && act_thr > 0 && act_thr <= 4 && L.total_bytes <= kVtcm2M,
                  "invalid act_threads=%d rejected on fast path and re-solved (rc=%d thr=%d)",
                  bad_thr, rc, act_thr);
        }

        // 4d. weight_tiled == true with non-32-aligned n_chunk -> must re-solve to 32-col multiple.
        mc = 64u; nc = 48u; pipe = 1; act_thr = 4;
        rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, n, 4, 0, bias, true, 0, 0, kVtcm2M,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc == 1 && nc > 0u && (nc % 32u) == 0u && L.total_bytes <= kVtcm2M,
              "unaligned tiled nc=48 rejected on fast path and re-solved (rc=%d nc=%zu)", rc, nc);

        // 4e. QK-norm nc_multiple / nc_divisor violation on fast path -> must re-solve.
        mc = 64u; nc = 64u; pipe = 1; act_thr = 4;
        rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, k, 9216u, 4, 0, 2u * 128u * sizeof(float), false, 128u, 3072u, kVtcm2M,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc == 1 && nc > 0u && (nc % 128u) == 0u && (3072u % nc) == 0u && L.total_bytes <= kVtcm2M,
              "nc_multiple violation rejected on fast path and re-solved (rc=%d nc=%zu)", rc, nc);

        // 4f. n_chunk == 0 on unsolvable tiny budget -> must return -2, never 0.
        mc = 64u; nc = 0u; pipe = 1; act_thr = 4;
        rc = htp_mm_hmx_resolve_2d_layout_for_vtcm(
            &L, HTP_TYPE_F16, m, 8192u, n, 4, 0, bias, false, 0, 0, kVtcmTiny,
            &mc, &nc, &pipe, &act_thr);
        CHECK(rc == -2, "n_chunk=0 on unsolvable 512 KB budget returns -2 (got %d)", rc);
    }

    // 5. Production HVX F16 solver (htp_mm_hvx_solve_vtcm_params) fits all
    //    moss_image.text shapes at 2 MB VTCM (m_chunking when m is large, e.g. n_hmx=0).
    for (const auto & shape : kMossTextShapes) {
        const size_t src0_row_size = (size_t) shape.k * sizeof(uint16_t);
        const size_t src1_row_size = (size_t) shape.k * sizeof(float);
        const size_t dst_row_size  = (size_t) shape.n * sizeof(float);
        const size_t bias_row_size = shape.has_bias ? (size_t) shape.n * sizeof(float) : 0u;
        for (uint32_t m : { 4u, 32u, 64u, 256u, 512u }) {
            for (int n_threads : thread_counts) {
                struct htp_mm_hvx_vtcm_layout hvx_L;
                uint32_t hvx_m_chunk = 0;
                const bool hvx_ok = htp_mm_hvx_solve_vtcm_params(
                    HTP_MM_KERNEL_HVX_F16_F16_VTCM, HTP_TYPE_F16,
                    shape.k, m, (uint32_t) n_threads,
                    dst_row_size, src0_row_size, src1_row_size, bias_row_size,
                    16u, kVtcm2M, &hvx_L, &hvx_m_chunk);
                CHECK(hvx_ok && hvx_m_chunk > 0 && hvx_L.total_bytes <= kVtcm2M,
                      "HVX F16 fallback fits 2MB for %s m=%u thr=%d (ok=%d mc=%u used=%zu)",
                      shape.name, m, n_threads, (int) hvx_ok, hvx_m_chunk, hvx_L.total_bytes);
            }
        }
    }
}

void test_flash_attn_missing_ddr_spad_fallback() {
    constexpr size_t kVtcm2M = 2u * 1024u * 1024u;
    constexpr size_t kVtcm4M = 4u * 1024u * 1024u;
    constexpr size_t kVtcmTiny = 64u * 1024u;
    constexpr size_t kRequiredSpad = 48u * 1024u;
    uint8_t dummy_spad[64] = {};

    // 1. NULL or undersized DDR scratchpad MUST disable unmasked_direct BEFORE layout build.
    CHECK(!htp_fa_allow_unmasked_direct(HTP_FA_FLAG_UNMASKED_DIRECT, false, false, 0.0f, nullptr, 512u * 1024u, kRequiredSpad),
          "NULL ddr_spad disables unmasked_direct");
    CHECK(!htp_fa_allow_unmasked_direct(HTP_FA_FLAG_UNMASKED_DIRECT, false, false, 0.0f, dummy_spad, kRequiredSpad - 1u, kRequiredSpad),
          "undersized ddr_spad disables unmasked_direct");
    CHECK(htp_fa_allow_unmasked_direct(HTP_FA_FLAG_UNMASKED_DIRECT, false, false, 0.0f, dummy_spad, 512u * 1024u, kRequiredSpad),
          "valid ddr_spad allows unmasked_direct");
    CHECK(!htp_fa_allow_unmasked_direct(HTP_FA_FLAG_UNMASKED_DIRECT, true, false, 0.0f, dummy_spad, 512u * 1024u, kRequiredSpad),
          "mask disables unmasked_direct");

    // 2. Real production host->DSP dataflow: host plans (Br, Bc) assuming unmasked_direct=true
    //    for MOSS-Image (DK=128, DV=128, n_heads=24, G=1, is_q_fp32=true). When DSP ddr_spad
    //    allocation fails and unmasked_direct drops to false, reusing host (Br, Bc) overflows
    //    2 MB and 4 MB VTCM at seq=1024; htp_fa_resolve_hmx_layout_for_vtcm() must re-solve
    //    (Br, Bc, g_br, n_kv_blocks, n_threads, pipeline) so the fallback fits cleanly.
    int overflow_repro_count = 0;
    for (size_t vtcm : { kVtcm2M, kVtcm4M }) {
        for (uint32_t seq : { 256u, 512u, 1024u }) {
            for (uint32_t max_thr : { 2u, 4u }) {
                size_t host_Br = 0, host_Bc = 0;
                const int host_ret = hmx_fa_find_chunk_size_ex(
                    &host_Br, &host_Bc, /*G=*/1, /*DK=*/128, /*DV=*/128, seq, seq,
                    vtcm, max_thr, /*is_q_fp32=*/true, /*has_mask=*/false, /*has_sinks=*/false,
                    /*n_heads=*/24, /*unmasked_direct=*/true);
                CHECK(host_ret == 0 && host_Br > 0 && host_Bc > 0,
                      "host unmasked_direct solve succeeds vtcm=%zu seq=%u thr=%u", vtcm, seq, max_thr);

                uint32_t Br          = (uint32_t) host_Br;
                uint32_t Bc          = (uint32_t) host_Bc;
                uint32_t g_br        = (uint32_t) hex_align_up((size_t) Br, HMX_FP16_TILE_N_ROWS);
                uint32_t n_kv_blocks = (seq + Bc - 1u) / Bc;
                bool     pipeline    = (n_kv_blocks >= FA_MIN_KV_BLOCKS && max_thr >= 2u);
                uint32_t n_threads   = pipeline ? max_thr : 1u;

                struct hmx_fa_vtcm_layout raw_fallback;
                hmx_fa_vtcm_layout_build_ex(
                    &raw_fallback, 1, 128, 128, Br, Bc, n_threads, pipeline,
                    true, false, false, 24, /*unmasked_direct=*/false);
                if (raw_fallback.total_bytes > vtcm) {
                    ++overflow_repro_count;
                }

                struct hmx_fa_vtcm_layout resolved;
                const int rc = htp_fa_resolve_hmx_layout_for_vtcm(
                    &resolved, 1, 128, 128, seq, seq, true, false, false, 24,
                    /*unmasked_direct=*/false, max_thr, vtcm,
                    &Br, &Bc, &g_br, &n_kv_blocks, &n_threads, &pipeline);
                CHECK(rc >= 0 && resolved.total_bytes <= vtcm && Br > 0u && Bc > 0u,
                      "FA fallback resolve fits vtcm=%zu seq=%u thr=%u (rc=%d used=%zu Br=%u Bc=%u)",
                      vtcm, seq, max_thr, rc, resolved.total_bytes, Br, Bc);
                if (raw_fallback.total_bytes > vtcm) {
                    CHECK(rc == 1, "overflowing host direct (Br,Bc) triggers FA re-solve (rc=1) vtcm=%zu seq=%u",
                          vtcm, seq);
                }
                CHECK(g_br == (uint32_t) hex_align_up((size_t) Br, HMX_FP16_TILE_N_ROWS),
                      "re-solved g_br matches Br=%u (g_br=%u)", Br, g_br);
                CHECK(n_kv_blocks == (seq + Bc - 1u) / Bc,
                      "re-solved n_kv_blocks matches seq=%u Bc=%u (got %u)", seq, Bc, n_kv_blocks);
                CHECK(n_threads >= 1u && n_threads <= max_thr,
                      "re-solved n_threads=%u within [1, %u]", n_threads, max_thr);
                CHECK(!pipeline || (n_kv_blocks >= FA_MIN_KV_BLOCKS && n_threads >= 2u),
                      "re-solved pipeline=%d consistent with kv_blocks=%u thr=%u",
                      (int) pipeline, n_kv_blocks, n_threads);
            }
        }
    }
    CHECK(overflow_repro_count >= 4,
          "reproduced >=4 real host->DSP unmasked_direct->standard VTCM overflow cases (got %d)",
          overflow_repro_count);

    // 3. Malformed zero Br/Bc inputs must not take fast path; tiny budget returns -1.
    {
        uint32_t Br = 0u, Bc = 0u, g_br = 0u, n_kv_blocks = 0u, n_threads = 4u;
        bool pipeline = true;
        struct hmx_fa_vtcm_layout resolved;
        const int rc = htp_fa_resolve_hmx_layout_for_vtcm(
            &resolved, 1, 128, 128, 256, 256, true, false, false, 24,
            false, 4u, kVtcm2M, &Br, &Bc, &g_br, &n_kv_blocks, &n_threads, &pipeline);
        CHECK(rc == 1 && Br > 0u && Bc > 0u && resolved.total_bytes <= kVtcm2M,
              "malformed Br=0/Bc=0 rejected on fast path and re-solved (rc=%d Br=%u Bc=%u)", rc, Br, Bc);

        const int rc_tiny = htp_fa_resolve_hmx_layout_for_vtcm(
            &resolved, 1, 128, 128, 1024, 1024, true, false, false, 24,
            false, 4u, kVtcmTiny, &Br, &Bc, &g_br, &n_kv_blocks, &n_threads, &pipeline);
        CHECK(rc_tiny == -1, "unsolvable 64 KB FA VTCM returns -1 (got %d)", rc_tiny);
    }
}

} // namespace

int main() {
    test_vtcm_single_page_sizing();
    test_hmx_fp16_probe_verification();
    test_moss_text_host_dsp_vtcm_mismatch_resolve();
    test_flash_attn_missing_ddr_spad_fallback();

    std::printf("test_v73_vtcm_hmx_resilience: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
