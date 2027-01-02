// Host unit test for vendored sdcpp HMX FlashAttention unmasked-direct VTCM layout,
// AliasSP (S===P) non-overlap invariants, strict locked-Bc Br expansion, and
// old-host/new-DSP wire-ABI backward compatibility.

#include "flash-attn-ops.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct MemInterval {
    const char * name;
    size_t       lo;
    size_t       hi;
};

struct MemIntervalList {
    std::array<MemInterval, 32> items {};
    size_t                      count = 0;

    void push(const char * name, size_t lo, size_t hi) {
        if (count >= items.size()) {
            std::fprintf(stderr, "FAIL: MemIntervalList capacity exceeded\n");
            std::abort();
        }
        items[count++] = { name, lo, hi };
    }
};

static void assert_disjoint_intervals(const MemIntervalList & ivs, const char * ctx) {
    for (size_t i = 0; i < ivs.count; ++i) {
        if (ivs.items[i].lo == ivs.items[i].hi) {
            continue;
        }
        assert(ivs.items[i].lo < ivs.items[i].hi);
        for (size_t j = i + 1; j < ivs.count; ++j) {
            if (ivs.items[j].lo == ivs.items[j].hi) {
                continue;
            }
            const bool overlap = (ivs.items[i].lo < ivs.items[j].hi) && (ivs.items[j].lo < ivs.items[i].hi);
            if (overlap) {
                std::fprintf(stderr,
                    "FAIL [%s]: VTCM interval overlap between %s [%zu, %zu) and %s [%zu, %zu)\n",
                    ctx, ivs.items[i].name, ivs.items[i].lo, ivs.items[i].hi,
                    ivs.items[j].name, ivs.items[j].lo, ivs.items[j].hi);
                std::abort();
            }
        }
    }
}

static void verify_layout_invariants(
        size_t G, size_t DK, size_t DV, size_t Br, size_t Bc,
        size_t n_threads, bool pipeline, bool is_q_fp32, bool has_mask, bool has_sinks,
        size_t n_heads, bool unmasked_direct, const char * label) {
    struct hmx_fa_vtcm_layout L;
    std::memset(&L, 0xaa, sizeof(L));
    hmx_fa_vtcm_layout_build_ex(&L, G, DK, DV, Br, Bc, n_threads, pipeline,
                                is_q_fp32, has_mask, has_sinks, n_heads, unmasked_direct);

    const size_t g_br        = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);
    const size_t k_tile_size = hex_align_up(Bc * DK * 2, HTP_FA_HMX_TILE_SIZE);
    const size_t v_tile_size = hex_align_up(Bc * DV * 2, HTP_FA_HMX_TILE_SIZE);
    const size_t d_tile_size = (g_br / HMX_FP16_TILE_N_ROWS) * HTP_FA_HMX_TILE_SIZE;
    const size_t q_dma_size  = hex_align_up(g_br * DK * (is_q_fp32 ? 4 : 2), 128);
    const size_t k_dma_size  = hex_align_up(Bc * hex_round_up(DK * 2, 128), 128);
    const size_t v_dma_size  = hex_align_up(Bc * hex_round_up(DV * 2, 128), 128);
    const bool   alloc_mask  = has_mask && !unmasked_direct;
    const size_t row_vec_sz  = unmasked_direct ? 0 : hex_align_up(Bc * 2, 256);
    const size_t m_buf_size  = alloc_mask ? (L.m_buf_slot_bytes * HMX_FA_DMA_CACHE_SIZE) : 0;
    const size_t slopes_sz   = unmasked_direct ? 0 : hex_align_up(g_br * 2, 128);

    assert(L.pipeline == pipeline);
    assert(L.unmasked_direct == unmasked_direct);
    assert(L.total_bytes > 0);
    assert((L.off_q_tiles % HTP_FA_HMX_TILE_SIZE) == 0);
    assert((L.off_k_tiles[0] % HTP_FA_HMX_TILE_SIZE) == 0);
    assert((L.off_s_tiles[0] % HTP_FA_HMX_TILE_SIZE) == 0);

    if (unmasked_direct) {
        // AliasSP invariant: P strictly aliases S on both buffers (or NULL when !pipeline).
        assert(L.off_p_tiles[0] == L.off_s_tiles[0]);
        assert(L.off_p_tiles[1] == L.off_s_tiles[1]);
        assert(L.off_mask_buf == 0);
        assert(L.off_row_bufs == 0);
        assert(L.off_s_rowmax == 0);
        assert(L.off_p_rowsum == 0);
        assert(L.off_slopes == 0);
        assert(L.row_buf_stride == 0);
        assert(L.mask_buf_row_stride == 0);
        assert(L.m_line_bytes == 0);
        assert(L.m_buf_slot_bytes == 0);
    } else {
        if (has_mask) {
            // Legacy masked layout must be byte-for-byte identical to hmx_fa_vtcm_layout_build.
            struct hmx_fa_vtcm_layout L_legacy;
            std::memset(&L_legacy, 0x55, sizeof(L_legacy));
            hmx_fa_vtcm_layout_build(&L_legacy, G, DK, DV, Br, Bc, n_threads, pipeline,
                                     is_q_fp32, has_sinks, n_heads);
            assert(std::memcmp(&L, &L_legacy, sizeof(L)) == 0);
            assert(L.off_mask_buf > 0);
        } else {
            // Non-direct unmasked layout (e.g. ALiBi/softcap) reclaims unused mask storage.
            assert(L.off_mask_buf == 0);
            assert(L.mask_buf_row_stride == 0);
            assert(L.m_line_bytes == 0);
            assert(L.m_buf_slot_bytes == 0);
        }
        assert(L.off_p_tiles[0] != L.off_s_tiles[0]);
        assert(L.off_row_bufs > 0);
        assert(L.off_slopes > 0);
    }

    if (!pipeline) {
        assert(L.off_k_tiles[1] == 0);
        assert(L.off_v_tiles[1] == 0);
        assert(L.off_s_tiles[1] == 0);
        assert(L.off_p_tiles[1] == 0);
        assert(L.off_d_tiles[1] == 0);
    } else {
        assert(L.off_k_tiles[1] > 0);
        assert(L.off_v_tiles[1] > 0);
        assert(L.off_s_tiles[1] > 0);
        assert(L.off_d_tiles[1] > 0);
    }

    // Group A + Group B live set (during KV compute loop): every buffer must be disjoint and <= total_bytes.
    MemIntervalList live_b;
    live_b.push("q_tiles",       L.off_q_tiles,       L.off_q_tiles + L.q_tile_bytes);
    live_b.push("o_tiles[0]",    L.off_o_tiles[0],    L.off_o_tiles[0] + L.o_tile_bytes);
    live_b.push("o_tiles[1]",    L.off_o_tiles[1],    L.off_o_tiles[1] + L.o_tile_bytes);
    live_b.push("d_tiles[0]",    L.off_d_tiles[0],    L.off_d_tiles[0] + d_tile_size);
    live_b.push("d_inv_l",       L.off_d_inv_l,       L.off_d_inv_l + d_tile_size);
    live_b.push("k_tiles[0]",    L.off_k_tiles[0],    L.off_k_tiles[0] + k_tile_size);
    live_b.push("v_tiles[0]",    L.off_v_tiles[0],    L.off_v_tiles[0] + v_tile_size);
    live_b.push("s_tiles[0]",    L.off_s_tiles[0],    L.off_s_tiles[0] + L.s_tile_bytes);
    live_b.push("k_fp16[0]",     L.off_k_fp16[0],     L.off_k_fp16[0] + k_dma_size);
    live_b.push("k_fp16[1]",     L.off_k_fp16[1],     L.off_k_fp16[1] + k_dma_size);
    live_b.push("v_fp16[0]",     L.off_v_fp16[0],     L.off_v_fp16[0] + v_dma_size);
    live_b.push("v_fp16[1]",     L.off_v_fp16[1],     L.off_v_fp16[1] + v_dma_size);
    live_b.push("m_vec",         L.off_m_vec,         L.off_m_vec + L.col_vec_bytes);
    live_b.push("l_vec",         L.off_l_vec,         L.off_l_vec + L.col_vec_bytes);
    live_b.push("hmx_scales_id", L.off_hmx_scales_id, L.off_hmx_scales_id + 256);
    live_b.push("hmx_scales_qk", L.off_hmx_scales_qk, L.off_hmx_scales_qk + 256);
    if (pipeline) {
        live_b.push("d_tiles[1]", L.off_d_tiles[1], L.off_d_tiles[1] + d_tile_size);
        live_b.push("k_tiles[1]", L.off_k_tiles[1], L.off_k_tiles[1] + k_tile_size);
        live_b.push("v_tiles[1]", L.off_v_tiles[1], L.off_v_tiles[1] + v_tile_size);
        live_b.push("s_tiles[1]", L.off_s_tiles[1], L.off_s_tiles[1] + L.s_tile_bytes);
    }
    if (!unmasked_direct) {
        live_b.push("p_tiles[0]", L.off_p_tiles[0], L.off_p_tiles[0] + L.s_tile_bytes);
        if (pipeline) {
            live_b.push("p_tiles[1]", L.off_p_tiles[1], L.off_p_tiles[1] + L.s_tile_bytes);
        }
        live_b.push("s_rowmax", L.off_s_rowmax, L.off_s_rowmax + L.col_vec_bytes);
        live_b.push("p_rowsum", L.off_p_rowsum, L.off_p_rowsum + L.col_vec_bytes);
        live_b.push("row_bufs", L.off_row_bufs, L.off_row_bufs + row_vec_sz * 2 * n_threads);
        if (alloc_mask) {
            live_b.push("mask_buf", L.off_mask_buf, L.off_mask_buf + m_buf_size);
        }
        live_b.push("slopes",   L.off_slopes,   L.off_slopes + slopes_sz);
    }
    if (has_sinks) {
        live_b.push("sinks", L.off_sinks, L.off_sinks + L.sinks_bytes);
    }
    for (size_t i = 0; i < live_b.count; ++i) {
        assert(live_b.items[i].hi <= L.total_bytes);
    }
    assert_disjoint_intervals(live_b, label);

    // Group A + Group C live set (during Q DMA prefetch overlapping O-norm / O-store):
    MemIntervalList live_c;
    live_c.push("q_tiles",       L.off_q_tiles,       L.off_q_tiles + L.q_tile_bytes);
    live_c.push("o_tiles[0]",    L.off_o_tiles[0],    L.off_o_tiles[0] + L.o_tile_bytes);
    live_c.push("o_tiles[1]",    L.off_o_tiles[1],    L.off_o_tiles[1] + L.o_tile_bytes);
    live_c.push("d_region",      L.off_d_tiles[0],    L.off_d_tiles[0] + L.d_tile_bytes);
    live_c.push("q_dma",         L.off_q_dma,         L.off_q_dma + q_dma_size);
    live_c.push("k_fp16[0]",     L.off_k_fp16[0],     L.off_k_fp16[0] + k_dma_size);
    live_c.push("k_fp16[1]",     L.off_k_fp16[1],     L.off_k_fp16[1] + k_dma_size);
    live_c.push("v_fp16[0]",     L.off_v_fp16[0],     L.off_v_fp16[0] + v_dma_size);
    live_c.push("v_fp16[1]",     L.off_v_fp16[1],     L.off_v_fp16[1] + v_dma_size);
    live_c.push("m_vec",         L.off_m_vec,         L.off_m_vec + L.col_vec_bytes);
    live_c.push("l_vec",         L.off_l_vec,         L.off_l_vec + L.col_vec_bytes);
    live_c.push("hmx_scales_id", L.off_hmx_scales_id, L.off_hmx_scales_id + 256);
    live_c.push("hmx_scales_qk", L.off_hmx_scales_qk, L.off_hmx_scales_qk + 256);
    if (!unmasked_direct) {
        if (alloc_mask) {
            live_c.push("mask_buf", L.off_mask_buf, L.off_mask_buf + m_buf_size);
        }
        live_c.push("slopes",   L.off_slopes,   L.off_slopes + slopes_sz);
    }
    if (has_sinks) {
        live_c.push("sinks", L.off_sinks, L.off_sinks + L.sinks_bytes);
    }
    for (size_t i = 0; i < live_c.count; ++i) {
        assert(live_c.items[i].hi <= L.total_bytes);
    }
    assert_disjoint_intervals(live_c, label);
}

struct ChunkCase {
    const char * name;
    size_t G, DK, DV, qo, kv, vtcm_mib, n_threads, n_heads;
    bool   is_q_fp32, has_sinks;
    size_t expect_bc;
    size_t min_opt_br;
    size_t max_opt_qb;
};

int main() {
    // 1. Wire-ABI contract checks
    static_assert(sizeof(struct htp_fa_kernel_params) <= 128, "htp_fa_kernel_params exceeds 128B ABI slot");
    static_assert(HTP_FA_FLAG_UNMASKED_DIRECT == (1u << 0), "HTP_FA_FLAG_UNMASKED_DIRECT must stay bit 0");
    static_assert(HTP_FA_FLAG_EXP2_FAST == (1u << 1), "HTP_FA_FLAG_EXP2_FAST must stay bit 1");
    static_assert(HTP_FA_FLAG_O_SCALE == (1u << 2), "HTP_FA_FLAG_O_SCALE must stay bit 2");
    static_assert((HTP_FA_FLAG_UNMASKED_DIRECT & HTP_FA_FLAG_EXP2_FAST) == 0u, "FA flags must not overlap");
    static_assert((HTP_FA_FLAG_UNMASKED_DIRECT & HTP_FA_FLAG_O_SCALE) == 0u, "FA flags must not overlap");
    static_assert((HTP_FA_FLAG_EXP2_FAST & HTP_FA_FLAG_O_SCALE) == 0u, "FA flags must not overlap");
    {
        struct htp_fa_kernel_params kp {};
        kp.flags = HTP_FA_FLAG_UNMASKED_DIRECT | HTP_FA_FLAG_EXP2_FAST;
        kp.m1    = 0.25f;
        assert(htp_fa_get_o_scale(&kp) == 1.0f);
        const float factor = 0.125f;
        std::memcpy(&kp.m1, &factor, sizeof(float));
        kp.flags |= HTP_FA_FLAG_O_SCALE;
        assert(htp_fa_get_o_scale(&kp) == factor);
    }

    // 2. Strict locked-Bc & Br-expansion matrix across heterogeneous configs
    const ChunkCase cases[] = {
        // MOSS 1024^2 across v81 (12M, 8t), v81 (8M, 8t), v79 (8M, 6t), F32 & F16 Q
        { "moss_1024_v81_12m_f32",  1, 128, 128, 4116, 4116, 12, 8, 24, true,  false, 1152, 1536, 3 },
        { "moss_1024_v81_12m_f16",  1, 128, 128, 4116, 4116, 12, 8, 24, false, false, 1152, 1536, 3 },
        { "moss_1024_v81_8m_f32",   1, 128, 128, 4116, 4116,  8, 8, 24, true,  false,  832, 1536, 3 },
        { "moss_1024_v79_8m_f32",   1, 128, 128, 4116, 4116,  8, 6, 24, true,  false, 1088, 1152, 4 },
        { "moss_1024_v79_8m_f16",   1, 128, 128, 4116, 4116,  8, 6, 24, false, false, 1088, 1152, 4 },
        // MOSS 512^2 single Q-block collapse (qb: 3 -> 1)
        { "moss_512_v81_12m_f32",   1, 128, 128, 1044, 1044, 12, 8, 24, true,  false,  320, 1056, 1 },
        { "moss_512_v79_8m_f32",    1, 128, 128, 1044, 1044,  8, 6, 24, true,  false,  320, 1056, 1 },
        // Krea 2 (G=4) 1024^2 and 512^2 across v81 & v79
        { "krea2_1024_v81_12m_g4",  4, 128, 128, 4160, 4160, 12, 8, 32, true,  false, 1088,  480, 9 },
        { "krea2_1024_v79_8m_g4",   4, 128, 128, 4160, 4160,  8, 6, 32, true,  false, 1344,  216, 20 },
        { "krea2_512_v81_12m_g4",   4, 128, 128, 1088, 1088, 12, 8, 32, true,  false,  320, 1088, 1 },
        // Flux2 VAE attention (D=512)
        { "vae_1024_v81_12m_d512",  1, 512, 512, 4096, 4096, 12, 8,  1, true,  false,  640, 1024, 4 },
        { "vae_1024_v79_8m_d512",   1, 512, 512, 4096, 4096,  8, 6,  1, true,  false,  512,  768, 6 },
        { "vae_384_v79_8m_d512",    1, 512, 512,  576,  576,  8, 6,  1, true,  false,  192,  576, 1 },
        // Non-pipelined short context (kv < 192 -> pipeline=false, n_threads=1) + sinks
        { "short_ctx_nopipe_sinks", 2, 128, 128,   77,   77,  8, 6, 16, true,  true,    64,   80, 1 },
        // Unaligned ragged dims padded to 64 (DK_pad=128) + odd qo_len
        { "odd_qo_g1_v79",          1, 128, 128,  131,  257,  8, 6,  8, false, true,    64,  160, 1 },
    };

    for (const auto & c : cases) {
        const size_t budget = c.vtcm_mib * 1024u * 1024u;
        size_t base_Br = 0, base_Bc = 0;
        const int r_base = hmx_fa_find_chunk_size(
            &base_Br, &base_Bc, c.G, c.DK, c.DV, c.qo, c.kv, budget,
            c.n_threads, c.is_q_fp32, c.has_sinks, c.n_heads);
        assert(r_base == 0);
        assert(base_Bc == c.expect_bc);

        // Masked / fallback path must match baseline 100%
        size_t mask_Br = 0, mask_Bc = 0;
        const int r_mask = hmx_fa_find_chunk_size_ex(
            &mask_Br, &mask_Bc, c.G, c.DK, c.DV, c.qo, c.kv, budget,
            c.n_threads, c.is_q_fp32, true, c.has_sinks, c.n_heads, false);
        assert(r_mask == 0);
        assert(mask_Br == base_Br);
        assert(mask_Bc == base_Bc);

        // Non-direct unmasked path (e.g. softcap/ALiBi with mask == NULL) must reclaim
        // mask VTCM cleanly without overlapping intervals.
        size_t nondir_Br = 0, nondir_Bc = 0;
        const int r_nondir = hmx_fa_find_chunk_size_ex(
            &nondir_Br, &nondir_Bc, c.G, c.DK, c.DV, c.qo, c.kv, budget,
            c.n_threads, c.is_q_fp32, false, c.has_sinks, c.n_heads, false);
        assert(r_nondir == 0);
        const size_t nondir_kv_blks = (c.kv + nondir_Bc - 1) / nondir_Bc;
        const bool   nondir_pipe    = (nondir_kv_blks >= FA_MIN_KV_BLOCKS && c.n_threads >= 2);
        const size_t nondir_act_t   = nondir_pipe ? c.n_threads : 1;
        const size_t need_nondir    = hmx_fa_compute_vtcm_usage_ex(
            c.G, c.DK, c.DV, nondir_Br, nondir_Bc, nondir_act_t, nondir_pipe,
            c.is_q_fp32, false, c.has_sinks, c.n_heads, false);
        assert(need_nondir <= budget);
        verify_layout_invariants(c.G, c.DK, c.DV, nondir_Br, nondir_Bc, nondir_act_t, nondir_pipe,
                                 c.is_q_fp32, false, c.has_sinks, c.n_heads, false, c.name);

        // Unmasked direct path must lock Bc strictly and expand Br
        size_t opt_Br = 0, opt_Bc = 0;
        const int r_opt = hmx_fa_find_chunk_size_ex(
            &opt_Br, &opt_Bc, c.G, c.DK, c.DV, c.qo, c.kv, budget,
            c.n_threads, c.is_q_fp32, false, c.has_sinks, c.n_heads, true);
        assert(r_opt == 0);
        assert(opt_Bc == base_Bc);  // STRICT Bc LOCK!
        assert(opt_Br >= c.min_opt_br);
        const size_t opt_qb  = (c.qo + opt_Br - 1) / opt_Br;
        const size_t kv_blks = (c.kv + opt_Bc - 1) / opt_Bc;
        const bool   pipe    = (kv_blks >= FA_MIN_KV_BLOCKS && c.n_threads >= 2);
        const size_t act_t   = pipe ? c.n_threads : 1;
        assert(opt_qb <= c.max_opt_qb);

        const size_t need_opt = hmx_fa_compute_vtcm_usage_ex(
            c.G, c.DK, c.DV, opt_Br, opt_Bc, act_t, pipe,
            c.is_q_fp32, false, c.has_sinks, c.n_heads, true);
        assert(need_opt <= budget);

        const size_t need_base = hmx_fa_compute_vtcm_usage(
            c.G, c.DK, c.DV, base_Br, base_Bc, act_t, pipe,
            c.is_q_fp32, c.has_sinks, c.n_heads);
        assert(need_base <= budget);

        // Same (Br, Bc) unmasked non-direct layout must strictly save mask VTCM over masked layout
        const size_t need_same_nomask = hmx_fa_compute_vtcm_usage_ex(
            c.G, c.DK, c.DV, base_Br, base_Bc, act_t, pipe,
            c.is_q_fp32, false, c.has_sinks, c.n_heads, false);
        assert(need_same_nomask < need_base);

        // Same (Br, Bc) compact layout must strictly save VTCM over both masked and non-direct unmasked layouts
        const size_t need_same_compact = hmx_fa_compute_vtcm_usage_ex(
            c.G, c.DK, c.DV, base_Br, base_Bc, act_t, pipe,
            c.is_q_fp32, false, c.has_sinks, c.n_heads, true);
        assert(need_same_compact < need_same_nomask);

        // Verify zero buffer overlap on masked, non-direct unmasked, and compact layouts
        verify_layout_invariants(c.G, c.DK, c.DV, base_Br, base_Bc, act_t, pipe, c.is_q_fp32, true,  c.has_sinks, c.n_heads, false, c.name);
        verify_layout_invariants(c.G, c.DK, c.DV, base_Br, base_Bc, act_t, pipe, c.is_q_fp32, false, c.has_sinks, c.n_heads, false, c.name);
        verify_layout_invariants(c.G, c.DK, c.DV, opt_Br,  opt_Bc,  act_t, pipe, c.is_q_fp32, false, c.has_sinks, c.n_heads, true,  c.name);

        std::printf("  %-24s | base=(%4zu,%4zu) qb=%2zu -> opt=(%4zu,%4zu) qb=%2zu | vtcm=%.2f/%.0f MiB | PASS\n",
                    c.name, base_Br, base_Bc, (c.qo + base_Br - 1) / base_Br,
                    opt_Br, opt_Bc, opt_qb, (double) need_opt / (1024.0 * 1024.0), (double) c.vtcm_mib);
    }

    // 3. Low-VTCM fallback & invalid parameter rejection
    {
        size_t Br = 0, Bc = 0;
        // Too tiny VTCM (64 KiB) must cleanly fail (-1) for both legacy and compact
        const int r_tiny = hmx_fa_find_chunk_size_ex(
            &Br, &Bc, 1, 128, 128, 1024, 1024, 64u * 1024u, 6, true, false, false, 24, true);
        assert(r_tiny == -1);

        // Tight VTCM strictly between compact minimum and legacy minimum: legacy fails, compact rescues cleanly
        const size_t min_base = hmx_fa_compute_vtcm_usage(1, 128, 128, 32, 64, 6, true, true, false, 24);
        const size_t min_opt  = hmx_fa_compute_vtcm_usage_ex(1, 128, 128, 32, 64, 6, true, true, false, false, 24, true);
        assert(min_opt < min_base);
        const size_t rescue_budget = min_opt + (min_base - min_opt) / 2;
        const int r_base_tight = hmx_fa_find_chunk_size(
            &Br, &Bc, 1, 128, 128, 1024, 1024, rescue_budget, 6, true, false, 24);
        assert(r_base_tight == -1);
        const int r_opt_tight = hmx_fa_find_chunk_size_ex(
            &Br, &Bc, 1, 128, 128, 1024, 1024, rescue_budget, 6, true, false, false, 24, true);
        assert(r_opt_tight == 0);
        const bool pipe_tight = ((1024 + Bc - 1) / Bc >= FA_MIN_KV_BLOCKS);
        assert(hmx_fa_compute_vtcm_usage_ex(1, 128, 128, Br, Bc, pipe_tight ? 6 : 1, pipe_tight, true, false, false, 24, true) <= rescue_budget);
        verify_layout_invariants(1, 128, 128, Br, Bc, pipe_tight ? 6 : 1, pipe_tight, true, false, false, 24, true, "tight_vtcm_rescue");

        // Low-VTCM case (1.5 MiB, D=256, G=4): baseline fails or fits tightly, compact succeeds cleanly
        const size_t low_budget = 1536u * 1024u;
        const int r_low = hmx_fa_find_chunk_size_ex(
            &Br, &Bc, 4, 256, 256, 512, 512, low_budget, 4, true, false, false, 16, true);
        assert(r_low == 0);
        const bool pipe = ((512 + Bc - 1) / Bc >= FA_MIN_KV_BLOCKS);
        const size_t need = hmx_fa_compute_vtcm_usage_ex(4, 256, 256, Br, Bc, pipe ? 4 : 1, pipe, true, false, false, 16, true);
        assert(need <= low_budget);
        verify_layout_invariants(4, 256, 256, Br, Bc, pipe ? 4 : 1, pipe, true, false, false, 16, true, "low_vtcm_fallback");

        // Invalid args to hmx_fa_expand_br_for_locked_bc must fail cleanly
        assert(hmx_fa_expand_br_for_locked_bc(&Br, 0, 1, 128, 128, 1024, 1024, 8u << 20, 6, true, false, 24) == -1);
        assert(hmx_fa_expand_br_for_locked_bc(&Br, 1088, 0, 128, 128, 1024, 1024, 8u << 20, 6, true, false, 24) == -1);
        // Impossible locked Bc for 1 MiB VTCM must fail cleanly
        assert(hmx_fa_expand_br_for_locked_bc(&Br, 4096, 1, 128, 128, 4096, 4096, 1u << 20, 6, true, false, 24) == -1);
    }

    // 4. Unified kv_head_outer vs q_start_outer traversal equivalence check
    for (int outer_mode = 0; outer_mode < 2; ++outer_mode) {
        const bool kv_head_outer = (outer_mode == 1);
        const uint32_t neq3 = 2, q_start_min = 64, q_start_max = 310, Br = 64;
        const uint32_t kv_head_min = 2, kv_head_max = 6;
        const uint32_t n_qb = (q_start_max - q_start_min + Br - 1) / Br;
        const uint32_t n_kh = kv_head_max - kv_head_min;
        std::vector<int> seen(neq3 * n_qb * n_kh, 0);

        uint32_t ib3 = 0, q_start = q_start_min, kv_head = kv_head_min;
        size_t steps = 0;
        while (ib3 < neq3 && q_start < q_start_max && kv_head < kv_head_max) {
            const uint32_t qb_idx = (q_start - q_start_min) / Br;
            const uint32_t kh_idx = kv_head - kv_head_min;
            const size_t flat = (ib3 * n_qb + qb_idx) * n_kh + kh_idx;
            seen[flat]++;
            steps++;

            uint32_t next_kv_head = kv_head;
            uint32_t next_q_start = q_start;
            uint32_t next_ib3     = ib3;
            if (kv_head_outer) {
                next_q_start = q_start + Br;
                if (next_q_start >= q_start_max) {
                    next_q_start = q_start_min;
                    next_kv_head = kv_head + 1;
                    if (next_kv_head >= kv_head_max) {
                        next_kv_head = kv_head_min;
                        next_ib3     = ib3 + 1;
                    }
                }
            } else {
                next_kv_head = kv_head + 1;
                if (next_kv_head >= kv_head_max) {
                    next_kv_head = kv_head_min;
                    next_q_start = q_start + Br;
                    if (next_q_start >= q_start_max) {
                        next_q_start = q_start_min;
                        next_ib3     = ib3 + 1;
                    }
                }
            }
            ib3 = next_ib3;
            q_start = next_q_start;
            kv_head = next_kv_head;
        }
        assert(steps == seen.size());
        for (int c : seen) {
            assert(c == 1);
        }
    }

    std::printf("test-sdcpp-fa-unmasked-layout: PASS\n");
    return 0;
}
