#define _USE_MATH_DEFINES

#include "htp-kparams-internal.h"
#include "htp-fusion.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>

#ifndef M_LOG2E
#    define M_LOG2E 1.44269504088896340736
#endif

static bool htp_flash_attn_is_hmx_eligible(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * v,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * sinks
) {
    // Diagnostic: preserve prefill and all other shapes for byte-identical
    // inputs at the first target layer-3 four-row attention capture.
    if (opt_q4_fa_numerics == 2 &&
        std::strncmp(q->name, "Qcur-3 (", 8) == 0 &&
        q->ne[0] == 256 && q->ne[1] == 4 && q->ne[2] == 16 && q->ne[3] == 1 &&
        k->ne[0] == 256 && k->ne[1] == 512 && k->ne[2] == 2 && k->ne[3] == 1) {
        return false;
    }
    if (htp_session_n_hmx(sess) == 0 || opt_fa_select < 2) {
        return false;
    }

    if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0 &&
         k->type != GGML_TYPE_TQ4_0 && k->type != GGML_TYPE_TQ3_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0 && v->type != GGML_TYPE_Q4_0 &&
         v->type != GGML_TYPE_TQ4_0 && v->type != GGML_TYPE_TQ3_0)) {
        return false;
    }

    const uint32_t DK = q->ne[0];
    const uint32_t DV = v->ne[0];

    if (DK % 8 != 0 || DV % 8 != 0) {
        return false;
    }

    GGML_UNUSED(sinks);

    if (opt_fa_select > 2) {
        return true;
    }

    const uint32_t M             = q->ne[1];
    const uint32_t n_hvx         = htp_session_n_hvx(sess);
    const uint32_t n_head        = q->ne[2];
    const uint32_t n_kv_heads    = k->ne[2];
    const uint32_t G             = n_kv_heads > 0 ? n_head / n_kv_heads : 1;
    const uint32_t S             = k->ne[1];
    const uint32_t total_threads = n_hvx * htp_session_mdev_count(sess);

    // DK > 256 or DK == 256 with wide DV / small n_kv_heads (e.g. Qwen4/Qwen3.5 16/2 D=256):
    // HMX excels for both M == 1 and M > 1.
    if (DK > 256 || (DK == 256 && (DV > 256 || n_kv_heads < total_threads))) {
        return true;
    }

    // For M > 1, allow narrow-batch speculative verify (M <= 4, eff_G = M * G <= FA_HVX_G_MAX)
    // to compete on HVX KV-group/Split-K instead of unconditionally forcing HMX at <= 25% tile
    // utilization. Larger batches (prefill or eff_G > 8 where HMX tile util >= 50%) stay on HMX.
    if (M > 1) {
        const bool hvx_narrow_ok =
            (M <= 4) &&
            (q->ne[3] == 1) &&
            (n_kv_heads > 0 && n_kv_heads == (uint32_t) v->ne[2]) &&
            ((uint64_t) M * G <= FA_HVX_G_MAX) &&
            (DK <= 128 && DV <= 128) &&
            (mask == nullptr || (mask->ne[2] == 1 && mask->ne[3] == 1 &&
                                 mask->ne[1] >= M && mask->nb[1] <= 0xFFFFu));
        if (!hvx_narrow_ok) {
            return true;
        }
    }

    const uint32_t eff_G = M * G;

    // Effective HMX tile row utilization scales with eff_G = M * G (out of 32 rows).
    // When eff_G <= 4 (<= 12.5% HMX tile util: e.g. 16/8 M=1/2, 32/8 M=1, 16/4 M=1),
    // HVX KV-group/Split-K runs at 1.00x DDR bandwidth with zero tile padding waste and
    // beats HMX across short, medium, and long decode contexts.
    if (DK <= 128 && eff_G <= 4) {
        const uint32_t s_cross_low_g = (eff_G <= 2)
            ? ((n_hvx >= 6) ? 16384u : 4096u)
            : ((n_hvx >= 6) ? 8192u : 2048u);
        return S >= s_cross_low_g;
    }

    const bool is_tile_aligned = (G > 0 && (32 % G == 0));
    if (!is_tile_aligned) {
        if (M == 1 && n_hvx >= 6) {
            // Non-power-of-2 G (G=6, 7: 12/2, 28/4, 14/2 D64): HVX Split-K wins through
            // S <= 1024, while HMX wins at long S >= 2048 on both 6-HVX (v79) and 8-HVX (v81).
            return S >= 2048u;
        }
        return S >= 1024;
    }

    // eff_G in [5..8] (e.g. 32/4 M=1, 16/2 M=1, 32/8 M=2, 16/8 M=4, 16/4 M=2):
    // HMX tile utilization is 25% (8/32 rows). Real-silicon ABBA on both v79 (6-HVX) and
    // v81 (8-HVX) places the DK=128 HVX->HMX crossover at S == 1024.
    uint32_t s_cross = 512;
    if (DK == 256) {
        s_cross = 4096;
    } else if (DK <= 64) {
        s_cross = (n_hvx >= 8) ? 2048 : ((n_hvx >= 6) ? 1024 : 512);
    } else {
        s_cross = (n_hvx >= 6) ? 1024 : 512;
    }

    return S >= s_cross;
}

bool htp_kparams_solve_flash_attn(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fa_kernel_params * kparams
) {
    if (opt_fa_select < 1) {
        return false;
    }

    // K/V row lists (ggml_flash_attn_ext_rows) are not supported
    if (op->src[5] != nullptr) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * mask  = op->src[3];
    const struct ggml_tensor * sinks = op->src[4];
    const struct ggml_tensor * dst   = op;

    if ((q->type != GGML_TYPE_F16 && q->type != GGML_TYPE_F32) ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0 &&
         k->type != GGML_TYPE_TQ4_0 && k->type != GGML_TYPE_TQ3_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0 && v->type != GGML_TYPE_Q4_0 &&
         v->type != GGML_TYPE_TQ4_0 && v->type != GGML_TYPE_TQ3_0)) {
        return false;
    }
    if (((k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) && (k->ne[0] % 32 != 0)) ||
        ((v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q4_0) && (v->ne[0] % 32 != 0)) ||
        ((k->type == GGML_TYPE_TQ4_0 || k->type == GGML_TYPE_TQ3_0) && (k->ne[0] < 128 || (k->ne[0] % 128) != 0)) ||
        ((v->type == GGML_TYPE_TQ4_0 || v->type == GGML_TYPE_TQ3_0) && (v->ne[0] < 128 || (v->ne[0] % 128) != 0))) {
        return false;
    }
    if (mask && mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (sinks && sinks->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    const uint32_t n_hvx     = htp_session_n_hvx(sess);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);

    const uint32_t neq0 = q->ne[0];
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nev0 = v->ne[0];

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    const uint32_t n_kv_heads = k->ne[2];
    const uint32_t G          = neq2 / n_kv_heads;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         &op->op_params[0], sizeof(float));
    memcpy(&max_bias,      &op->op_params[1], sizeof(float));
    memcpy(&logit_softcap, &op->op_params[2], sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    kparams->scale         = scale;
    kparams->max_bias      = max_bias;
    kparams->logit_softcap = logit_softcap;
    kparams->head_split    = (opt_fa_split != 0) ? 1 : 0;
    kparams->flags         = 0;
    kparams->G             = G;

    // team-split only when a team has >1 member (n_kv_heads < N_cores)
    uint32_t fa_teams = 1, fa_team_size = 1;
    const uint32_t mdev_count = htp_session_mdev_count(sess);
    if (opt_fa_split && mdev_count > 1) {
        htp_fa_mdev_teams(n_kv_heads, mdev_count, kparams->head_split != 0, &fa_teams, &fa_team_size);
        if (fa_team_size > 1) {
            kparams->flags |= HTP_FA_FLAG_TEAM_SPLIT;
        }
    }

    const uint32_t n_head = q->ne[2];
    kparams->n_head_log2 = 1u << (uint32_t) std::floor(std::log2(n_head));
    kparams->m0 = std::pow(2.0f, -(max_bias) / kparams->n_head_log2);
    kparams->m1 = std::pow(2.0f, -(max_bias / 2.0f) / kparams->n_head_log2);

    if (htp_flash_attn_is_hmx_eligible(sess, q, k, v, mask, sinks)) {
        const uint32_t DK_pad = hex_round_up(DK, 32);
        const uint32_t DV_pad = hex_round_up(DV, 32);
        const bool has_mask = (mask != nullptr);
        size_t Br = 0, Bc = 0;
        int ret = hmx_fa_find_chunk_size(&Br, &Bc, G, DK_pad, DV_pad, neq1, nek1, vtcm_size, n_hvx, (q->type == GGML_TYPE_F32), has_mask, sinks != nullptr, n_head, fa_team_size);
        if (ret == 0) {
            if (opt_q4_fa_fixed_bc == 128 &&
                std::strncmp(q->name, "Qcur-", 5) == 0 && DK == 256 && DV == 256 &&
                neq1 > 0 && neq1 <= 4 && q->ne[2] == 16 && k->ne[2] == 2 && nek1 >= 256) {
                const size_t fixed = 128;
                const bool pipeline = (nek1 + fixed - 1) / fixed >= 3 && n_hvx >= 2;
                if (hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, fixed, n_hvx,
                        pipeline, q->type == GGML_TYPE_F32, has_mask, sinks != nullptr, n_head) <= vtcm_size) {
                    Bc = fixed;
                }
            }
            const uint32_t hmx_kv_blocks = (uint32_t) ((nek1 + Bc - 1) / Bc);
            if (hmx_kv_blocks <= FA_MAX_KV_BLOCKS) {
                kparams->kernel_type = HTP_FA_KERNEL_HMX;
                if (logit_softcap == 0.0f) {
                    kparams->scale         = scale * (float) M_LOG2E;
                    kparams->logit_softcap = 0.0f;
                } else {
                    kparams->scale         = scale;
                    kparams->logit_softcap = logit_softcap * (float) M_LOG2E;
                }
                kparams->Br                  = Br;
                kparams->Bc                  = Bc;
                kparams->n_kv_blocks         = (uint16_t) hmx_kv_blocks;
                const bool fa_pipeline       = (kparams->n_kv_blocks >= 3 && n_hvx >= 2);
                uint32_t   fa_n_hvx          = n_hvx;
                size_t     fa_vtcm           = hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, Bc, fa_n_hvx, fa_pipeline, (q->type == GGML_TYPE_F32), has_mask, sinks != nullptr, n_head);
                if (fa_vtcm > vtcm_size && fa_n_hvx > 1) {
                    fa_n_hvx = 1;
                    fa_vtcm  = hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, Bc, fa_n_hvx, fa_pipeline, (q->type == GGML_TYPE_F32), has_mask, sinks != nullptr, n_head);
                }
                kparams->n_hvx               = (uint8_t) fa_n_hvx;
                kparams->u.hmx.g_br          = hex_align_up(G * Br, 32);
                kparams->u.hmx.pipeline      = fa_pipeline ? 1 : 0;
                kparams->vtcm_size           = (uint32_t) fa_vtcm;
                kparams->u.hmx.mask_broadcast = (mask != nullptr && mask->ne[2] == 1) ? 1 : 0;
                kparams->u.hmx.div_G         = init_fastdiv_values(G);
                if (mask) {
                    kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
                    kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
                }
                return true;
            }
        }
    }

    const uint32_t hvx_kv_blocks = (uint32_t) ((k->ne[1] + 64 - 1) / 64);
    if (hvx_kv_blocks > FA_MAX_KV_BLOCKS) {
        HEX_VERBOSE("ggml-hex: skip flash_attn_ext because n_kv_blocks (%u) > FA_MAX_KV_BLOCKS (%u)\n",
                    hvx_kv_blocks, (uint32_t) FA_MAX_KV_BLOCKS);
        return false;
    }

    kparams->kernel_type = HTP_FA_KERNEL_HVX;
    kparams->Br          = 1;
    kparams->Bc          = 64;
    kparams->n_kv_blocks = (uint16_t) hvx_kv_blocks;
    kparams->n_hvx       = n_hvx;

    const size_t size_q_row_padded = hex_round_up(q->ne[0] * ((q->type == GGML_TYPE_F32) ? 4 : 2), 128);
    const size_t size_k_row_padded = hex_round_up(k->ne[0] * 2, 128);
    const size_t size_v_row_padded = hex_round_up(v->ne[0] * 2, 128);

    kparams->vtcm_size = hvx_fa_compute_vtcm_usage(DK, DV, (q->type == GGML_TYPE_F32), mask != nullptr, sinks != nullptr, n_head, n_hvx);
    if ((size_t) kparams->vtcm_size > vtcm_size) {
        HEX_VERBOSE("ggml-hex: skip flash_attn_ext because VTCM needed (%d) > budget (%zu)\n",
                    kparams->vtcm_size, vtcm_size);
        return false;
    }

    kparams->u.hvx.size_q_row_padded = size_q_row_padded;
    kparams->u.hvx.size_k_row_padded = size_k_row_padded;
    kparams->u.hvx.size_v_row_padded = size_v_row_padded;
    kparams->u.hvx.src0_div21        = init_fastdiv_values(q->ne[2] * q->ne[1]);
    kparams->u.hvx.src0_div1         = init_fastdiv_values(q->ne[1]);
    kparams->broadcast_rk2           = init_fastdiv_values(q->ne[2] / k->ne[2]);
    kparams->broadcast_rk3           = init_fastdiv_values(q->ne[3] / k->ne[3]);
    kparams->broadcast_rv2           = init_fastdiv_values(q->ne[2] / v->ne[2]);
    kparams->broadcast_rv3           = init_fastdiv_values(q->ne[3] / v->ne[3]);
    if (mask) {
        kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
        kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
    }

    return true;
}

bool htp_kparams_solve_gated_delta_net(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_gdn_kernel_params * kparams
) {
    if (opt_gdn_select < 1) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * g     = op->src[3];
    const struct ggml_tensor * beta  = op->src[4];
    const struct ggml_tensor * state    = op->src[5];
    const struct ggml_tensor * slot_idx = op->src[6];
    const struct ggml_tensor * snap_in  = op->src[7];
    const struct ggml_tensor * dst      = op;

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t S_v          = v->ne[0];
    const int64_t H            = v->ne[1];
    const int64_t n_tokens     = v->ne[2];
    const int64_t n_seqs       = v->ne[3];
    const int64_t K            = ggml_get_op_params_i32(op, 0);
    const int32_t n_tree_nodes = ggml_get_op_params_i32(op, 3);
    const int32_t extra_flags  = ggml_get_op_params_i32(op, 6);
    const bool    tree_verify    = (n_tree_nodes > 0);
    const bool    no_state_out   = (extra_flags & 1) != 0;
    const bool    readonly_query = (extra_flags & 2) != 0;
    if ((no_state_out || readonly_query) && (tree_verify || K > 1)) {
        return false;
    }
    if (readonly_query && S_v != 128) {
        return false;
    }

    if (S_v <= 0 || S_v > 128 || H <= 0 || n_tokens <= 0 || n_seqs <= 0) {
        return false;
    }
    int8_t tree_parent[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    if (tree_verify) {
        if (n_tree_nodes != n_tokens || n_tree_nodes > 8 || n_seqs != 1 || K < n_tokens) {
            return false;
        }
        const int32_t w0 = ggml_get_op_params_i32(op, 4);
        const int32_t w1 = ggml_get_op_params_i32(op, 5);
        memcpy(&tree_parent[0], &w0, sizeof(w0));
        memcpy(&tree_parent[4], &w1, sizeof(w1));
        if (tree_parent[0] != -1) {
            return false;
        }
        for (int32_t t = 1; t < n_tree_nodes; ++t) {
            if (tree_parent[t] < 0 || tree_parent[t] >= t) {
                return false;
            }
        }
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v || q->ne[1] <= 0 || k->ne[1] <= 0 ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || q->ne[3] <= 0 || k->ne[3] <= 0 ||
        (n_seqs % q->ne[3]) != 0 || (n_seqs % k->ne[3]) != 0) {
        return false;
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || beta->ne[0] != 1) {
        return false;
    }

    const int64_t D = S_v * S_v * H;
    uint32_t gdn_flags = 0;
    uint32_t state_seq_stride = 0;

    if (slot_idx != nullptr) {
        if (n_seqs != 1 || slot_idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(slot_idx) ||
            ggml_nelements(slot_idx) != 1) {
            return false;
        }
        if (state->ne[0] != D || state->ne[1] < 1 || state->ne[2] != 1 || state->ne[3] != 1) {
            return false;
        }
        gdn_flags |= HTP_GDN_FLAG_DIRECT_SLOT;
        state_seq_stride = (uint32_t) D;
    } else {
        if (state->ne[0] != S_v || state->ne[1] != S_v || state->ne[2] != H || state->ne[3] != n_seqs) {
            return false;
        }
        state_seq_stride = (uint32_t) (state->nb[3] / sizeof(float));
    }

    if (snap_in != nullptr) {
        if (n_seqs != 1 || snap_in->type != GGML_TYPE_F16 || !ggml_is_contiguous(snap_in) ||
            snap_in->ne[0] != D || snap_in->ne[1] < 1 || snap_in->ne[2] != 1 || snap_in->ne[3] != 1) {
            return false;
        }
        gdn_flags |= HTP_GDN_FLAG_FP16_SNAP_IN;
    }

    const int64_t expected_full_ne1 = n_tokens * n_seqs + S_v * n_seqs * K;
    const bool    valid_dst_ne1     = (dst->ne[1] == expected_full_ne1) ||
                                      ((no_state_out || readonly_query) && dst->ne[1] == n_tokens * n_seqs);
    if (dst->ne[0] != S_v * H || !valid_dst_ne1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (tree_verify) {
        gdn_flags |= HTP_GDN_FLAG_TREE_VERIFY;
    }
    if (no_state_out) {
        gdn_flags |= HTP_GDN_FLAG_NO_STATE_OUT;
    }
    if (readonly_query) {
        gdn_flags |= HTP_GDN_FLAG_READONLY_QUERY;
    }

    const uint32_t rq3        = (uint32_t) (n_seqs / q->ne[3]);
    const uint32_t rk3        = (uint32_t) (n_seqs / k->ne[3]);
    const uint32_t total_rows = (uint32_t) (H * n_seqs);
    const uint32_t n_hvx      = (std::min)(htp_session_n_hvx(sess), total_rows);
    const size_t   vtcm_size  = htp_session_vtcm_size(sess);

    const bool can_use_hmx = !tree_verify &&
                             !readonly_query &&
                             !no_state_out &&
                             (opt_gdn_select >= 2) &&
                             (htp_session_n_hmx(sess) > 0) &&
                             (S_v % 64 == 0) &&
                             (n_tokens >= HTP_GDN_MIN_TOKENS) &&
                             (g->ne[0] == 1) &&
                             (K == 1);

    struct htp_gdn_hmx_vtcm_layout hmx_layout;
    struct htp_gdn_vtcm_layout hvx_layout;
    uint32_t n_heads_batch = 1;

    if (can_use_hmx && htp_gdn_hmx_solve_layout(&hmx_layout, (uint32_t) S_v, HTP_GDN_CHUNK_SIZE, total_rows, vtcm_size, n_hvx, true, &n_heads_batch)) {
        kparams->kernel_type   = HTP_GDN_KERNEL_HMX_CHUNKED;
        kparams->pipeline      = hmx_layout.pipeline ? 1 : 0;
        kparams->chunk_size    = HTP_GDN_CHUNK_SIZE;
        kparams->n_chunks      = ((uint32_t) n_tokens + HTP_GDN_CHUNK_SIZE - 1) / HTP_GDN_CHUNK_SIZE;
        kparams->n_heads_batch = (uint16_t) n_heads_batch;
        kparams->vtcm_size     = (uint32_t) hmx_layout.total_bytes;
    } else {
        htp_gdn_vtcm_layout_build(&hvx_layout, (uint32_t) S_v, n_hvx);
        size_t req_vtcm = hvx_layout.total_bytes;
        if (readonly_query) {
            if (g->ne[0] != 1) {
                return false;
            }
            req_vtcm = hex_round_up(hvx_layout.total_bytes, 128) + (size_t) n_hvx * 24576u;
        }
        if (req_vtcm > vtcm_size) {
            return false;
        }
        kparams->kernel_type   = HTP_GDN_KERNEL_HVX_RECURRENT;
        kparams->pipeline      = 0;
        kparams->n_heads_batch = 1;
        kparams->vtcm_size     = (uint32_t) req_vtcm;
    }

    kparams->n_hvx               = n_hvx;
    kparams->S_v                 = (uint32_t) S_v;
    kparams->H                   = (uint32_t) H;
    kparams->n_tokens            = (uint32_t) n_tokens;
    kparams->n_seqs              = (uint32_t) n_seqs;
    kparams->K                   = (uint32_t) K;
    kparams->total_rows          = total_rows;
    kparams->kda                 = (g->ne[0] == S_v) ? 1 : 0;
    kparams->state_seq_stride    = state_seq_stride;
    kparams->state_size_per_snap = (uint32_t) (S_v * S_v * H * n_seqs);
    kparams->scale               = 1.0f / sqrtf((float) S_v);
    kparams->flags               = gdn_flags;
    memcpy(kparams->tree_parent, tree_parent, sizeof(kparams->tree_parent));

    if (H > 0)        kparams->div_H   = init_fastdiv_values((uint32_t) H);
    if (q->ne[1] > 0) kparams->div_q1  = init_fastdiv_values((uint32_t) q->ne[1]);
    if (k->ne[1] > 0) kparams->div_k1  = init_fastdiv_values((uint32_t) k->ne[1]);
    if (rq3 > 0)      kparams->div_rq3 = init_fastdiv_values(rq3);
    if (rk3 > 0)      kparams->div_rk3 = init_fastdiv_values(rk3);
    return true;
}

static bool htp_is_qsa_block_pick_name(std::string_view name, std::string_view backend) {
    constexpr std::string_view pick_name = "qsa_block_pick_idx";
    if (name == pick_name) {
        return true;
    }

    // ggml_backend_sched_split_graph names cross-backend inputs "<backend>#<tensor>#<copy>".
    // Match the destination backend and keep this hint local to Hexagon: other
    // backends can use the shared node's op_params for graph-cache matching.
    const size_t backend_end = name.find('#');
    if (backend_end == std::string_view::npos || name.substr(0, backend_end) != backend) {
        return false;
    }
    name.remove_prefix(backend_end + 1);
    const size_t pick_end = name.find('#');
    if (pick_end != pick_name.size() || name.substr(0, pick_end) != pick_name) {
        return false;
    }
    name.remove_prefix(pick_end + 1);
    return !name.empty() && name.find_first_not_of("0123456789") == std::string_view::npos;
}

bool htp_kparams_solve_repeat_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    if (src0->type != GGML_TYPE_F32  && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_I32  &&
        src0->type != GGML_TYPE_Q1_0 && src0->type != GGML_TYPE_Q2_0 &&
        src0->type != GGML_TYPE_IQ2_NL && src0->type != GGML_TYPE_IQ3_NL &&
        src0->type != GGML_TYPE_IQ2_NL_G16 && src0->type != GGML_TYPE_IQ3_NL_G16 && src0->type != GGML_TYPE_IQ5_NL_G16 &&
        src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_IQ4_NL &&
        src0->type != GGML_TYPE_TQ4_0 && src0->type != GGML_TYPE_TQ3_0 &&
        src0->type != GGML_TYPE_Q5_0 && src0->type != GGML_TYPE_Q5_1 &&
        src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if ((src0->type == GGML_TYPE_TQ4_0 || src0->type == GGML_TYPE_TQ3_0) &&
        (ggml_hexagon_tensor_is_tiled(src0) || src0->ne[0] < 128 || (src0->ne[0] % 128) != 0)) {
        return false;
    }

    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(src1) || !ggml_is_contiguous_rows(dst)) {
        return false;
    }

    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }

    if (src0->type == dst->type) {
        if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_I32 && src0->type != GGML_TYPE_F16) {
            return false;
        }
    } else if (src0->type == GGML_TYPE_I32) {
        return false;
    } else if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t ne03 = src0->ne[3];

    const uint32_t ne10 = src1->ne[0];
    const uint32_t ne11 = src1->ne[1];
    const uint32_t ne12 = src1->ne[2];
    const uint32_t nr   = ne10 * ne11 * ne12;

    const bool tiled = ggml_hexagon_tensor_is_tiled(src0);
    if (!tiled && ggml_hexagon_tensor_has_tiled_base(src0)) {
        // Raw view into a tiled base tensor cannot be read by the flat GET_ROWS kernel.
        return false;
    }
    const int  wtype = (tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    if (!tiled && htp_tensor_get_row_size(wtype, ne00) == 0u) {
        return false;
    }

    if (tiled) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_TILED;
    } else if (src0->type == dst->type) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
    } else {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_FLAT;
    }

    const uint32_t total_tasks          = nr;
    const uint32_t min_tasks_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst->nb[1] - 1) / dst->nb[1]));
    const uint32_t max_hvx              = (std::max)(1u, total_tasks / min_tasks_per_hvx);
    const size_t   vtcm_size            = htp_session_vtcm_size(sess);

    kparams->n_hvx = (std::min)(htp_session_n_hvx(sess), max_hvx);

    struct htp_get_rows_vtcm_layout vtcm_layout = {};
    while (kparams->n_hvx > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, wtype, ne00, total_tasks, src1->type, kparams->n_hvx);
        if (vtcm_layout.total_bytes <= vtcm_size) {
            break;
        }
        --kparams->n_hvx;
    }

    if (kparams->n_hvx == 0 && total_tasks > 0) {
        const ggml_tensor * pick_root = src1->view_src ? src1->view_src : src1;
        const bool is_qsa_block_pick_ddr =
            htp_fusion_enabled(HTP_FUSE_TOP_K_MASK) &&
            kparams->kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE &&
            src0->type == GGML_TYPE_I32 &&
            src1->type == GGML_TYPE_I32 &&
            ne00 == 1u &&
            (uint64_t) total_tasks * sizeof(int32_t) <= UINT32_MAX &&
            htp_is_qsa_block_pick_name(pick_root->name, htp_session_name(sess)) &&
            !htp_session_tensor_is_extended(sess, src1) &&
            ggml_is_contiguous(src1);
        if (is_qsa_block_pick_ddr) {
            // Keep oversized qsa_block_pick_idx (e.g. ub=1024 [2051, 1024] I32 = 8.01 MiB > 7.5 MiB VTCM)
            // on HTP by reading src1 directly from DDR so HTP_TOP_K_MASK_BLOCK_PICK fusion can fire.
            // Scoped to qsa_block_pick_idx while TOP_K_MASK fusion is enabled so generic oversized
            // SAMETYPE GET_ROWS ops do not fall back to per-row 4-byte DDR DMAs.
            kparams->n_hvx     = (std::min)(htp_session_n_hvx(sess), max_hvx);
            kparams->flags     = HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1;
            kparams->vtcm_size = 0;
        } else {
            htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, wtype, ne00, total_tasks, src1->type, 1);
            kparams->vtcm_size = vtcm_layout.total_bytes;
        }
    } else {
        kparams->vtcm_size = (total_tasks == 0) ? 0 : vtcm_layout.total_bytes;
    }
    kparams->total_tasks = total_tasks;

    kparams->div_ne10      = ne10 > 0 ? init_fastdiv_values(ne10) : fastdiv_values{0, 0};
    kparams->div_ne10_ne11 = (ne10 * ne11) > 0 ? init_fastdiv_values(ne10 * ne11) : fastdiv_values{0, 0};
    kparams->div_ne02      = ne02 > 0 ? init_fastdiv_values(ne02) : fastdiv_values{0, 0};
    kparams->div_ne03      = ne03 > 0 ? init_fastdiv_values(ne03) : fastdiv_values{0, 0};

    if (total_tasks == 0) {
        return true;
    }
    return kparams->n_hvx > 0 && (size_t) kparams->vtcm_size <= vtcm_size;
}

bool htp_kparams_solve_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_get_rows_kernel_params * kparams
) {
    return htp_kparams_solve_repeat_get_rows(sess, op->src[0], op->src[1], op, kparams);
}

bool htp_kparams_solve_set_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_set_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op->src[2] ? op->src[2] : op;

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, src1)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 &&
        dst->type != GGML_TYPE_Q8_0 && dst->type != GGML_TYPE_Q4_0 &&
        dst->type != GGML_TYPE_TQ4_0 && dst->type != GGML_TYPE_TQ3_0) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || dst->ne[0] != src0->ne[0]) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0)) {
        return false;
    }
    if ((dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_Q4_0) &&
        (src0->ne[0] < 32 || (src0->ne[0] % 32) != 0)) {
        return false;
    }
    if ((dst->type == GGML_TYPE_TQ4_0 || dst->type == GGML_TYPE_TQ3_0) &&
        (src0->ne[0] < 128 || (src0->ne[0] % 128) != 0)) {
        return false;
    }
    const size_t dst_row_size = htp_tensor_get_row_size((int) dst->type, (uint32_t) src0->ne[0]);
    if (dst_row_size == 0u || dst->nb[1] < dst_row_size) {
        return false;
    }

    const uint32_t nr = (uint32_t) src0->ne[1];

    kparams->n_hvx       = (std::min)(htp_session_n_hvx(sess), nr);
    kparams->total_tasks = nr;
    if (kparams->n_hvx == 0u) {
        return false;
    }

    struct htp_set_rows_vtcm_layout vtcm_layout;
    htp_set_rows_vtcm_layout_build(&vtcm_layout, (int) dst->type, (uint32_t) src0->ne[0], kparams->n_hvx);
    if (vtcm_layout.total_bytes == 0u || vtcm_layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }
    kparams->vtcm_size = (uint32_t) vtcm_layout.total_bytes;

    return true;
}

bool htp_kparams_solve_softmax(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_softmax_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (src2) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[2] > 512) {
        return false;
    }
    if (src1) {
        if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
            src0->ne[0] != src1->ne[0] || src1->ne[1] < src0->ne[1] ||
            src0->ne[2] % src1->ne[2] != 0 || src0->ne[3] % src1->ne[3] != 0 ||
            !ggml_is_contiguous(src1)) {
            return false;
        }
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const uint32_t src0_nrows          = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t   dst_data_row_size   = op->ne[0] * ggml_type_size(op->type);
    const uint32_t min_rows_per_hvx    = (uint32_t) (std::max<size_t>(1, (128 + dst_data_row_size - 1) / dst_data_row_size));
    const uint32_t max_hvx             = (std::max)(1u, src0_nrows / min_rows_per_hvx);
    const uint32_t n_hvx               = (std::min)(htp_session_n_hvx(sess), max_hvx);

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    &op->op_params[0], sizeof(float));
    memcpy(&max_bias, &op->op_params[1], sizeof(float));

    kparams->scale    = scale;
    kparams->max_bias = max_bias;

    const uint32_t n_head      = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    kparams->n_head      = n_head;
    kparams->n_head_log2 = n_head_log2;

    if (max_bias > 0.0f && n_head_log2 > 0) {
        kparams->m0 = powf(2.0f, -(max_bias) / n_head_log2);
        kparams->m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    } else {
        kparams->m0 = 1.0f;
        kparams->m1 = 1.0f;
    }

    kparams->use_src1 = (src1 != nullptr) ? 1 : 0;
    kparams->use_f16  = (src1 != nullptr && src1->type == GGML_TYPE_F16) ? 1 : 0;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne10 = src1 ? src1->ne[0] : 1;

    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout, ne00, ne10, kparams->use_src1 != 0, kparams->use_f16 != 0, n_hvx);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->n_hvx     = n_hvx;
    kparams->vtcm_size = (uint32_t) layout.total_bytes;

    if (!kparams->use_src1) {
        kparams->kernel_type = HTP_SOFTMAX_KERNEL_NOMASK;
    } else if (kparams->use_f16) {
        kparams->kernel_type = HTP_SOFTMAX_KERNEL_MASK_F16;
    } else {
        kparams->kernel_type = HTP_SOFTMAX_KERNEL_MASK_F32;
    }

    if (src0->ne[1] > 0) kparams->div_ne01 = init_fastdiv_values(src0->ne[1]);
    if (src0->ne[2] > 0) kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);
    const uint32_t ne12 = src1 ? src1->ne[2] : 1;
    const uint32_t ne13 = src1 ? src1->ne[3] : 1;
    if (ne12 > 0) kparams->div_ne12 = init_fastdiv_values(ne12);
    if (ne13 > 0) kparams->div_ne13 = init_fastdiv_values(ne13);

    return true;
}

bool htp_kparams_solve_rope(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_rope_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    // NOTE: our core has no `truncate` rope option; it always uses the
    // truncating behaviour, so there is nothing to reject here.

    if (!src0 || !src1 || !dst) {
        return false;
    }
    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_I32) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, src1)) {
        return false;
    }
    if (src0->ne[0] <= 0) {
        return false;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    if (src0_nrows == 0) {
        return false;
    }

    const int32_t * op_params = &op->op_params[0];
    const int n_dims = op_params[1];
    const int mode   = op_params[2];
    const int n_offs = op_params[15];

    if (n_dims < 0 || n_dims % 2 != 0) {
        return false;
    }
    if (n_offs < 0 || (n_offs % 32 != 0) || (n_offs + n_dims > src0->ne[0])) {
        return false;
    }

    float freq_base;
    memcpy(&freq_base, op_params + 5, sizeof(float));
    if (freq_base < 0.0f) {
        return false;
    }

    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_VISION &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;

    if (mode == GGML_ROPE_TYPE_VISION && (n_dims != (int) (src0->ne[0] / 2) || n_offs != 0)) {
        return false;
    }
    if (is_mrope) {
        const int32_t * sections = op_params + 11;
        if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
            return false;
        }
    }

    const int64_t min_pos_len = (is_mrope || mode == GGML_ROPE_TYPE_VISION) ? src0->ne[2] * 4 : src0->ne[2];
    if (src1->ne[0] < min_pos_len || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (src2) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2) || src2->ne[0] < (n_dims / 2)) {
            return false;
        }
    }

    if (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        src0->nb[1] < src0->ne[0] * sizeof(float) || dst->nb[1] < dst->ne[0] * sizeof(float)) {
        return false;
    }

    const uint32_t n_hvx          = (std::min)(htp_session_n_hvx(sess), src0_nrows);
    const uint32_t n_freq_factors = src2 ? (uint32_t) src2->ne[0] : 0;

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], n_hvx, n_freq_factors);
    if (layout.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->n_hvx        = n_hvx;
    kparams->vtcm_size    = (uint32_t) layout.total_bytes;
    kparams->div_ne2_ne1  = init_fastdiv_values(dst->ne[2] * dst->ne[1]);
    kparams->div_ne1      = init_fastdiv_values(dst->ne[1]);

    return true;
}

bool htp_kparams_solve_ssm_conv(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_ssm_conv_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t d_conv_64  = src1->ne[0];
    const int64_t d_inner_64 = src0->ne[1];
    const int64_t n_t_64     = dst->ne[1];
    const int64_t n_s_64     = dst->ne[2];

    if (d_conv_64 <= 0 || d_conv_64 > 32 || d_inner_64 <= 0) {
        return false;
    }
    if (src0->ne[0] != d_conv_64 - 1 + n_t_64 || src0->ne[1] != d_inner_64 || src0->ne[2] != n_s_64) {
        return false;
    }
    if (src1->ne[0] != d_conv_64 || src1->ne[1] != d_inner_64) {
        return false;
    }
    if (dst->ne[0] != d_inner_64 || dst->ne[1] != n_t_64 || dst->ne[2] != n_s_64) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] != src0->ne[0] * sizeof(float) || src1->nb[1] != src1->ne[0] * sizeof(float)) {
        return false;
    }

    const uint32_t d_conv  = (uint32_t) d_conv_64;
    const uint32_t d_inner = (uint32_t) d_inner_64;
    const uint32_t n_t     = (uint32_t) n_t_64;
    const uint32_t n_s     = (uint32_t) n_s_64;
    const uint32_t ncs     = (uint32_t) src0->ne[0];

    const int32_t n_tree_nodes = ggml_get_op_params_i32(op, 0);
    const bool    tree_verify  = (n_tree_nodes > 0);
    int8_t tree_parent[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    if (tree_verify) {
        if (n_tree_nodes != (int32_t) n_t || n_tree_nodes > 8 || n_s != 1) {
            return false;
        }
        const int32_t w0 = ggml_get_op_params_i32(op, 1);
        const int32_t w1 = ggml_get_op_params_i32(op, 2);
        memcpy(&tree_parent[0], &w0, sizeof(w0));
        memcpy(&tree_parent[4], &w1, sizeof(w1));
        if (tree_parent[0] != -1) {
            return false;
        }
        for (int32_t t = 1; t < n_tree_nodes; ++t) {
            if (tree_parent[t] < 0 || tree_parent[t] >= t) {
                return false;
            }
        }
    }

    const uint32_t n_hvx     = (std::min)(htp_session_n_hvx(sess), (d_inner + 31) / 32);
    const size_t   vtcm_size = htp_session_vtcm_size(sess);

    kparams->n_hvx     = n_hvx;
    kparams->d_conv    = d_conv;
    kparams->d_inner   = d_inner;
    kparams->n_t       = n_t;
    kparams->n_s       = n_s;
    kparams->flags     = tree_verify ? HTP_SSM_CONV_FLAG_TREE_VERIFY : 0u;
    memcpy(kparams->tree_parent, tree_parent, sizeof(kparams->tree_parent));

    const uint32_t raw_rpt         = (d_inner + n_hvx - 1) / n_hvx;
    const uint32_t d_inner_per_hvx = hex_round_up(raw_rpt, 32);

    if (n_t == 1) {
        kparams->d_inner_tile = d_inner_per_hvx;
    } else {
        const uint32_t src1_raw_bytes    = hex_round_up(d_inner_per_hvx * d_conv * sizeof(float), 128) + 128;
        const uint32_t src1_T_bytes      = hex_round_up(d_conv * d_inner_per_hvx * sizeof(float), 128);
        const uint32_t vtcm_src1_per_hvx = src1_raw_bytes + src1_T_bytes;

        const size_t   vtcm_budget     = (vtcm_size > 0 ? vtcm_size / n_hvx : (1024 * 1024));
        const uint32_t src0_block_T    = hex_round_up(ncs * 32 * sizeof(float), 128);
        const size_t   fixed_bytes     = vtcm_src1_per_hvx + src0_block_T;
        const size_t   avail_for_tiles = vtcm_budget > fixed_bytes ? vtcm_budget - fixed_bytes : (128 * 1024);

        uint32_t target_max_tile = hex_round_up((d_inner_per_hvx + 3) / 4, 32);
        target_max_tile          = (std::max)(target_max_tile, 32u);
        target_max_tile          = (std::min)(target_max_tile, 128u);

        const size_t raw_stride_bytes = ncs * sizeof(float) + sizeof(float);
        uint32_t d_inner_tile = (uint32_t) (avail_for_tiles / (2 * (raw_stride_bytes + n_t * sizeof(float))));
        d_inner_tile          = (d_inner_tile / 32) * 32;
        if (d_inner_tile == 0) {
            d_inner_tile = 32;
        }
        if (d_inner_tile > target_max_tile) {
            d_inner_tile = target_max_tile;
        }
        if (d_inner_tile > d_inner_per_hvx) {
            d_inner_tile = d_inner_per_hvx;
        }
        kparams->d_inner_tile = d_inner_tile;
    }

    struct htp_ssm_conv_vtcm_layout L;
    htp_ssm_conv_vtcm_layout_build(&L, d_inner_per_hvx, d_conv, n_t, kparams->d_inner_tile, n_hvx);

    kparams->vtcm_size        = (uint32_t) L.total_bytes;
    kparams->div_d_inner_tile = init_fastdiv_values(kparams->d_inner_tile);

    return L.total_bytes <= vtcm_size;
}

bool htp_kparams_solve_sort(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_sort_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;
    const bool is_top_k             = (op->op == GGML_OP_TOP_K);

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows    = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t ne00          = src0->ne[0];
    const uint32_t k             = dst->ne[0];
    const uint32_t n_hvx_max     = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4;
    const size_t   vtcm_budget   = htp_session_vtcm_size(sess) > 0 ? htp_session_vtcm_size(sess) : (8 * 1024 * 1024);

    int32_t order = GGML_SORT_ORDER_DESC;
    if (!is_top_k) {
        order = ((const int32_t *) op->op_params)[0];
    }

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, ne00, total_rows, k, n_hvx_max, vtcm_budget, is_top_k)) {
        return false;
    }
    if (layout.tiled_mode && (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(int32_t))) {
        return false;
    }

    kparams->n_hvx         = layout.n_hvx;
    kparams->order         = (uint32_t) order;
    kparams->is_top_k      = is_top_k ? 1 : 0;
    kparams->chunk_elems   = layout.chunk_elems;
    kparams->n_chunks      = layout.n_chunks;
    kparams->vtcm_size     = (uint32_t) layout.total_bytes;
    kparams->merge_elems   = layout.merge_elems;
    kparams->n_slots       = layout.n_slots;
    kparams->div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->div_ne01_ne02 = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[2]));
    kparams->tiled_mode    = layout.tiled_mode;

    return true;
}

// Shrink until the layout fits: halve tile_cols down to 1024 columns, then drop threads. False below the VTCM floor.
static bool htp_top_k_mask_search(struct htp_top_k_mask_vtcm_layout * L, const struct htp_top_k_mask_shape * S, uint32_t kernel_type,
                                  size_t vtcm_size, uint32_t * n_hvx, uint32_t * tile_cols) {
    const uint32_t min_cols = 1024;
    while (true) {
        htp_top_k_mask_vtcm_layout_build(L, S, kernel_type, *n_hvx, *tile_cols);
        if (L->total_bytes <= vtcm_size) {
            return true;
        }
        if (*tile_cols > min_cols) {
            *tile_cols = (std::max)(min_cols, (uint32_t) hex_round_up(*tile_cols / 2, 64));
        } else if (*n_hvx > 1) {
            (*n_hvx)--;
        } else {
            return false;
        }
    }
}

// Row r of t (same ne[1..3] as dst) is at r * nb[1]: the NPU needs one stride per input.
// A mask broadcasts by i mod ne: its rows are dense above nb[1], the divisors and dst ne[1..2] fit 16 bits.
static bool htp_top_k_mask_mask_ok(const struct ggml_tensor * m, const struct ggml_tensor * dst) {
    return m->ne[1] <= UINT16_MAX && m->ne[2] <= UINT16_MAX && m->ne[3] <= UINT16_MAX && dst->ne[1] <= UINT16_MAX && dst->ne[2] <= UINT16_MAX &&
           (m->ne[2] == 1 || m->nb[2] == m->nb[1] * m->ne[1]) &&
           (m->ne[3] == 1 || m->nb[3] == m->nb[1] * m->ne[1] * m->ne[2]);
}

static bool htp_top_k_mask_row_flat(const struct ggml_tensor * t, const struct ggml_tensor * dst) {
    return t->ne[1] == dst->ne[1] && t->ne[2] == dst->ne[2] && t->ne[3] == dst->ne[3] &&
           (t->ne[2] == 1 || t->nb[2] == t->nb[1] * t->ne[1]) &&
           (t->ne[3] == 1 || t->nb[3] == t->nb[1] * t->ne[1] * t->ne[2]);
}

bool htp_kparams_solve_top_k_mask(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * top_k,
    const struct ggml_tensor * score,
    const struct ggml_tensor * blocks,
    const struct ggml_tensor * extra,
    const struct ggml_tensor * dst,
    struct htp_top_k_mask_kernel_params * kparams,
    bool block_pick
) {
    memset(kparams, 0, sizeof(*kparams));

    if (!mask || !top_k || !dst) {
        return false;
    }

    if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || dst->type != mask->type) {
        return false;
    }
    const size_t elem_size = ggml_type_size(dst->type);
    if (mask->nb[0] != elem_size || dst->nb[0] != elem_size || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (top_k->type != GGML_TYPE_I32 || top_k->nb[0] != 4) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || score->nb[0] != 4)) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || extra->nb[0] != 4)) {
        return false;
    }
    // flat row addressing: inputs follow the dst rows, a mask with more than one row too
    if (!htp_top_k_mask_row_flat(top_k, dst) || (score && !htp_top_k_mask_row_flat(score, dst)) ||
        (extra && !htp_top_k_mask_row_flat(extra, dst)) || (ggml_nrows(mask) > 1 && !htp_top_k_mask_mask_ok(mask, dst))) {
        return false;
    }
    // the kernel scales block ids by blocks->nb[1] with a 16-bit vector multiply
    if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->nb[0] != 4 || blocks->nb[1] != (size_t) blocks->ne[0] * 4 || blocks->nb[1] > INT16_MAX)) {
        return false;
    }

    struct htp_top_k_mask_shape S = {};
    S.n_kv          = (uint32_t) dst->ne[0];
    S.elem_size     = (uint32_t) elem_size;
    S.n_top         = (uint32_t) top_k->ne[0];
    S.n_blk         = blocks ? (uint32_t) blocks->ne[0] : 0;
    S.n_pick        = (uint32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : dst->ne[0]);
    S.n_extra       = extra ? (uint32_t) extra->ne[0] : 0;
    const uint32_t total_rows = (uint32_t) ggml_nrows(dst);
    S.has_score     = score  ? 1 : 0;
    S.has_blocks    = blocks ? 1 : 0;
    S.mask_resident = ggml_nrows(mask) == 1 ? 1 : 0;
    S.block_pick    = block_pick ? 1 : 0;

    // empty inputs would give out-of-range gathers and zero-length DMA rows: leave them to the CPU
    if (S.n_kv == 0 || total_rows == 0 || S.n_pick == 0 || S.n_top == 0 || (blocks && S.n_blk == 0) || (extra && S.n_extra == 0)) {
        return false;
    }
    if (block_pick) {
        if (!score || !blocks || !extra) {
            return false;
        }
        if ((uint32_t) score->ne[0] != S.n_pick || S.n_blk < 2u || S.n_blk > 8u || S.n_extra < S.n_blk) {
            return false;
        }
        const uint32_t expect_k_blk = (S.n_extra + S.n_blk - 1u) / S.n_blk + 1u;
        if (S.n_top != expect_k_blk || S.n_top < 3u) {
            return false;
        }
    }

    // PICKS for one row with a resident mask when its single row tile fits, ROWS otherwise
    const uint32_t sess_threads = (std::max)(1u, htp_session_n_hvx(sess));
    const uint64_t u16_max      = (uint64_t) UINT16_MAX * HTP_TOP_K_MASK_UNIT;
    const size_t   vtcm_size    = (std::min)(htp_session_vtcm_size(sess), (size_t) u16_max);

    uint32_t kernel_type = HTP_TOP_K_MASK_KERNEL_ROWS;
    uint32_t n_hvx       = sess_threads;
    uint32_t tile_cols   = 0;

    struct htp_top_k_mask_vtcm_layout L;
    bool found = false;
    if (total_rows == 1 && S.mask_resident && sess_threads > 1) {
        kernel_type = HTP_TOP_K_MASK_KERNEL_PICKS;
        tile_cols   = hex_round_up(S.n_kv, 64);
        htp_top_k_mask_vtcm_layout_build(&L, &S, kernel_type, n_hvx, tile_cols);
        found       = L.total_bytes <= vtcm_size;
    }
    if (!found) {
        kernel_type = HTP_TOP_K_MASK_KERNEL_ROWS;
        n_hvx       = (std::max)(1u, (std::min)(sess_threads, total_rows));
        tile_cols   = hex_round_up(S.n_kv, 64);
        found       = htp_top_k_mask_search(&L, &S, kernel_type, vtcm_size, &n_hvx, &tile_cols);
    }
    if (!found) {
        return false;
    }

    // compact kernel_params fields: sizes and offsets in HTP_TOP_K_MASK_UNIT bytes as u16, all multiples of the unit
    const uint32_t extra_vtcm = block_pick ? 32u : S.n_extra;
    const uint64_t off_extra  = htp_top_k_mask_rowin_off_extra(S.n_top);
    const uint64_t off_score  = htp_top_k_mask_rowin_off_score(S.n_top, extra_vtcm);
    if (L.rowin_bytes > u16_max || L.tile_bytes > u16_max || off_extra > u16_max || off_score > u16_max || L.off_scratch > u16_max) {
        return false;
    }
    const auto units = [](uint64_t bytes) { return (uint16_t) (bytes / HTP_TOP_K_MASK_UNIT); };

    kparams->n_hvx        = (uint8_t) n_hvx;
    kparams->kernel_type  = (uint8_t) kernel_type;
    kparams->flags        = (dst->type == GGML_TYPE_F16 ? HTP_TOP_K_MASK_F16 : 0) |
                            (score  ? HTP_TOP_K_MASK_HAS_SCORE  : 0) |
                            (blocks ? HTP_TOP_K_MASK_HAS_BLOCKS : 0) |
                            ((extra && !block_pick) ? HTP_TOP_K_MASK_HAS_EXTRA : 0) |
                            (S.mask_resident ? HTP_TOP_K_MASK_MASK_RESIDENT : 0) |
                            (block_pick ? HTP_TOP_K_MASK_BLOCK_PICK : 0);
    kparams->elem_size    = (uint8_t) elem_size;
    kparams->vtcm_size    = (uint32_t) L.total_bytes;
    kparams->n_kv         = S.n_kv;
    kparams->n_top        = S.n_top;
    kparams->n_pick       = S.n_pick;
    kparams->n_extra      = S.n_extra;
    kparams->ninf         = dst->type == GGML_TYPE_F16 ? 0xfc00fc00u : 0xff800000u;
    kparams->blocks_bytes = (uint32_t) L.blocks_bytes;
    kparams->score_bytes  = score ? S.n_pick * 4 : 0;
    kparams->tile_cols    = tile_cols;
    kparams->n_col_tiles  = (S.n_kv + tile_cols - 1) / tile_cols;
    kparams->n_blk        = (uint16_t) S.n_blk;
    kparams->blocks_nb1   = (uint16_t) (blocks ? blocks->nb[1] : 0);
    kparams->off_blocks_u  = units(L.off_blocks);
    kparams->off_mask_u    = units(L.off_mask);
    kparams->off_rowin_u   = units(L.off_rowin);
    kparams->off_tiles_u   = units(L.off_tiles);
    kparams->off_mtiles_u  = units(L.off_mtiles);
    kparams->off_scratch_u = units(L.off_scratch);
    kparams->rowin_units     = units(L.rowin_bytes);
    kparams->tile_units      = units(L.tile_bytes);
    kparams->off_extra_units = units(off_extra);
    kparams->off_score_units = units(off_score);

    if (kernel_type == HTP_TOP_K_MASK_KERNEL_PICKS) {
        // per thread slices of the static copies and of the flag clear, a multiple of the unit
        const auto slice = [&](uint64_t n) { return units(hex_round_up((n + n_hvx - 1) / n_hvx, HTP_TOP_K_MASK_UNIT)); };
        kparams->u.picks.picks_per_hvx    = (uint32_t) hex_round_up((S.n_top + n_hvx - 1) / n_hvx, 32);
        kparams->u.picks.blocks_slice_u   = slice(L.blocks_bytes);
        kparams->u.picks.top_slice_u      = slice((uint64_t) S.n_top * 4);
        kparams->u.picks.extra_slice_u    = slice((uint64_t) (block_pick ? S.n_blk : S.n_extra) * 4);
        kparams->u.picks.score_slice_u    = slice(kparams->score_bytes);
        kparams->u.picks.flags_slice_u    = slice(L.tile_bytes);
    } else {
        kparams->u.rows.total_rows       = total_rows;
        kparams->u.rows.rs_top           = (uint32_t) top_k->nb[1];
        kparams->u.rows.rs_extra         = extra ? (uint32_t) extra->nb[1] : 0;
        kparams->u.rows.rs_score         = score ? (uint32_t) score->nb[1] : 0;
        kparams->u.rows.rs_dst           = (uint32_t) dst->nb[1];
        kparams->u.rows.mask_nb1         = (uint32_t) mask->nb[1];
        if (S.mask_resident) {
            kparams->u.rows.m.mask_bytes = (uint32_t) L.mask_bytes;
        } else {
            const int64_t d[5] = { dst->ne[1], dst->ne[2], mask->ne[1], mask->ne[2], mask->ne[3] };
            for (int k = 0; k < 5; k++) {
                const struct fastdiv_values fd = init_fastdiv_values((uint32_t) d[k]);
                kparams->u.rows.m.dec.mp[k] = fd.mp;
                kparams->u.rows.m.dec.l[k]  = (uint8_t) fd.l;
                kparams->u.rows.m.dec.ne[k] = (uint16_t) d[k];
            }
        }
    }

    return true;
}

bool htp_kparams_solve_top_k_mask_op(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_top_k_mask_kernel_params * kparams
) {
    return htp_kparams_solve_top_k_mask(sess, op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op, kparams);
}

bool htp_lightning_indexer_can_collapse(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst
) {
    if (!q || !k || !w || !m || !dst) {
        return false;
    }

    // 2D K normalization: ne[1] is n_kv, ne[2] is 1
    const bool can_collapse_k = (k->ne[1] > 1 && k->ne[2] == 1);

    // Stream-to-token collapse across q, w, dst (and m)
    bool can_collapse_stream = false;
    if (q->ne[3] > 1 && k->ne[3] == 1) {
        const bool q_ok = (q->nb[3] == (size_t) q->ne[2] * q->nb[2]);
        const bool dst_ok = (dst->ne[3] == q->ne[3] && dst->ne[2] == 1 && dst->ne[1] == q->ne[2] &&
                             dst->nb[3] == (size_t) dst->ne[1] * dst->nb[1]);
        const bool w_ok = (w->ne[3] == q->ne[3] && w->ne[2] == 1 && w->ne[1] == q->ne[2] &&
                           w->nb[3] == (size_t) w->ne[1] * w->nb[1]) ||
                          (w->ne[3] == 1 && w->ne[1] == q->ne[2] * q->ne[3]);
        const bool m_ok = (m->ne[3] == q->ne[3] && m->ne[2] == 1 && m->ne[1] == q->ne[2] &&
                           m->nb[3] == (size_t) m->ne[1] * m->nb[1]) ||
                          (m->ne[3] == 1 && m->ne[1] == q->ne[2] * q->ne[3]);
        can_collapse_stream = q_ok && dst_ok && w_ok && m_ok;
    }

    return can_collapse_k || can_collapse_stream;
}

void htp_lightning_indexer_collapse_tensors(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    struct ggml_tensor * q_c,
    struct ggml_tensor * k_c,
    struct ggml_tensor * w_c,
    struct ggml_tensor * m_c,
    struct ggml_tensor * dst_c
) {
    *q_c   = *q;
    *k_c   = *k;
    *w_c   = *w;
    *m_c   = *m;
    *dst_c = *dst;

    if (k->ne[1] > 1 && k->ne[2] == 1) {
        k_c->ne[2] = k->ne[1];
        k_c->ne[1] = 1;
        k_c->nb[1] = k->nb[1];
        k_c->nb[2] = k->nb[1];
        k_c->nb[3] = k->nb[2];
    }

    if (q->ne[3] > 1 && k->ne[3] == 1) {
        const int64_t n_tokens_collapsed = (int64_t) q->ne[2] * q->ne[3];

        q_c->ne[2] = n_tokens_collapsed;
        q_c->ne[3] = 1;
        q_c->nb[3] = (size_t) q_c->ne[2] * q_c->nb[2];

        if (w->ne[3] == q->ne[3]) {
            w_c->ne[1] = n_tokens_collapsed;
            w_c->ne[3] = 1;
            w_c->nb[2] = (size_t) w_c->ne[1] * w_c->nb[1];
            w_c->nb[3] = w_c->nb[2];
        }

        dst_c->ne[1] = n_tokens_collapsed;
        dst_c->ne[3] = 1;
        dst_c->nb[2] = (size_t) dst_c->ne[1] * dst_c->nb[1];
        dst_c->nb[3] = dst_c->nb[2];

        if (m->ne[3] == q->ne[3] && m->ne[1] == q->ne[2]) {
            m_c->ne[1] = n_tokens_collapsed;
            m_c->ne[3] = 1;
            m_c->nb[2] = (size_t) m_c->ne[1] * m_c->nb[1];
            m_c->nb[3] = m_c->nb[2];
        }
    }
}

bool htp_kparams_solve_lightning_indexer_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * op,
    uint8_t flags,
    struct htp_lid_kernel_params * kparams
) {
    if (opt_li_select < 1) {
        return false;
    }

    if (!q || !k || !op) {
        return false;
    }
    const bool has_w = (flags & HTP_LID_FLAG_UNIT_WEIGHTS) == 0;
    const bool has_m = (flags & HTP_LID_FLAG_NO_MASK) == 0;
    if ((has_w && !w) || (has_m && !m)) {
        return false;
    }

    if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (has_w && w->type != GGML_TYPE_F32) {
        return false;
    }
    if (has_m) {
        const enum ggml_type want_m_type = (flags & HTP_LID_FLAG_MASK_F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        if (m->type != want_m_type) {
            return false;
        }
    }

    if (q->ne[0] % 32 != 0 ||
        !ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) ||
        (has_w && !ggml_is_contiguous_rows(w)) || (has_m && !ggml_is_contiguous_rows(m)) ||
        !ggml_is_contiguous_rows(op)) {
        return false;
    }
    if (k->ne[0] != q->ne[0] || k->ne[1] != 1 || k->ne[3] != q->ne[3] ||
        op->ne[0] != k->ne[2] || op->ne[1] != q->ne[2] || op->ne[2] != 1 || op->ne[3] != q->ne[3]) {
        return false;
    }
    if (has_m && (m->ne[0] != k->ne[2] || m->ne[1] != q->ne[2] || m->ne[2] != 1 || m->ne[3] <= 0)) {
        return false;
    }

    const uint32_t n_kv_blocks = (k->ne[2] + HTP_LID_KV_BLOCK - 1) / HTP_LID_KV_BLOCK;
    if (n_kv_blocks == 0 || q->ne[1] <= 0 || q->ne[2] <= 0 || q->ne[3] <= 0) {
        return false;
    }

    const uint32_t D          = q->ne[0];
    const uint32_t n_head     = q->ne[1];
    const uint32_t n_tokens   = q->ne[2];
    const size_t   k_row_size = ggml_row_size(k->type, D);

    memset(kparams, 0, sizeof(*kparams));
    kparams->flags      = flags;
    kparams->k_row_size = (uint32_t) k_row_size;
    kparams->div_n_head = init_fastdiv_values(n_head);
    kparams->div_m_ne3  = init_fastdiv_values(has_m ? (uint32_t) m->ne[3] : 1u);

    if (opt_li_select >= 2 && htp_session_n_hmx(sess) > 0 && D % HMX_FP16_TILE_N_COLS == 0) {
        const uint32_t n_hvx     = htp_session_n_hvx(sess);
        const uint32_t n_stream  = q->ne[3];
        const uint32_t n_dot     = D / HMX_FP16_TILE_N_COLS;

        auto vtcm_usage = [&](uint32_t n_tok, uint32_t kv_block, uint32_t n_qsets) {
            return htp_lid_hmx_compute_vtcm_usage_ex(D, n_head, n_tok, kv_block, n_qsets, n_hvx, k_row_size, flags);
        };

        uint32_t n_tok = (std::min)(n_tokens, (uint32_t) HTP_LID_HMX_TOKENS_MAX);
        while (n_tok > 32 && vtcm_usage(n_tok, 64, 1) > htp_session_vtcm_size(sess)) {
            n_tok /= 2;
        }

        uint32_t n_qsets = n_tok == n_tokens ? (std::min)(n_stream, (uint32_t) HTP_LID_HMX_MAX_QSETS) : 1;
        while (n_qsets > 1 && vtcm_usage(n_tok, 64, n_qsets) > htp_session_vtcm_size(sess)) {
            n_qsets /= 2;
        }

        uint32_t n_qbuf = 1;
        if (n_qsets == 1 && n_head >= 16 && n_stream * ((n_tokens + n_tok - 1) / n_tok) > 1) {
            uint32_t nt2 = n_tok;
            while (nt2 > 32 && vtcm_usage(nt2, 64, 2) > htp_session_vtcm_size(sess)) {
                nt2 /= 2;
            }
            const size_t q_bytes = (size_t) nt2 * n_head * D * sizeof(float);
            const size_t k_bytes = (size_t) k->ne[2] * ggml_row_size(k->type, D);
            if (vtcm_usage(nt2, 64, 2) <= htp_session_vtcm_size(sess) && q_bytes >= k_bytes) {
                n_tok  = nt2;
                n_qbuf = 2;
            }
        }

        const uint32_t n_ch   = (n_tok * n_head + 31) / 32;
        const uint32_t kv_seg = hex_round_up(k->ne[2], 64);
        const uint32_t n_rows = n_qsets * kv_seg;
        const uint32_t bc_max = n_rows <= 512 ? n_rows : (std::max)(256u, n_rows / 4);
        uint32_t kv_block = 64;
        while (kv_block < HTP_LID_HMX_KV_BLOCK_MAX && kv_block < bc_max && (kv_block / 32) * n_ch * (n_dot + 1) < 256 &&
               vtcm_usage(n_tok, kv_block * 2, n_qsets * n_qbuf) <= htp_session_vtcm_size(sess)) {
            kv_block *= 2;
        }

        const size_t vtcm_size = vtcm_usage(n_tok, kv_block, n_qsets * n_qbuf);
        if (vtcm_size <= htp_session_vtcm_size(sess)) {
            const uint32_t n_tt = (n_tokens + n_tok - 1) / n_tok;
            kparams->kernel_type       = HTP_LID_KERNEL_HMX;
            kparams->n_hvx             = n_hvx;
            kparams->n_tokens_tile     = n_tok;
            kparams->n_kv_blocks       = (n_rows + kv_block - 1) / kv_block;
            kparams->blocks_per_hvx    = 0;
            kparams->kv_block          = kv_block;
            kparams->n_qsets           = n_qsets;
            kparams->n_qbuf            = n_qbuf;
            kparams->kv_seg            = kv_seg;
            kparams->n_tt              = n_tt;
            kparams->vtcm_size         = (uint32_t) vtcm_size;
            kparams->div_kv_seg        = init_fastdiv_values(kv_seg);
            kparams->div_n_tt          = init_fastdiv_values(n_tt);
            kparams->div_n_ch          = init_fastdiv_values(n_ch);
            return true;
        }
    }

    const uint32_t n_hvx = (std::min)(htp_session_n_hvx(sess), n_kv_blocks);
    uint32_t n_tok = (std::min)((uint32_t) q->ne[2], (uint32_t) HTP_LID_TOKENS_MAX);
    while (n_tok > 1 && htp_lid_compute_vtcm_usage_ex(D, n_head, n_tok, n_hvx, k_row_size, flags) > htp_session_vtcm_size(sess)) {
        n_tok /= 2;
    }

    const size_t vtcm_size = htp_lid_compute_vtcm_usage_ex(D, n_head, n_tok, n_hvx, k_row_size, flags);
    if (vtcm_size > htp_session_vtcm_size(sess)) {
        return false;
    }

    kparams->kernel_type       = HTP_LID_KERNEL_HVX;
    kparams->n_hvx             = n_hvx;
    kparams->n_tokens_tile     = n_tok;
    kparams->n_kv_blocks       = n_kv_blocks;
    kparams->blocks_per_hvx    = (n_kv_blocks + n_hvx - 1) / n_hvx;
    kparams->kv_block          = HTP_LID_KV_BLOCK;
    kparams->n_qsets           = 1;
    kparams->n_qbuf            = 1;
    kparams->kv_seg            = 0;
    kparams->n_tt              = 0;
    kparams->vtcm_size         = (uint32_t) vtcm_size;

    return true;
}

bool htp_kparams_solve_lightning_indexer_ex(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    uint8_t flags,
    struct htp_lid_kernel_params * kparams
) {
    return htp_kparams_solve_lightning_indexer_impl(sess, q, k, w, m, dst, flags, kparams);
}

bool htp_kparams_solve_lightning_indexer(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_lid_kernel_params * kparams
) {
    if (htp_lightning_indexer_can_collapse(op->src[0], op->src[1], op->src[2], op->src[3], op)) {
        struct ggml_tensor q_c, k_c, w_c, m_c, d_c;
        htp_lightning_indexer_collapse_tensors(op->src[0], op->src[1], op->src[2], op->src[3], op,
                                               &q_c, &k_c, &w_c, &m_c, &d_c);
        return htp_kparams_solve_lightning_indexer_impl(sess, &q_c, &k_c, &w_c, &m_c, &d_c, 0, kparams);
    }
    return htp_kparams_solve_lightning_indexer_impl(sess, op->src[0], op->src[1], op->src[2], op->src[3], op, 0, kparams);
}

bool htp_kparams_solve_get_rows_mean_pool(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    uint32_t pool_ratio,
    float pool_scale,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!src0 || !src1 || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (ggml_hexagon_tensor_is_tiled(src0) || ggml_hexagon_tensor_has_tiled_base(src0)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64)) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_NL:
        case GGML_TYPE_IQ3_NL:
        case GGML_TYPE_IQ2_NL_G16:
        case GGML_TYPE_IQ3_NL_G16:
        case GGML_TYPE_IQ5_NL_G16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_TQ4_0:
        case GGML_TYPE_TQ3_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return false;
    }
    if (pool_ratio == 0 || pool_ratio > HTP_QSA_POOL_MAX_R) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] != 1 ||
        src1->ne[0] <= 0 || src1->ne[1] <= 0 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        (src1->ne[0] % pool_ratio) != 0) {
        return false;
    }
    const size_t src0_row_size = htp_tensor_get_row_size((int) src0->type, (uint32_t) src0->ne[0]);
    if (src0_row_size == 0 || !ggml_is_contiguous_rows(src0) || src0->nb[1] < src0_row_size) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uint32_t blocks_per_stream = (uint32_t) (src1->ne[0] / pool_ratio);
    const uint32_t total_blocks      = blocks_per_stream * (uint32_t) src1->ne[1];
    if (total_blocks == 0 || dst->ne[0] != src0->ne[0] ||
        (uint64_t) dst->ne[1] * (uint64_t) dst->ne[2] * (uint64_t) dst->ne[3] != (uint64_t) total_blocks) {
        return false;
    }

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    uint32_t       n_hvx       = (std::min)(max_hvx, total_blocks);
    struct htp_get_rows_mean_pool_vtcm_layout layout;
    while (n_hvx > 1) {
        htp_get_rows_mean_pool_vtcm_layout_build(&layout, (int) src0->type, (uint32_t) src0->ne[0], pool_ratio, (int) src1->type, n_hvx);
        if (layout.total_bytes <= vtcm_budget) {
            break;
        }
        n_hvx--;
    }
    htp_get_rows_mean_pool_vtcm_layout_build(&layout, (int) src0->type, (uint32_t) src0->ne[0], pool_ratio, (int) src1->type, n_hvx);
    if (n_hvx == 0 || layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_GET_ROWS_KERNEL_MEAN_POOL;
    kparams->n_hvx       = n_hvx;
    kparams->total_tasks = total_blocks;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
    kparams->div_ne10    = init_fastdiv_values(blocks_per_stream);
    kparams->div_ne02    = init_fastdiv_values((uint32_t) src0->ne[2]);
    kparams->pool_ratio  = pool_ratio;
    kparams->pool_scale  = pool_scale;
    return true;
}

bool htp_kparams_solve_get_rows_transpose(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!src0 || !src1 || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) || !ggml_is_contiguous_rows(src1)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t D  = src0->ne[0];
    const int64_t N0 = dst->ne[0];
    const int64_t B  = dst->ne[2];
    if (D <= 0 || (D & 31) != 0 || src0->ne[1] <= 0 ||
        N0 <= 0 || (N0 & 31) != 0 || dst->ne[1] != D || B <= 0) {
        return false;
    }
    const size_t max_2d_stride = (opt_arch >= 75) ? 0x00FFFFFFu : 0xFFFFu;
    if (dst->nb[1] > max_2d_stride) {
        return false;
    }
    const int64_t total_tasks64 = N0 * B;
    if (total_tasks64 <= 0 || total_tasks64 > UINT32_MAX || total_tasks64 != ggml_nelements(src1)) {
        return false;
    }

    const bool tiled = ggml_hexagon_tensor_is_tiled(src0);
    if (!tiled && ggml_hexagon_tensor_has_tiled_base(src0)) {
        return false;
    }
    const int  wtype = (tiled && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) ? GGML_TYPE_F16 : src0->type;
    if (tiled) {
        if (wtype != GGML_TYPE_F16  && wtype != GGML_TYPE_Q1_0 && wtype != GGML_TYPE_Q2_0 &&
            wtype != GGML_TYPE_IQ2_NL && wtype != GGML_TYPE_IQ3_NL &&
            wtype != GGML_TYPE_IQ2_NL_G16 && wtype != GGML_TYPE_IQ3_NL_G16 && wtype != GGML_TYPE_IQ5_NL_G16 &&
            wtype != GGML_TYPE_Q8_0 && wtype != GGML_TYPE_Q4_0 && wtype != GGML_TYPE_IQ4_NL &&
            wtype != GGML_TYPE_Q5_0 && wtype != GGML_TYPE_Q5_1 &&
            wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q5_K && wtype != GGML_TYPE_Q6_K) {
            return false;
        }
    } else {
        if (wtype != GGML_TYPE_F32  && wtype != GGML_TYPE_F16  && wtype != GGML_TYPE_BF16 &&
            wtype != GGML_TYPE_Q1_0 && wtype != GGML_TYPE_Q2_0 &&
            wtype != GGML_TYPE_IQ2_NL && wtype != GGML_TYPE_IQ3_NL &&
            wtype != GGML_TYPE_IQ2_NL_G16 && wtype != GGML_TYPE_IQ3_NL_G16 && wtype != GGML_TYPE_IQ5_NL_G16 &&
            wtype != GGML_TYPE_Q8_0 &&
            wtype != GGML_TYPE_Q4_0 && wtype != GGML_TYPE_TQ4_0 && wtype != GGML_TYPE_TQ3_0 &&
            wtype != GGML_TYPE_IQ4_NL && wtype != GGML_TYPE_Q4_K &&
            wtype != GGML_TYPE_Q5_0 && wtype != GGML_TYPE_Q5_1 &&
            wtype != GGML_TYPE_Q5_K && wtype != GGML_TYPE_Q6_K) {
            return false;
        }
        if ((wtype == GGML_TYPE_TQ4_0 || wtype == GGML_TYPE_TQ3_0) &&
            (src0->ne[0] < 128 || (src0->ne[0] % 128) != 0)) {
            return false;
        }
        if (htp_tensor_get_row_size(wtype, (uint32_t) D) == 0u) {
            return false;
        }
    }

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const uint32_t total_tasks = (uint32_t) total_tasks64;

    static const uint32_t kCandMTiles[] = { 128u, 64u, 32u };
    uint32_t best_m_tile = 0u;
    uint32_t best_n_hvx  = 0u;
    size_t   best_vtcm   = 0u;

    // Prefer largest m_tile that keeps all HVX threads busy (total_tiles >= max_hvx) and fits VTCM.
    for (uint32_t pass = 0u; pass < 2u && best_m_tile == 0u; ++pass) {
        for (uint32_t mt : kCandMTiles) {
            if ((N0 % mt) != 0) {
                continue;
            }
            const uint32_t n_m_per_b   = (uint32_t) (N0 / mt);
            const uint32_t total_tiles = n_m_per_b * (uint32_t) B;
            if (pass == 0u && total_tiles < max_hvx) {
                continue;
            }
            uint32_t nth = (std::min)(max_hvx, total_tiles);
            struct htp_get_rows_transpose_vtcm_layout L;
            if (pass == 0u) {
                htp_get_rows_transpose_vtcm_layout_build(&L, wtype, tiled, (uint32_t) D, total_tasks, (int) src1->type, mt, nth);
                if (L.total_bytes <= vtcm_budget) {
                    best_m_tile = mt;
                    best_n_hvx  = nth;
                    best_vtcm   = L.total_bytes;
                    break;
                }
            } else {
                while (nth > 1u) {
                    htp_get_rows_transpose_vtcm_layout_build(&L, wtype, tiled, (uint32_t) D, total_tasks, (int) src1->type, mt, nth);
                    if (L.total_bytes <= vtcm_budget) {
                        break;
                    }
                    nth--;
                }
                htp_get_rows_transpose_vtcm_layout_build(&L, wtype, tiled, (uint32_t) D, total_tasks, (int) src1->type, mt, nth);
                if (nth > 0u && L.total_bytes <= vtcm_budget) {
                    best_m_tile = mt;
                    best_n_hvx  = nth;
                    best_vtcm   = L.total_bytes;
                    break;
                }
            }
        }
    }

    if (best_m_tile == 0u || best_n_hvx == 0u || best_vtcm == 0u || best_vtcm > vtcm_budget) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_GET_ROWS_KERNEL_TRANSPOSE;
    kparams->flags       = tiled ? HTP_GET_ROWS_FLAG_TRANSPOSE_TILED : 0u;
    kparams->n_hvx       = best_n_hvx;
    kparams->total_tasks = total_tasks;
    kparams->vtcm_size   = (uint32_t) best_vtcm;
    kparams->pool_ratio  = best_m_tile;
    kparams->div_ne10    = init_fastdiv_values((uint32_t) (N0 / best_m_tile));
    return true;
}

bool htp_kparams_solve_get_rows_head_split_f16(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src_tail,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!src0 || !src1 || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (ggml_hexagon_tensor_is_tiled(src0)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32 &&
        src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q4_0 &&
        src0->type != GGML_TYPE_TQ4_0 && src0->type != GGML_TYPE_TQ3_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }
    const bool is_q8_out  = (dst->type == GGML_TYPE_Q8_0  && src0->type == GGML_TYPE_Q8_0);
    const bool is_q4_out  = (dst->type == GGML_TYPE_Q4_0  && src0->type == GGML_TYPE_Q4_0);
    const bool is_tq4_out = (dst->type == GGML_TYPE_TQ4_0 && src0->type == GGML_TYPE_TQ4_0);
    const bool is_tq3_out = (dst->type == GGML_TYPE_TQ3_0 && src0->type == GGML_TYPE_TQ3_0);
    if ((dst->type != GGML_TYPE_F16 && !is_q8_out && !is_q4_out && !is_tq4_out && !is_tq3_out) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((src0->type == GGML_TYPE_TQ4_0 || src0->type == GGML_TYPE_TQ3_0) &&
        (dst->ne[0] < 128 || (dst->ne[0] % 128) != 0)) {
        return false;
    }

    const int64_t D     = dst->ne[0];
    const int64_t N_tot = dst->ne[1];
    const int64_t H     = dst->ne[2];
    const int64_t N     = src1->ne[0];
    if (D <= 0 || (D & 31) != 0 || H <= 0 || H > (int64_t) HTP_GET_ROWS_HEAD_SPLIT_MAX_HEADS ||
        dst->ne[3] != 1 || N <= 0 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != D * H || src0->ne[1] <= 0 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type)) {
        return false;
    }
    const size_t src0_row_bytes = ggml_row_size(src0->type, src0->ne[0]);
    if (src0_row_bytes == 0 || src0->nb[1] < src0_row_bytes) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }

    const int64_t B = src_tail ? src_tail->ne[1] : 0;
    if (src_tail != nullptr) {
        if (src_tail->type != dst->type || !ggml_is_contiguous(src_tail) ||
            src_tail->ne[0] != D || B <= 0 || src_tail->ne[2] != H || src_tail->ne[3] != 1) {
            return false;
        }
    }
    if (N + B != N_tot) {
        return false;
    }

    const size_t   vtcm_budget = htp_session_vtcm_size(sess);
    const uint32_t max_hvx     = htp_session_n_hvx(sess);
    const uint32_t total_tasks = (uint32_t) N;
    const uint32_t max_threads = (std::min)(max_hvx, (std::max)((uint32_t) N, (uint32_t) (src_tail ? H : 1)));

    static const uint32_t kCandChunks[] = { 64u, 32u, 16u, 8u, 4u, 2u, 1u };
    uint32_t best_chunk = 0u;
    uint32_t best_n_hvx = 0u;
    size_t   best_vtcm  = 0u;

    for (uint32_t pass = 0u; pass < 2u && best_chunk == 0u; ++pass) {
        for (uint32_t mc : kCandChunks) {
            if (pass == 0u && (uint32_t) N >= max_hvx && ((uint32_t) N + mc - 1u) / mc < max_hvx) {
                continue;
            }
            uint32_t nth = max_threads;
            if (nth == 0u) nth = 1u;
            struct htp_get_rows_head_split_vtcm_layout L;
            if (pass == 0u) {
                htp_get_rows_head_split_vtcm_layout_build_ex(
                    &L, (int) src0->type, (int) dst->type, (uint32_t) D, (uint32_t) H, total_tasks, (int) src1->type, mc, nth);
                if (L.total_bytes <= vtcm_budget) {
                    best_chunk = mc;
                    best_n_hvx = nth;
                    best_vtcm  = L.total_bytes;
                    break;
                }
            } else {
                while (nth > 1u) {
                    htp_get_rows_head_split_vtcm_layout_build_ex(
                        &L, (int) src0->type, (int) dst->type, (uint32_t) D, (uint32_t) H, total_tasks, (int) src1->type, mc, nth);
                    if (L.total_bytes <= vtcm_budget) {
                        break;
                    }
                    nth--;
                }
                htp_get_rows_head_split_vtcm_layout_build_ex(
                    &L, (int) src0->type, (int) dst->type, (uint32_t) D, (uint32_t) H, total_tasks, (int) src1->type, mc, nth);
                if (nth > 0u && L.total_bytes <= vtcm_budget) {
                    best_chunk = mc;
                    best_n_hvx = nth;
                    best_vtcm  = L.total_bytes;
                    break;
                }
            }
        }
    }

    if (best_chunk == 0u || best_n_hvx == 0u || best_vtcm == 0u || best_vtcm > vtcm_budget) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = is_q8_out  ? HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0
                         : is_q4_out  ? HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q4_0
                         : is_tq4_out ? HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0
                         : is_tq3_out ? HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0
                                      : HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16;
    kparams->flags       = (src_tail != nullptr) ? HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT : 0u;
    kparams->n_hvx       = best_n_hvx;
    kparams->total_tasks = total_tasks;
    kparams->vtcm_size   = (uint32_t) best_vtcm;
    kparams->pool_ratio  = best_chunk;
    return true;
}

bool htp_kparams_solve_get_rows_expand_add(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * score,
    const struct ggml_tensor * cell_blk,
    const struct ggml_tensor * mask,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    if (!score || !cell_blk || !mask || !dst || !kparams) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }
    if (score->type != GGML_TYPE_F32 || cell_blk->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 ||
        (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(score) || !ggml_is_contiguous_rows(cell_blk) ||
        !ggml_is_contiguous_rows(mask)  || !ggml_is_contiguous_rows(dst)) {
        return false;
    }
    const int64_t n_blk    = score->ne[0];
    const int64_t n_tps    = score->ne[1];
    const int64_t n_stream = score->ne[2];
    const int64_t n_kv     = dst->ne[0];
    if (n_blk <= 0 || n_tps <= 0 || n_stream <= 0 || n_kv <= 0 ||
        score->ne[3] != 1 || cell_blk->ne[2] != 1 || cell_blk->ne[3] != 1 ||
        mask->ne[3] != 1 || dst->ne[3] != 1 ||
        cell_blk->ne[0] != n_kv || cell_blk->ne[1] != n_stream ||
        mask->ne[0] != n_kv || mask->ne[1] != n_tps || mask->ne[2] != n_stream ||
        dst->ne[1]  != n_tps || dst->ne[2]  != n_stream) {
        return false;
    }

    const size_t   vtcm_budget  = htp_session_vtcm_size(sess);
    const uint32_t max_hvx      = htp_session_n_hvx(sess);
    const uint32_t n_rows       = (uint32_t) (n_tps * n_stream);

    struct htp_get_rows_expand_add_vtcm_layout layout;
    uint32_t parallel_rows = 0;
    uint32_t n_hvx         = 0;
    uint32_t chunk_elems   = HTP_QSA_EXPAND_CHUNK;

    // Mode 1 (row-parallel with shared VTCM cblk tile): use when n_tps >= max_hvx (prefill / large batch)
    // so every HVX core gets full rows while cblk is DMA'd from DDR only once per stream/tile.
    if ((uint32_t) n_tps >= max_hvx) {
        chunk_elems = HTP_QSA_EXPAND_CHUNK;
        uint32_t nh = (std::min)(max_hvx, (uint32_t) n_tps);
        while (nh > 1) {
            htp_get_rows_expand_add_vtcm_layout_build(
                &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 1u, nh);
            if (layout.total_bytes <= vtcm_budget) {
                break;
            }
            nh--;
        }
        htp_get_rows_expand_add_vtcm_layout_build(
            &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 1u, nh);
        if (nh >= 2 && layout.total_bytes <= vtcm_budget) {
            parallel_rows = 1u;
            n_hvx         = nh;
        }
    }

    // Mode 0 (chunk-parallel across all HVX cores with batched score rows sharing one cblk DMA per chunk):
    // optimal for decode (n_tps == 1) and speculative verify (n_tps = 2..6). Use smaller chunk_elems
    // at <=16K so each HVX thread gets >= 2..4 chunks for full 3-way DMA double-buffering overlap.
    if (n_hvx == 0) {
        chunk_elems = (n_kv <= 16384) ? HTP_QSA_EXPAND_CHUNK_SMALL : HTP_QSA_EXPAND_CHUNK_MED;
        const uint32_t chunks_total = (uint32_t) ((n_kv + chunk_elems - 1) / chunk_elems);
        uint32_t nh = (std::min)(max_hvx, chunks_total);
        while (nh > 1) {
            htp_get_rows_expand_add_vtcm_layout_build(
                &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 0u, nh);
            if (layout.total_bytes <= vtcm_budget) {
                break;
            }
            nh--;
        }
        htp_get_rows_expand_add_vtcm_layout_build(
            &layout, (uint32_t) n_blk, (uint32_t) n_tps, (uint32_t) n_kv, (int) mask->type, chunk_elems, 0u, nh);
        if (nh == 0 || layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
            return false;
        }
        parallel_rows = 0u;
        n_hvx         = nh;
    }

    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_GET_ROWS_KERNEL_EXPAND_ADD;
    kparams->flags       = parallel_rows ? HTP_GET_ROWS_FLAG_EXPAND_PAR_ROWS : 0u;
    kparams->n_hvx       = n_hvx;
    kparams->total_tasks = n_rows;
    kparams->vtcm_size   = (uint32_t) layout.total_bytes;
    kparams->div_ne10    = init_fastdiv_values((uint32_t) n_tps);
    kparams->pool_ratio  = chunk_elems;
    return true;
}
