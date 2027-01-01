#include "dspine-internal.h"

#include "llama-impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace llama_dspine_detail;

namespace {

// DFlash2 / DSpine2 depthwise causal sublayer conv (kernel=2, group_size=16).
// Emits ggml_fill + 3D block views and expands `dynamic` first so Hexagon HTP's
// fused DFLASH2_CONV HVX kernel matches both side=0 and side=1 cleanly.
ggml_tensor * build_dspine_conv2(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t block_size  = hidden->ne[1];
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);
    ggml_context * ctx0 = g.ctx0;

    if (!ggml_is_contiguous(hidden)) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, block_size);
    }
    if (!ggml_is_contiguous(dynamic)) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], block_size);
    }

    // Ensure dynamic projection precedes tap-0 ops in topological order so the
    // 10-op sublayer-conv pattern stays contiguous for HTP fusion.
    ggml_build_forward_expand(g.gf, dynamic);

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, 1);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, block_size);
    ggml_tensor * result = nullptr;

    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        if (tap >= block_size) {
            // Causal shift by tap >= block_size yields all zeros, contributing 0.0f.
            continue;
        }
        ggml_tensor * values = hidden;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, tap, 1), 0.0f);
            ggml_tensor * prev = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, 1,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_concat(ctx0, zeros, prev, 1);
        }
        ggml_tensor * values_3d = ggml_reshape_3d(ctx0, values, group_size, n_groups, block_size);

        ggml_tensor * base_tap = ggml_reshape_3d(ctx0,
                ggml_view_1d(ctx0, base, hidden_size, side * base->nb[2] + tap * base->nb[1]),
                group_size, n_groups, 1);

        ggml_tensor * coeff_tap = ggml_reshape_3d(ctx0,
                ggml_cont(ctx0, ggml_view_2d(ctx0, coeffs, n_groups, block_size,
                        coeffs->nb[3], side * coeffs->nb[2] + tap * coeffs->nb[1])),
                1, n_groups, block_size);

        ggml_tensor * term = ggml_add(ctx0,
                ggml_mul(ctx0, values_3d, base_tap),
                ggml_mul(ctx0, values_3d, coeff_tap));
        result = result ? ggml_add(ctx0, result, term) : term;
    }

    return ggml_reshape_2d(ctx0, result, hidden_size, block_size);
}

// Batched multi-sequence variant of build_dspine_conv2 for N > 1 sequences packed as [H, B * N].
// Shifts tap > 0 strictly within each sequence's B slots (dim 1 of [H, B, N]) with zero cross-seq leakage.
ggml_tensor * build_dspine_conv2_batched(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side,
        int64_t block_size,
        int64_t n_seq) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t total_rows  = block_size * n_seq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);
    GGML_ASSERT(hidden->ne[1] == total_rows && dynamic->ne[1] == total_rows);
    ggml_context * ctx0 = g.ctx0;

    if (!ggml_is_contiguous(hidden)) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, total_rows);
    }
    if (!ggml_is_contiguous(dynamic)) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], total_rows);
    }

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_seq);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, total_rows);
    ggml_tensor * result = nullptr;

    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, std::min(tap, block_size), n_seq), 0.0f);
            if (tap < block_size) {
                ggml_tensor * prev = ggml_cont(ctx0, ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_seq,
                        blocks->nb[1], blocks->nb[2], 0));
                values = ggml_concat(ctx0, zeros, prev, 1);
            } else {
                values = zeros;
            }
        }
        ggml_tensor * values_3d = ggml_reshape_3d(ctx0, values, group_size, n_groups, total_rows);

        ggml_tensor * base_tap = ggml_reshape_3d(ctx0,
                ggml_view_1d(ctx0, base, hidden_size, side * base->nb[2] + tap * base->nb[1]),
                group_size, n_groups, 1);

        ggml_tensor * coeff_tap = ggml_reshape_3d(ctx0,
                ggml_cont(ctx0, ggml_view_2d(ctx0, coeffs, n_groups, total_rows,
                        coeffs->nb[3], side * coeffs->nb[2] + tap * coeffs->nb[1])),
                1, n_groups, total_rows);

        ggml_tensor * term = ggml_add(ctx0,
                ggml_mul(ctx0, values_3d, base_tap),
                ggml_mul(ctx0, values_3d, coeff_tap));
        result = result ? ggml_add(ctx0, result, term) : term;
    }

    return ggml_reshape_2d(ctx0, result, hidden_size, total_rows);
}

ggml_tensor * build_rms_norm_w(
        ggml_context * ctx0,
        ggml_tensor  * x,
        ggml_tensor  * w,
        float          eps) {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), w);
}

} // namespace

llama_model_dspine::graph::graph(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    // During context creation sched_reserve(), dspine_active is false; emit a trivial reserve graph.
    if (!params.dspine_active || params.ctx == nullptr) {
        ggml_tensor * dummy = ggml_scale(ctx0, model.output_norm, 1.0f);
        ggml_build_forward_expand(gf, dummy);
        return;
    }

    const auto & ds = model.dspine;
    const auto & st = params.ctx->dspine_step();

    const int64_t B_full      = (int64_t) hparams.dflash_block_size - 1; // 7
    const int64_t S_snd_full  = B_full - 1;                              // 6
    const int64_t H           = n_embd;                                  // 2048
    const int64_t n_hd        = hparams.n_embd_head_k();                 // 256
    const int64_t qsa_n_kv    = params.dspine_qsa_n_kv;
    const int64_t core_k      = (int64_t) hparams.dspine_qsp_core_k;     // 8192
    const int64_t top_c_k     = (int64_t) hparams.dspine_qsp_top_clusters; // 2
    const int64_t cl_cap      = (int64_t) hparams.dspine_qsp_cluster_cap;  // 256
    const int64_t k_dyn       = top_c_k * cl_cap;                        // 512
    const int64_t spine_dim   = (int64_t) hparams.dspine_qsp_spine_dim;  // 512
    const int64_t qsp_nh      = (int64_t) hparams.dspine_qsp_num_heads;  // 8
    const int64_t qsp_hd      = spine_dim / qsp_nh;                      // 64
    const int64_t tail_nh     = (int64_t) hparams.dspine_tail_num_heads; // 16
    const int64_t tail_hd     = H / tail_nh;                             // 128
    const int32_t tail_steps     = (ds.tail_h_norm == nullptr) ? 0 : std::clamp<int32_t>(params.dspine_tail_steps, 0, (int32_t) B_full);
    const int64_t k_cand         = params.dspine_pass1_topk > 0 ? params.dspine_pass1_topk : (int64_t) hparams.dspine_pass1_topk_cand;
    const bool    no_bridge      = params.dspine_no_bridge || hparams.dspine_bridge_hops == 0 || ds.bridge_core_ids == nullptr;
    const bool    use_selector   = params.dspine_use_selector && tail_steps == 0 && model.dflash_selector_hidden != nullptr;
    const bool    use_minitail   = params.dspine_use_minitail && tail_steps == 0 && ds.minitail_h_proj != nullptr;
    const bool    use_host_embd  = params.dspine_use_host_embd && no_bridge && tail_steps == 0;
    const bool    use_ext        = params.dspine_use_ext_clsm;
    const bool    has_gdn        = params.dspine_has_gdn_state;
    const int32_t qsa_fa_mode    = params.dspine_qsa_fa_mode;
    const bool    has_core_cache = params.dspine_has_core_cache;
    const float   eps            = hparams.f_norm_rms_eps;

    // Causal active-slot shrinking: when zero-bridge/zero-tail single-sequence serving only
    // requests max_out < B_full tokens, every layer (slot_init, causal conv2, causal QSA,
    // causal GDN, per-slot FFN/LM-head) is strictly causal, so computing B < B_full slots
    // is mathematically bit-exact while dropping small batches from HMX into single/dual-pass HVX.
    const bool    can_shrink_b   = (params.dspine_n_seq == 1) && no_bridge && (tail_steps == 0) &&
                                   !params.dspine_capture_debug;
    const int64_t B              = (can_shrink_b && params.dspine_n_prop_active > 0 && params.dspine_n_prop_active < B_full)
            ? (int64_t) params.dspine_n_prop_active
            : B_full;
    const int64_t S_snd          = B - 1;
    const int64_t n_tot_kv       = qsa_n_kv + B;

    // Shared target embeddings & LM head (zero weight duplication)
    GGML_ASSERT(cparams.ctx_other != nullptr && "DSpine2/CLSM-DFlash requires target context (ctx_other) for shared tok_embd");
    const llama_model * model_tgt = llama_get_model(cparams.ctx_other);
    GGML_ASSERT(model_tgt != nullptr && model_tgt->tok_embd != nullptr);
    GGML_ASSERT((model.output != nullptr && no_bridge && tail_steps == 0) || model_tgt->output != nullptr);

    ggml_tensor * tok_embd     = (params.dspine_has_tok_embd_dev && st.t_tok_embd_dev != nullptr)
            ? st.t_tok_embd_dev
            : model_tgt->tok_embd;
    ggml_tensor * lm_head_full = model_tgt->output;
    ggml_tensor * lm_head_p1   = model.output != nullptr ? model.output : lm_head_full;
    ggml_tensor * sl_ids       = ds.shortlist_ids;

    // Target CLSM memory pools (live mode: supports hybrid-idx Qwen4Exp, hybrid Qwen35MoE, and pure KV cache MiniCPM5)
    const llama_kv_cache         * tgt_kv   = nullptr;
    const llama_memory_recurrent * tgt_recr = nullptr;
    if (!use_ext) {
        bool has_hybrid_idx_unused = false;
        dspine_resolve_target_memory(cparams.ctx_other->get_memory(), tgt_kv, tgt_recr, has_hybrid_idx_unused);
        GGML_ASSERT(tgt_kv != nullptr && "DSpine2 live CLSM requires target KV cache (hybrid or pure KV)");
        if (dspine_model_uses_gdn(model)) {
            GGML_ASSERT(tgt_recr != nullptr && "DSpine2 with GDN readers requires hybrid target memory");
        }
    }

    const int64_t N = params.dspine_n_seq;
    if (N > 1) {
        // ===================================================================
        // Batched Multi-Sequence Graph Path (N > 1 active sequences in ONE graph)
        // Reads all model weights ONCE across M = B * N draft token slots while
        // preserving strict per-sequence isolation (RoPE pos, KV stream, QSA mask,
        // valid_prev, GDN boundary/state, bridge, tail/selector).
        // ===================================================================
        GGML_ASSERT(!use_ext && tgt_kv != nullptr);
        const int64_t M = B * N;
        const bool all_gdn_graph = params.dspine_valid_prev;
        const bool any_gdn_state = params.dspine_has_gdn_state && tgt_recr != nullptr;
        const bool use_host_res_ctx = st.layer_fusion_probs_loaded &&
                                      st.layer_fusion_probs_host.size() == (size_t) (6 * n_layer);
        const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(ds.gdn_target_layers);
        const ggml_tensor * s0_ref = (any_gdn_state && tgt_recr != nullptr && (size_t) gdn_lid_0 < tgt_recr->s_l.size())
                ? tgt_recr->s_l[gdn_lid_0]
                : nullptr;
        const int32_t gdn_snap_base = (s0_ref != nullptr) ? (int32_t) s0_ref->ne[1] : 1;

        const bool    use_qsa_rot_k = qsa_n_kv > 0 && params.dspine_qsa_rot_k_n > 0;
        const bool    use_qsa_rot_v = qsa_n_kv > 0 && params.dspine_qsa_rot_v_n > 0;
        ggml_tensor * t_qsa_rot_k   = use_qsa_rot_k ? st.t_qsa_rot_k : nullptr;
        ggml_tensor * t_qsa_rot_v   = use_qsa_rot_v ? st.t_qsa_rot_v : nullptr;
        if (use_qsa_rot_k) {
            GGML_ASSERT(t_qsa_rot_k != nullptr && t_qsa_rot_k->ne[0] == params.dspine_qsa_rot_k_n);
        }
        if (use_qsa_rot_v) {
            GGML_ASSERT(t_qsa_rot_v != nullptr && t_qsa_rot_v->ne[0] == params.dspine_qsa_rot_v_n);
        }

        // --- 0. Batched Graph Inputs ---
        auto inp = std::make_unique<llm_graph_input_dspine_batch>(
                &st, N, n_layer, H, B, qsa_n_kv, qsp_nh, tail_nh,
                any_gdn_state, all_gdn_graph, params.dspine_gdn_from_snap, gdn_snap_base,
                use_host_embd,
                params.dspine_qsa_rot_k_n, params.dspine_qsa_rot_v_n,
                params.dspine_tgt_kv_gen, params.dspine_tgt_recr_gen,
                params.dspine_tgt_kv_alloc, params.dspine_tgt_kv_n_stream);

        if (use_host_embd) {
            inp->t_raw_e_a = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, N);
            inp->t_anc_rms = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, N);
            ggml_set_input(inp->t_raw_e_a);
            ggml_set_input(inp->t_anc_rms);
        } else {
            inp->t_anc_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, N);
            ggml_set_input(inp->t_anc_tok);
        }
        inp->t_pos        = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M);
        inp->t_valid_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, N);
        inp->t_taps6      = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, 6, N);
        ggml_set_input(inp->t_pos);
        ggml_set_input(inp->t_valid_prev);
        ggml_set_input(inp->t_taps6);

        if (use_host_res_ctx) {
            inp->t_res_ctx_5 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, n_layer, N);
            ggml_set_input(inp->t_res_ctx_5);
        }
        inp->t_gdn_bnd_0 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, 3, N);
        inp->t_gdn_bnd_1 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, H, 3, N);
        ggml_set_input(inp->t_gdn_bnd_0);
        ggml_set_input(inp->t_gdn_bnd_1);

        if (qsa_fa_mode < 2) {
            inp->t_qsa_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_tot_kv, B, 1, N);
            ggml_set_input(inp->t_qsa_mask);
        }
        if (qsa_fa_mode >= 1) {
            inp->t_qsa_mask_f16 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_tot_kv, B, 1, N);
            ggml_set_input(inp->t_qsa_mask_f16);
        }
        if (!no_bridge) {
            inp->t_qsp_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, qsp_nh);
            ggml_set_input(inp->t_qsp_alibi);
        }
        if (tail_steps > 1 && ds.tail_pfx_q != nullptr) {
            inp->t_tail_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, tail_nh);
            ggml_set_input(inp->t_tail_alibi);
        }
        if (qsa_n_kv > 0) {
            for (int li = 0; li < n_layer; ++li) {
                inp->t_qsa_cells[li] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, qsa_n_kv * N);
                ggml_set_input(inp->t_qsa_cells[li]);
            }
        }
        if (any_gdn_state) {
            inp->t_gdn_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 64 * N);
            ggml_set_input(inp->t_gdn_rows);
            if (!all_gdn_graph) {
                inp->t_has_gdn = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, N);
                ggml_set_input(inp->t_has_gdn);
            }
        }

        ggml_tensor * vp_1n  = inp->t_valid_prev;                            // [1, N]
        ggml_tensor * vp_11n = ggml_reshape_3d(ctx0, inp->t_valid_prev, 1, 1, N); // [1, 1, N]

        // --- 1. Batched Entry & 5-Layer Target Context Conditioning ---
        ggml_tensor * raw_e_a = use_host_embd
                ? inp->t_raw_e_a
                : ggml_get_rows(ctx0, tok_embd, inp->t_anc_tok); // [H, N]
        ggml_tensor * anc_rms = use_host_embd
                ? inp->t_anc_rms
                : ggml_reshape_3d(ctx0, ggml_sqrt(ctx0, ggml_clamp(ctx0,
                        ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, raw_e_a)), 1.0f / (float) H),
                        1.0e-6f, 1.0e30f)), 1, 1, N); // [1, 1, N]

        ggml_tensor * t_aux_v = ggml_cont(ctx0, ggml_view_3d(ctx0, inp->t_taps6, H, 5, N,
                inp->t_taps6->nb[1], inp->t_taps6->nb[2], 0)); // [H, 5, N]
        ggml_tensor * t_h_v   = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, inp->t_taps6, H, 1, N,
                inp->t_taps6->nb[1], inp->t_taps6->nb[2], 5 * inp->t_taps6->nb[1]), H, N); // [H, N]

        ggml_tensor * aux_norm = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, t_aux_v, eps), ds.aux_fusion_norm), vp_11n); // [H, 5, N]
        ggml_tensor * aux_cat  = ggml_reshape_2d(ctx0, aux_norm, 5 * H, N);
        ggml_tensor * aux_lat  = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.aux_fusion_down, aux_cat)); // [aux_rank, N]
        ggml_tensor * h_fused  = ggml_add(ctx0, t_h_v, ggml_mul_mat(ctx0, ds.aux_fusion_up, aux_lat)); // [H, N]

        // Slot-0 MTP delta
        ggml_tensor * mtp_e     = build_rms_norm_w(ctx0, raw_e_a, ds.mtp_slot0_enorm, eps);
        ggml_tensor * mtp_h     = ggml_mul(ctx0, build_rms_norm_w(ctx0, h_fused, ds.mtp_slot0_hnorm, eps), vp_1n);
        ggml_tensor * mtp_cat   = ggml_concat(ctx0, mtp_e, mtp_h, 0); // [2*H, N]
        ggml_tensor * mtp_delta = ggml_mul(ctx0,
                ggml_mul(ctx0, ggml_mul_mat(ctx0, ds.mtp_slot0_eh_proj, mtp_cat), ds.mtp_slot0_gate),
                vp_1n); // [H, N]

        // Slots 1..6 tail init delta
        ggml_tensor * si_e      = build_rms_norm_w(ctx0, raw_e_a, ds.slot_init_enorm, eps);
        ggml_tensor * si_h      = ggml_mul(ctx0, build_rms_norm_w(ctx0, h_fused, ds.slot_init_hnorm, eps), vp_1n);
        ggml_tensor * si_cat    = ggml_concat(ctx0, si_e, si_h, 0); // [2*H, N]
        ggml_tensor * si_lat    = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.slot_init_down, si_cat)); // [S_snd*rank, N]
        ggml_tensor * si_lat_3d = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, si_lat, hparams.dspine_ctx_slot_rank, S_snd, N), 0, 2, 1, 3)); // [rank, N, S_snd]
        ggml_tensor * tail_raw  = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_mul_mat(ctx0, ds.slot_init_up, si_lat_3d), 0, 2, 1, 3)); // [H, S_snd, N]
        ggml_tensor * tail_delta = ggml_mul(ctx0, tail_raw, vp_11n); // [H, S_snd, N]

        // 5-layer context conditioning deltas
        ggml_tensor * base_ctx  = ggml_reshape_3d(ctx0,
                ggml_mul_mat(ctx0, model.fc, ggml_reshape_2d(ctx0, inp->t_taps6, 6 * H, N)),
                H, 1, N); // [H, 1, N]
        ggml_tensor * res_ctx_5 = nullptr;
        if (use_host_res_ctx) {
            res_ctx_5 = inp->t_res_ctx_5; // [H, n_layer, N]
        } else {
            ggml_tensor * probs_5x6 = ggml_soft_max(ctx0, ds.layer_fusion_weights); // [6, n_layer]
            ggml_tensor * taps6_t   = ggml_cont(ctx0, ggml_transpose(ctx0, inp->t_taps6)); // [6, H, N]
            res_ctx_5 = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, probs_5x6, taps6_t))); // [H, n_layer, N]
        }
        ggml_tensor * ctx5_n = build_rms_norm_w(ctx0, ggml_add(ctx0, res_ctx_5, base_ctx), model.output_norm_enc, eps); // [H, n_layer, N]

        std::vector<ggml_tensor *> ctx_deltas(n_layer, nullptr);
        for (int li = 0; li < n_layer; ++li) {
            ggml_tensor * cn_i = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, ctx5_n, H, 1, N,
                    ctx5_n->nb[1], ctx5_n->nb[2], (size_t) li * ctx5_n->nb[1]), H, N); // [H, N]
            ggml_tensor * ci   = ggml_mul_mat(ctx0, model.layers[li].dspine.ctx_inject_proj, cn_i); // [H, N]
            ctx_deltas[li]     = ggml_reshape_3d(ctx0,
                    ggml_mul(ctx0, ggml_mul(ctx0, ci, model.layers[li].dspine.ctx_inject_gate), vp_1n),
                    H, 1, N); // [H, 1, N]
        }

        // Initial h [H, B * N] and hn = input_layernorm_0(h)
        ggml_tensor * h_slot0   = ggml_reshape_3d(ctx0, ggml_add(ctx0, raw_e_a, mtp_delta), H, 1, N); // [H, 1, N]
        ggml_tensor * h_slots16 = ggml_mul(ctx0, ggml_add(ctx0, tail_delta, ds.slot_init_embed), anc_rms); // [H, S_snd, N]
        ggml_tensor * h         = ggml_reshape_2d(ctx0,
                ggml_add(ctx0, ggml_concat(ctx0, h_slot0, h_slots16, 1), ctx_deltas[0]), H, M); // [H, B * N]
        ggml_tensor * hn        = build_rms_norm_w(ctx0, h, model.layers[0].attn_norm, eps);    // [H, B * N]

        const bool minimal_spine   = (!no_bridge && ds.bridge_cluster_toks == nullptr);
        ggml_tensor * lm_core    = nullptr;
        ggml_tensor * emb_core_t = nullptr;
        if (!no_bridge) {
            if (has_core_cache && st.t_lm_core != nullptr && (minimal_spine || st.t_emb_core_t != nullptr)) {
                lm_core    = st.t_lm_core;
                emb_core_t = st.t_emb_core_t;
            } else {
                lm_core = ggml_get_rows(ctx0, lm_head_full, ds.bridge_core_ids); // [H, core_k]
                if (!minimal_spine) {
                    ggml_tensor * emb_core = ggml_get_rows(ctx0, tok_embd, ds.bridge_core_ids);
                    emb_core_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_core));
                }
            }
        }

        // --- 2. Batched Five-Layer Backbone (QSA + CLSM GDN + Dense SwiGLU + QSP-Bridge) ---
        int32_t    minimal_hop_idx = 0;
        ggml_tensor * q_steer   = nullptr;
        ggml_tensor * u_spine   = nullptr;
        ggml_tensor * e_in_last = nullptr;

        ggml_tensor * s0_cached[2] = { nullptr, nullptr };
        auto get_gdn_state_batched = [&](int32_t target_lid) -> ggml_tensor * {
            const int gi = (target_lid == gdn_lid_0) ? 0 : 1;
            if (s0_cached[gi] != nullptr) {
                return s0_cached[gi];
            }
            ggml_tensor * s_out = nullptr;
            if (!any_gdn_state) {
                s_out = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, N), 0.0f);
            } else {
                ggml_tensor * s_all  = tgt_recr->s_l.at(target_lid);
                ggml_tensor * s_snap = ((size_t) target_lid < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[target_lid] : nullptr;
                GGML_ASSERT(s_all != nullptr && s_all->ne[0] == 128 * 128 * 32);
                GGML_ASSERT(inp->t_gdn_rows != nullptr);
                ggml_tensor * s_src  = (params.dspine_gdn_from_snap && s_snap != nullptr) ? s_snap : s_all;
                ggml_tensor * s_2d   = ggml_reshape_2d(ctx0, s_src, 8192, 64 * s_src->ne[1]);
                ggml_tensor * s_gath = ggml_get_rows(ctx0, s_2d, inp->t_gdn_rows); // F32 [8192, 64 * N]
                s_out = ggml_reshape_4d(ctx0, s_gath, 128, 128, 32, N);
                if (!all_gdn_graph && inp->t_has_gdn != nullptr) {
                    s_out = ggml_mul(ctx0, s_out, inp->t_has_gdn);
                }
            }
            s0_cached[gi] = s_out;
            return s_out;
        };

        for (int li = 0; li < n_layer; ++li) {
            const auto & layer = model.layers[li];
            const auto & dl    = layer.dspine;

            ggml_tensor * res_attn = h;
            ggml_tensor * ak       = ggml_mul_mat(ctx0, layer.dflash_attn_conv_proj, hn);
            ggml_tensor * hn_conv  = build_dspine_conv2_batched(*this, hn, ak, layer.dflash_attn_conv_base, 0, B, N);

            ggml_tensor * q_in  = q_steer ? ggml_add(ctx0, hn_conv, q_steer) : hn_conv;
            ggml_tensor * kv_in = q_steer ? ggml_add(ctx0, hn_conv, ggml_scale(ctx0, q_steer, 0.5f)) : hn_conv;

            const int32_t gmode = ds.gdn_modes[li];

            // 2A. Batched QSA Reader
            ggml_tensor * Q_full = ggml_mul_mat(ctx0, layer.wq, q_in); // [n_head * 2 * n_hd, M]
            ggml_tensor * K_lin  = ggml_mul_mat(ctx0, layer.wk, kv_in); // [n_head_kv * n_hd, M]
            ggml_tensor * V_lin  = ggml_mul_mat(ctx0, layer.wv, kv_in); // [n_head_kv * n_hd, M]

            // Hoist GDN hn_conv projections so shared-input fan-out matmuls coalesce into
            // contiguous MUL_MAT_NX groups (up to HTP_OP_MAX_OUTPUTS = 4) and keep
            // RMS_NORM_MUL + GLU_SIGMOID and GDN_GATE_PREP + SIGMOID(b_lin) adjacent.
            ggml_tensor * z_lin = nullptr;
            ggml_tensor * lat_h = nullptr;
            ggml_tensor * a_lin = nullptr;
            ggml_tensor * b_lin = nullptr;
            if (gmode > 0) {
                z_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_z, hn_conv); // [4096, M]
                if (dl.clsm_h_down != nullptr) {
                    lat_h = ggml_mul_mat(ctx0, dl.clsm_h_down, hn_conv); // [128, M]
                }
                if (gmode != 1) {
                    a_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_a, hn_conv); // [32, M]
                    b_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_b, hn_conv); // [32, M]
                }
            }

            ggml_build_forward_expand(gf, Q_full);
            ggml_build_forward_expand(gf, K_lin);
            ggml_build_forward_expand(gf, V_lin);
            if (z_lin != nullptr) {
                ggml_build_forward_expand(gf, z_lin);
            }
            if (lat_h != nullptr) {
                ggml_build_forward_expand(gf, lat_h);
            }
            if (a_lin != nullptr) {
                ggml_build_forward_expand(gf, a_lin);
            }
            if (b_lin != nullptr) {
                ggml_build_forward_expand(gf, b_lin);
            }

            ggml_tensor * Q_raw  = ggml_view_3d(ctx0, Q_full, n_hd, n_head, M,
                    ggml_element_size(Q_full) * n_hd * 2,
                    ggml_element_size(Q_full) * n_hd * 2 * n_head, 0);
            ggml_tensor * Q_gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Q_full, n_hd, n_head, M,
                    ggml_element_size(Q_full) * n_hd * 2,
                    ggml_element_size(Q_full) * n_hd * 2 * n_head,
                    ggml_element_size(Q_full) * n_hd), n_hd * n_head, M);

            ggml_tensor * Q = build_rms_norm_w(ctx0, Q_raw, layer.attn_q_norm, eps);
            Q = ggml_rope_ext(ctx0, Q, inp->t_pos, nullptr,
                    n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Q = ggml_mul(ctx0, Q, dl.qsa_q_scale); // [n_hd, n_head, M]

            ggml_tensor * K_blk = ggml_reshape_3d(ctx0, K_lin, n_hd, n_head_kv, M);
            K_blk = build_rms_norm_w(ctx0, K_blk, layer.attn_k_norm, eps);
            K_blk = ggml_rope_ext(ctx0, K_blk, inp->t_pos, nullptr,
                    n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            ggml_tensor * V_blk = ggml_reshape_3d(ctx0, V_lin, n_hd, n_head_kv, M);

            if (t_qsa_rot_k != nullptr) {
                Q     = llama_mul_mat_hadamard(ctx0, Q,     t_qsa_rot_k);
                K_blk = llama_mul_mat_hadamard(ctx0, K_blk, t_qsa_rot_k);
            }
            if (t_qsa_rot_v != nullptr) {
                V_blk = llama_mul_mat_hadamard(ctx0, V_blk, t_qsa_rot_v);
            }

            ggml_tensor * Q_4d     = ggml_reshape_4d(ctx0, Q,     n_hd, n_head,    B, N);
            ggml_tensor * K_blk_4d = ggml_reshape_4d(ctx0, K_blk, n_hd, n_head_kv, B, N);
            ggml_tensor * V_blk_4d = ggml_reshape_4d(ctx0, V_blk, n_hd, n_head_kv, B, N);

            ggml_tensor * K_pre = nullptr;
            ggml_tensor * V_pre = nullptr;
            if (qsa_n_kv > 0) {
                const int32_t tl = ds.qsa_target_layers[li];
                ggml_tensor * k_raw = tgt_kv->get_k_raw(tl);
                ggml_tensor * v_raw = tgt_kv->get_v_raw(tl);
                GGML_ASSERT(k_raw != nullptr && v_raw != nullptr);
                const int64_t kv_alloc   = (int64_t) tgt_kv->get_kv_alloc_size();
                const int64_t kv_streams = std::max<int64_t>(1, k_raw->ne[2]);
                const int64_t kv_tot     = kv_alloc * kv_streams;
                GGML_ASSERT(k_raw->ne[1] == kv_alloc && v_raw->ne[1] == kv_alloc);
                GGML_ASSERT(std::max<int64_t>(1, v_raw->ne[2]) == kv_streams);
                GGML_ASSERT(kv_streams == 1 || (size_t) k_raw->nb[2] == (size_t) k_raw->nb[1] * (size_t) kv_alloc);
                ggml_tensor * k_2d = ggml_view_2d(ctx0, k_raw, n_hd * n_head_kv, kv_tot, k_raw->nb[1], 0);
                K_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, k_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);

                if (!tgt_kv->get_v_trans()) {
                    GGML_ASSERT(kv_streams == 1 || (size_t) v_raw->nb[2] == (size_t) v_raw->nb[1] * (size_t) kv_alloc);
                    ggml_tensor * v_2d = ggml_view_2d(ctx0, v_raw, n_hd * n_head_kv, kv_tot, v_raw->nb[1], 0);
                    V_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);
                } else if (kv_streams == 1) {
                    ggml_tensor * v_3d = ggml_view_3d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc), 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_3d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_alloc);
                    V_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);
                } else {
                    ggml_tensor * v_4d = ggml_view_4d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd, kv_streams,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc),
                            v_raw->nb[2], 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_4d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_tot);
                    V_pre = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv, N);
                }
            }

            // Concat in F32 before any F16 cast so CUDA concat (F32-only) works natively for both QSA_FA=0 and QSA_FA=2.
            ggml_tensor * K_all = (qsa_n_kv > 0) ? ggml_concat(ctx0, K_pre, K_blk_4d, 2) : K_blk_4d; // [n_hd, n_head_kv, n_tot_kv, N]
            ggml_tensor * V_all = (qsa_n_kv > 0) ? ggml_concat(ctx0, V_pre, V_blk_4d, 2) : V_blk_4d;
            ggml_tensor * Q_p   = ggml_permute(ctx0, Q_4d,  0, 2, 1, 3); // [n_hd, B, n_head, N]
            ggml_tensor * K_p   = ggml_permute(ctx0, K_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv, N]
            ggml_tensor * V_p   = ggml_permute(ctx0, V_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv, N]

            const float   kq_scale  = 1.0f / std::sqrt((float) n_hd);
            ggml_tensor * O_flat    = nullptr;
            ggml_tensor * qsa_stats = nullptr;

            const bool use_qsa_fa = (qsa_fa_mode >= 1 && gmode == 0) || (qsa_fa_mode >= 2 && gmode > 0);
            if (use_qsa_fa) {
                ggml_tensor * K_f16 = ggml_cast(ctx0, K_p, GGML_TYPE_F16);
                ggml_tensor * V_f16 = ggml_cast(ctx0, V_p, GGML_TYPE_F16);

                if (gmode == 0 || dl.clsm_h_down == nullptr) {
                    ggml_tensor * O_fa = ggml_flash_attn_ext(ctx0, Q_p, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                    ggml_flash_attn_ext_add_sinks(O_fa, layer.attn_sinks);
                    O_flat = ggml_reshape_2d(ctx0, O_fa, n_hd * n_head, M);
                } else {
                    ggml_tensor * O_kv_fa = ggml_flash_attn_ext(ctx0, Q_p, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                    ggml_tensor * O_sk_fa = ggml_flash_attn_ext(ctx0, Q_p, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                    ggml_flash_attn_ext_add_sinks(O_sk_fa, layer.attn_sinks);

                    ggml_tensor * sq_kv      = ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_kv_fa)), 1.0e-12f, 1.0e30f);
                    ggml_tensor * sq_sk      = ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_sk_fa));
                    ggml_tensor * w_kv_t     = ggml_reshape_2d(ctx0,
                            ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_div(ctx0, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f),
                            n_head, M);
                    ggml_tensor * p_sink_t   = ggml_scale_bias(ctx0, w_kv_t, -1.0f, 1.0f);
                    ggml_tensor * lse_kv_t   = ggml_add(ctx0, ggml_sub(ctx0, ggml_log(ctx0, w_kv_t), ggml_log(ctx0, p_sink_t)), layer.attn_sinks);
                    ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, lse_kv_t, 0.1f));
                    qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0); // [2*n_head, M]
                    O_flat    = ggml_reshape_2d(ctx0, O_sk_fa, n_hd * n_head, M);
                }
            } else {
                ggml_tensor * V_t      = ggml_cont(ctx0, ggml_transpose(ctx0, V_p)); // [n_tot_kv, n_hd, n_head_kv, N]
                ggml_tensor * scores   = ggml_add(ctx0,
                        ggml_scale(ctx0, ggml_mul_mat(ctx0, K_p, Q_p), kq_scale),
                        inp->t_qsa_mask); // [n_tot_kv, B, n_head, N]
                ggml_tensor * probs_kv = ggml_soft_max(ctx0, scores); // [n_tot_kv, B, n_head, N]
                ggml_tensor * O_kv     = ggml_mul_mat(ctx0, V_t, probs_kv); // [n_hd, B, n_head, N]

                const int64_t bh      = B * n_head * N;
                ggml_tensor * sc_2d   = ggml_reshape_2d(ctx0, scores,   n_tot_kv, bh);
                ggml_tensor * pr_2d   = ggml_reshape_2d(ctx0, probs_kv, n_tot_kv, bh);
                ggml_tensor * arg_max = ggml_argmax(ctx0, sc_2d); // I32 [bh]
                ggml_tensor * idx_2d  = ggml_reshape_2d(ctx0, arg_max, 1, bh);

                ggml_tensor * sc_max = ggml_reshape_1d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, sc_2d, 1, n_tot_kv, bh), idx_2d), bh);
                ggml_tensor * p_max  = ggml_reshape_1d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, pr_2d, 1, n_tot_kv, bh), idx_2d), bh);
                ggml_tensor * lse_kv = ggml_reshape_3d(ctx0, ggml_sub(ctx0, sc_max, ggml_log(ctx0, p_max)), B, n_head, N); // [B, n_head, N]

                ggml_tensor * lse_minus_s = ggml_sub(ctx0, lse_kv, ggml_reshape_3d(ctx0, layer.attn_sinks, 1, n_head, 1)); // [B, n_head, N]
                ggml_tensor * w_kv        = ggml_sigmoid(ctx0, lse_minus_s);
                ggml_tensor * O_sink      = ggml_mul(ctx0, O_kv, ggml_reshape_4d(ctx0, w_kv, 1, B, n_head, N));

                if (gmode > 0 && dl.clsm_h_down != nullptr) {
                    ggml_tensor * p_sink     = ggml_sigmoid(ctx0, ggml_scale(ctx0, lse_minus_s, -1.0f)); // [B, n_head, N]
                    ggml_tensor * p_sink_t   = ggml_cont(ctx0, ggml_transpose(ctx0, p_sink));            // [n_head, B, N]
                    ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, lse_kv)), 0.1f)); // [n_head, B, N]
                    qsa_stats = ggml_reshape_2d(ctx0, ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0), 2 * n_head, M);
                }

                O_flat = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, O_sink, 0, 2, 1, 3)), n_hd * n_head, M);
            }

            if (t_qsa_rot_v != nullptr) {
                O_flat = llama_mul_mat_hadamard(ctx0, O_flat, t_qsa_rot_v);
            }

            ggml_tensor * ao_heads = ggml_mul(ctx0, O_flat, ggml_sigmoid(ctx0, Q_gate));
            ggml_tensor * ao       = ggml_mul_mat(ctx0, layer.wo, ao_heads); // [H, M]
            ao = ggml_add(ctx0, ao, ggml_mul_mat(ctx0, dl.qsa_oadapt_up,
                    ggml_silu(ctx0, ggml_mul_mat(ctx0, dl.qsa_oadapt_down, ao))));

            // 2B. Batched CLSM GDN Reader (L2 readonly, L3 & L4 inblock_wy) + CLSM Gate
            if (gmode > 0) {
                const int32_t g_lid = ds.gdn_target_layers[li];
                ggml_tensor * bnd_x = (g_lid == gdn_lid_0) ? inp->t_gdn_bnd_0 : inp->t_gdn_bnd_1; // [H, 3, N]
                ggml_tensor * s0    = get_gdn_state_batched(g_lid); // [128(K), 128(V), 32(H), N]

                ggml_tensor * q_in_cat = ggml_reshape_2d(ctx0,
                        ggml_concat(ctx0, bnd_x, ggml_reshape_3d(ctx0, q_in, H, B, N), 1),
                        H, (3 + B) * N);
                ggml_tensor * q_cat    = ggml_mul_mat(ctx0, dl.gdn_q_proj, q_in_cat); // [2048, (3 + B) * N]
                ggml_tensor * q_sx     = ggml_cont(ctx0, ggml_transpose(ctx0,
                        ggml_reshape_3d(ctx0, q_cat, 2048, 3 + B, N))); // [3 + B, 2048, N]
                ggml_tensor * q_conv   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, q_sx, dl.gdn_conv_q)); // [2048, B, N]

                ggml_tensor * z     = ggml_reshape_4d(ctx0, z_lin, 128, 32, B, N);
                ggml_tensor * gdn_o = nullptr;

                if (gmode == 1) {
                    ggml_tensor * q_l2   = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, N), eps); // [128, 16, B, N]
                    ggml_tensor * q_32   = ggml_repeat_4d(ctx0, q_l2, 128, 32, B, N);
                    ggml_tensor * q_perm = ggml_cont(ctx0, ggml_permute(ctx0, q_32, 0, 2, 1, 3)); // [128(K), B, 32(H), N]
                    ggml_tensor * o_perm = ggml_scale(ctx0, ggml_mul_mat(ctx0, s0, q_perm), 0.08838834764831845f); // [128(V), B, 32(H), N]
                    gdn_o = ggml_cont(ctx0, ggml_permute(ctx0, o_perm, 0, 2, 1, 3)); // [128, 32, B, N]
                } else {
                    ggml_tensor * kv_in_cat = (q_in == hn_conv)
                            ? q_in_cat
                            : ggml_reshape_2d(ctx0, ggml_concat(ctx0, bnd_x, ggml_reshape_3d(ctx0, hn_conv, H, B, N), 1), H, (3 + B) * N);
                    ggml_tensor * kv_cat    = ggml_mul_mat(ctx0, dl.gdn_kv_proj, kv_in_cat); // [6144, (3 + B) * N]
                    if (q_in == hn_conv) {
                        ggml_build_forward_expand(gf, q_cat);
                        ggml_build_forward_expand(gf, kv_cat);
                    }
                    ggml_tensor * kv_sx     = ggml_cont(ctx0, ggml_transpose(ctx0,
                            ggml_reshape_3d(ctx0, kv_cat, 6144, 3 + B, N))); // [3 + B, 6144, N]
                    ggml_tensor * kv_c      = ggml_silu(ctx0, ggml_ssm_conv(ctx0, kv_sx, dl.gdn_conv_kv)); // [6144, B, N]

                    const size_t nb1_kv = kv_c->nb[1];
                    const size_t nb2_kv = kv_c->nb[2];
                    ggml_tensor * k_4d  = ggml_view_4d(ctx0, kv_c, 128, 16, B, N,
                            128 * sizeof(float), nb1_kv, nb2_kv, 0);
                    ggml_tensor * v_4d  = ggml_view_4d(ctx0, kv_c, 128, 32, B, N,
                            128 * sizeof(float), nb1_kv, nb2_kv, 2048 * sizeof(float));

                    ggml_tensor * g_val = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, a_lin, dl.gdn_dt_bias)), dl.gdn_a); // [32, M]
                    ggml_tensor * g_4d  = ggml_reshape_4d(ctx0, g_val, 1, 32, B, N);
                    ggml_tensor * b_4d  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, b_lin), 1, 32, B, N);

                    ggml_build_forward_expand(gf, q_conv);
                    ggml_build_forward_expand(gf, kv_c);
                    ggml_build_forward_expand(gf, a_lin);
                    ggml_build_forward_expand(gf, b_lin);
                    ggml_build_forward_expand(gf, g_4d);
                    ggml_build_forward_expand(gf, b_4d);
                    ggml_build_forward_expand(gf, s0);

                    ggml_tensor * q_l2    = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, N), eps);
                    ggml_tensor * k_l2    = ggml_l2_norm(ctx0, k_4d, eps);
                    ggml_tensor * gdn_res = ggml_gated_delta_net(ctx0, q_l2, k_l2, v_4d, g_4d, b_4d, s0, /*K=*/1);
                    gdn_o = ggml_view_4d(ctx0, gdn_res, 128, 32, B, N,
                            128 * sizeof(float), 128 * 32 * sizeof(float), (size_t) (128 * 32 * B) * sizeof(float), 0);
                }

                ggml_tensor * o_gated = ggml_mul(ctx0, build_rms_norm_w(ctx0, gdn_o, dl.gdn_norm, eps), ggml_sigmoid(ctx0, z));
                ggml_tensor * go      = ggml_mul_mat(ctx0, dl.gdn_out_proj, ggml_reshape_2d(ctx0, o_gated, 4096, M)); // [H, M]

                if (dl.clsm_h_down != nullptr) {
                    ggml_tensor * lat_s  = ggml_add(ctx0, ggml_mul_mat(ctx0, dl.clsm_s_down, qsa_stats), dl.clsm_s_down_b);
                    ggml_tensor * lat_g  = ggml_silu(ctx0, ggml_add(ctx0, lat_h, lat_s));
                    ggml_tensor * dyn_g  = ggml_mul_mat(ctx0, dl.clsm_gate_up, lat_g);
                    ggml_tensor * gate_c = ggml_add(ctx0, ggml_scale(ctx0, ggml_tanh(ctx0, dyn_g), 0.5f), dl.clsm_base_scale);
                    ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, gate_c));
                } else {
                    ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, dl.clsm_base_scale));
                }
            }

            // 2C. Finish Attn Conv + Residual + Optional Pre-MLP Top-16 Minimal Spine Hop -> Post-Attn RMSNorm
            ggml_tensor * ao_fin = build_dspine_conv2_batched(*this, ao, ak, layer.dflash_attn_conv_base, 1, B, N);
            h                    = ggml_add(ctx0, res_attn, ao_fin);
            if (minimal_spine && dl.bridge_read_norm != nullptr) {
                const int32_t hop = minimal_hop_idx++;
                GGML_ASSERT(ds.bridge_read_res_scale != nullptr && hop < ds.bridge_read_res_scale->ne[0]);
                GGML_ASSERT(ds.bridge_raw_inv_temp   != nullptr && hop < ds.bridge_raw_inv_temp->ne[0]);
                GGML_ASSERT(ds.bridge_write_scale    != nullptr && hop < ds.bridge_write_scale->ne[0]);
                GGML_ASSERT(core_k > 0);
                const int32_t k_top_m = (int32_t) std::min<int64_t>(16, core_k);
                const int64_t M_snd = S_snd * N;

                ggml_tensor * h_3d  = ggml_reshape_3d(ctx0, h, H, B, N);
                ggml_tensor * h_snd = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, h_3d, H, S_snd, N,
                        h_3d->nb[1], h_3d->nb[2], 0), H, M_snd); // [H, 6 * N]
                ggml_tensor * hq_n  = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm,  eps); // [H, 6 * N]
                ggml_tensor * hn_7  = build_rms_norm_w(ctx0, h,     dl.bridge_state_norm, eps); // [H, 7 * N]

                ggml_tensor * v_act = ggml_swiglu_split(ctx0,
                        ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                        ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n)); // [trans_rank, 6 * N]
                ggml_tensor * r_sc  = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) hop * sizeof(float));
                ggml_tensor * h_q   = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc)); // [H, 6 * N]

                // Core-8192 Top-16 Sharp Soft-Token Readout (batched across all N sequences!)
                ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6 * N]
                ggml_tensor * top_loc     = ggml_top_k(ctx0, logits_core, k_top_m); // I32 [16, 6 * N]
                ggml_tensor * top_loc_1d  = ggml_reshape_1d(ctx0, top_loc, (int64_t) k_top_m * M_snd);

                ggml_tensor * top_logits  = ggml_reshape_2d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits_core, 1, core_k, M_snd), top_loc),
                        k_top_m, M_snd); // [16, 6 * N]

                ggml_tensor * raw_t  = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) hop * sizeof(float));
                ggml_tensor * beta_t = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f); // [1]
                ggml_tensor * p_top  = ggml_soft_max(ctx0, ggml_mul(ctx0, top_logits, beta_t)); // [16, 6 * N]

                ggml_tensor * core_2d   = ggml_reshape_2d(ctx0, ds.bridge_core_ids, 1, core_k);
                ggml_tensor * top_gid   = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, core_2d, top_loc_1d), (int64_t) k_top_m * M_snd);
                ggml_tensor * emb_top   = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, top_gid), H, k_top_m, M_snd);
                ggml_tensor * emb_top_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_top)); // [16, H, 6 * N]
                ggml_tensor * e_pred    = ggml_reshape_3d(ctx0,
                        ggml_mul_mat(ctx0, emb_top_t, ggml_reshape_3d(ctx0, p_top, k_top_m, 1, M_snd)), H, S_snd, N); // [H, 6, N]

                ggml_tensor * e_in_7 = ggml_reshape_2d(ctx0,
                        ggml_concat(ctx0, ggml_reshape_3d(ctx0, raw_e_a, H, 1, N), e_pred, 1), H, M); // [H, 7 * N]
                ggml_tensor * en_7   = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm, eps); // [H, 7 * N]

                // Batched 8-Head 7x7 Causal ALiBi Minimal Spine ([64, 7, 8, N])
                ggml_tensor * q_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_q, hn_7); // [512, 7 * N]
                ggml_tensor * k_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_k, en_7); // [512, 7 * N]
                ggml_tensor * v_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_v, en_7); // [512, 7 * N]

                ggml_tensor * qp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3); // [64, 7, 8, N]
                ggml_tensor * kp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, k_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, v_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_t  = ggml_cont(ctx0, ggml_transpose(ctx0, vp_4d)); // [7, 64, 8, N]

                ggml_tensor * sp_sc  = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_4d, qp_4d), 0.125f), inp->t_qsp_alibi);
                ggml_tensor * sp_pr  = ggml_soft_max(ctx0, sp_sc); // [7, 7, 8, N]
                ggml_tensor * agg_v  = ggml_reshape_2d(ctx0,
                        ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                        spine_dim, M); // [512, 7 * N]
                ggml_tensor * wp_out = ggml_mul_mat(ctx0, dl.bridge_write_proj, agg_v); // [H, 7 * N]

                ggml_tensor * h_sqm  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
                ggml_tensor * h_rms  = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f)); // [1, 7 * N]
                ggml_tensor * w_sc   = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) hop * sizeof(float));
                h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
            }
            hn = build_rms_norm_w(ctx0, h, layer.ffn_norm, eps);

            ggml_tensor * res_mlp = h;
            ggml_tensor * mk      = ggml_mul_mat(ctx0, layer.dflash_ffn_conv_proj, hn);
            ggml_tensor * mlp_in  = build_dspine_conv2_batched(*this, hn, mk, layer.dflash_ffn_conv_base, 0, B, N);

            ggml_tensor * mlp_act = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, layer.ffn_gate, mlp_in),
                    ggml_mul_mat(ctx0, layer.ffn_up, mlp_in));
            ggml_tensor * mo      = ggml_mul_mat(ctx0, layer.ffn_down, mlp_act);
            ggml_tensor * mo_fin  = build_dspine_conv2_batched(*this, mo, mk, layer.dflash_ffn_conv_base, 1, B, N);
            h                     = ggml_add(ctx0, res_mlp, mo_fin);

            const bool is_last        = (li == n_layer - 1);
            const bool has_bridge_hop = (!no_bridge) && (!minimal_spine) && (!is_last) && (li < (int) hparams.dspine_bridge_hops);

            if (has_bridge_hop) {
                // 2D. Batched Full Inter-Layer QSP-Bridge Hop
                const int64_t M_snd = S_snd * N;
                ggml_tensor * h_3d  = ggml_reshape_3d(ctx0, h, H, B, N);
                ggml_tensor * h_snd = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, h_3d, H, S_snd, N,
                        h_3d->nb[1], h_3d->nb[2], 0), H, M_snd); // [H, 6 * N]
                ggml_tensor * hq_n  = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);
                ggml_tensor * v_act = ggml_swiglu_split(ctx0,
                        ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                        ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n));
                ggml_tensor * r_sc  = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) li * sizeof(float));
                ggml_tensor * h_q   = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc));

                ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6 * N]
                ggml_tensor * c_logits    = ggml_mul_mat(ctx0, dl.bridge_router, h_q); // [1024, 6 * N]
                ggml_tensor * top_c       = ggml_top_k(ctx0, c_logits, (int) top_c_k); // I32 [2, 6 * N]
                ggml_tensor * top_c_1d    = ggml_reshape_1d(ctx0, top_c, top_c_k * M_snd);

                ggml_tensor * dyn_ids_raw = ggml_get_rows(ctx0, ds.bridge_cluster_toks, top_c_1d);
                ggml_tensor * dyn_ids_1d  = ggml_reshape_1d(ctx0, dyn_ids_raw, k_dyn * M_snd);
                ggml_tensor * dyn_msk     = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ds.bridge_cluster_mask, top_c_1d), k_dyn, M_snd);

                ggml_tensor * dyn_lm      = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, lm_head_full, dyn_ids_1d), H, k_dyn, M_snd);
                ggml_tensor * h_q_3d      = ggml_reshape_3d(ctx0, h_q, H, 1, M_snd);
                ggml_tensor * logits_dyn  = ggml_add(ctx0,
                        ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_lm, h_q_3d), k_dyn, M_snd),
                        dyn_msk); // [512, 6 * N]

                ggml_tensor * raw_t      = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) li * sizeof(float));
                ggml_tensor * beta_t     = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f);
                ggml_tensor * logits_all = ggml_mul(ctx0, ggml_concat(ctx0, logits_core, logits_dyn, 0), beta_t);
                ggml_tensor * p_all      = ggml_soft_max(ctx0, logits_all);

                ggml_tensor * p_core = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, core_k, M_snd, p_all->nb[1], 0));
                ggml_tensor * p_dyn  = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, k_dyn,  M_snd, p_all->nb[1], (size_t) core_k * sizeof(float)));

                ggml_tensor * e_core  = ggml_mul_mat(ctx0, emb_core_t, p_core); // [H, 6 * N]
                ggml_tensor * dyn_emb = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, dyn_ids_1d), H, k_dyn, M_snd);
                ggml_tensor * dyn_et  = ggml_cont(ctx0, ggml_transpose(ctx0, dyn_emb));
                ggml_tensor * e_dyn   = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_et, ggml_reshape_3d(ctx0, p_dyn, k_dyn, 1, M_snd)), H, M_snd);
                ggml_tensor * e_pred  = ggml_reshape_3d(ctx0, ggml_add(ctx0, e_core, e_dyn), H, S_snd, N); // [H, 6, N]

                ggml_tensor * e_in_7 = ggml_reshape_2d(ctx0,
                        ggml_concat(ctx0, ggml_reshape_3d(ctx0, raw_e_a, H, 1, N), e_pred, 1), H, M); // [H, 7 * N]
                e_in_last = e_in_7;

                ggml_tensor * en_7  = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm,   eps);
                ggml_tensor * hn_7  = build_rms_norm_w(ctx0, h,      dl.bridge_state_norm, eps);

                ggml_tensor * q_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_q,   hn_7);
                ggml_tensor * gq_p  = ggml_mul_mat(ctx0, ds.bridge_gate_q,  hn_7);
                ggml_tensor * ctx_r = ggml_mul_mat(ctx0, dl.bridge_ctx_mod, hn_7);

                ggml_tensor * k_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_k,   en_7);
                ggml_tensor * v_p   = ggml_mul_mat(ctx0, ds.bridge_pfx_v,   en_7);
                ggml_tensor * adj_v = ggml_mul_mat(ctx0, ds.bridge_adj_v,   en_7);
                ggml_tensor * ge_p  = ggml_mul_mat(ctx0, ds.bridge_gate_e,  en_7);
                ggml_tensor * e_lat = ggml_mul_mat(ctx0, dl.bridge_steer_e, en_7);

                ggml_tensor * qp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * kp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, k_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_4d = ggml_permute(ctx0, ggml_reshape_4d(ctx0, v_p, qsp_hd, qsp_nh, B, N), 0, 2, 1, 3);
                ggml_tensor * vp_t  = ggml_cont(ctx0, ggml_transpose(ctx0, vp_4d));

                ggml_tensor * sp_sc = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_4d, qp_4d), 0.125f), inp->t_qsp_alibi);
                ggml_tensor * sp_pr = ggml_soft_max(ctx0, sp_sc);
                ggml_tensor * agg_v = ggml_reshape_2d(ctx0,
                        ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                        spine_dim, M);

                ggml_tensor * g_bias = ggml_view_1d(ctx0, ds.bridge_gate_biases, spine_dim, (size_t) li * ds.bridge_gate_biases->nb[1]);
                ggml_tensor * gate_s = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gq_p, ge_p), g_bias));
                ggml_tensor * msg    = ggml_mul(ctx0, gate_s, ggml_add(ctx0, agg_v, adj_v));

                if (li > 0 && u_spine != nullptr) {
                    ggml_tensor * r_bias = ggml_view_1d(ctx0, ds.bridge_rec_biases, spine_dim, (size_t) (li - 1) * ds.bridge_rec_biases->nb[1]);
                    u_spine = ggml_add(ctx0, ggml_mul(ctx0, u_spine, ggml_sigmoid(ctx0, r_bias)), msg);
                } else {
                    u_spine = msg;
                }

                ggml_tensor * ctx_m  = ggml_tanh(ctx0, ctx_r);
                ggml_tensor * u_mod  = ggml_mul(ctx0, u_spine, ggml_scale_bias(ctx0, ctx_m, 1.0f, 1.0f));
                ggml_tensor * wp_out = ggml_mul_mat(ctx0, dl.bridge_write_proj, u_mod);

                ggml_tensor * h_sqm  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
                ggml_tensor * h_rms  = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f));
                ggml_tensor * w_sc   = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) li * sizeof(float));
                h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
                h = ggml_reshape_2d(ctx0, ggml_add(ctx0, ggml_reshape_3d(ctx0, h, H, B, N), ctx_deltas[li + 1]), H, M);
                hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);

                ggml_tensor * st_in = ggml_concat(ctx0, e_lat, u_spine, 0);
                ggml_tensor * st_sc = ggml_view_1d(ctx0, ds.bridge_steer_scale, 1, (size_t) li * sizeof(float));
                q_steer = ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_steer_out, st_in), st_sc);
            } else if (!is_last) {
                h  = ggml_reshape_2d(ctx0, ggml_add(ctx0, ggml_reshape_3d(ctx0, h, H, B, N), ctx_deltas[li + 1]), H, M);
                hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);
            } else {
                hn = build_rms_norm_w(ctx0, h, model.output_norm, eps);
            }
        }

        ggml_tensor * h_raw = hn; // [H, M]
        if (params.dspine_capture_debug) {
            ggml_set_output(h_raw);
            res->t_dspine_h_raw = h_raw;
            ggml_build_forward_expand(gf, h_raw);
        }

        // --- 3. Batched Pass-1 LM-Head (reads lm_head weights ONCE across all B * N slots!) ---
        ggml_tensor * p1_logits = ggml_mul_mat(ctx0, lm_head_p1, h_raw); // [V_head, M]
        if (params.dspine_capture_debug) {
            ggml_set_output(p1_logits);
            res->t_dspine_p1_logits = p1_logits;
            ggml_build_forward_expand(gf, p1_logits);
        }

        if (tail_steps == 0) {
            if (use_selector || use_minitail) {
                if (use_selector) {
                    // Hoist sel_gate adjacent to p1_logits (shared input h_raw) BEFORE TOP_K + GET_ROWS
                    // so HTP fuses {lm_head_p1, dflash_selector_hidden} into a 2-weight MUL_MAT_NX.
                    ggml_build_forward_expand(gf, p1_logits);
                    ggml_tensor * sel_gate = ggml_mul_mat(ctx0, model.dflash_selector_hidden, h_raw); // F32 [rank, M]
                    ggml_set_output(sel_gate);
                    res->t_dspine_sel_gate = sel_gate;
                    ggml_build_forward_expand(gf, sel_gate);
                }

                const int64_t raw_top_k = params.dspine_sel_topk > 0
                        ? (int64_t) params.dspine_sel_topk
                        : (use_minitail
                                ? (int64_t) (hparams.dspine_minitail_top_k > 0 ? hparams.dspine_minitail_top_k : 32)
                                : (int64_t) hparams.dflash_selector_top_k);
                const int64_t top_k = std::clamp<int64_t>(raw_top_k > 0 ? raw_top_k : (use_minitail ? 32 : 16), 1, p1_logits->ne[0]);
                ggml_tensor * sel_cand    = ggml_top_k(ctx0, p1_logits, (int) top_k); // I32 [top_k, M]
                ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, p1_logits, 1, p1_logits->ne[0], M);
                ggml_tensor * sel_unary   = ggml_get_rows(ctx0, logits_rows, sel_cand); // F32 [1, top_k, M]

                ggml_set_output(sel_cand);
                ggml_set_output(sel_unary);
                res->t_dspine_sel_cand  = sel_cand;
                res->t_dspine_sel_unary = sel_unary;
                ggml_build_forward_expand(gf, sel_cand);
                ggml_build_forward_expand(gf, sel_unary);

                if (use_minitail && res->t_dspine_h_raw == nullptr) {
                    ggml_set_output(h_raw);
                    res->t_dspine_h_raw = h_raw;
                    ggml_build_forward_expand(gf, h_raw);
                }
                res->add_input(std::move(inp));
                return;
            }

            ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [M]
            ggml_tensor * p1_out = p1_argmax_local;
            if (sl_ids != nullptr && !dspine_host_table_readable(sl_ids)) {
                ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0]);
                p1_out = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), M);
            }
            ggml_set_output(p1_out);
            res->t_dspine_tokens = p1_out;
            ggml_build_forward_expand(gf, p1_out);
            res->add_input(std::move(inp));
            return;
        }

        // --- 4. Batched CausalTailCorrector Walk (0..tail_steps-1 across all N sequences) ---
        // Emits per-step I32 [N] outputs in res->t_dspine_tail_tokens instead of I32 ggml_concat,
        // avoiding CPU fallback splits on CUDA!
        ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [M]
        ggml_tensor * p1_argmax = p1_argmax_local;
        ggml_tensor * sl_2d = (sl_ids != nullptr)
                ? ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0])
                : nullptr;
        if (sl_2d != nullptr) {
            p1_argmax = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), M);
        }

        const int64_t k_eff = std::min<int64_t>(k_cand, p1_logits->ne[0]);
        ggml_tensor * p1_cand_local = ggml_top_k(ctx0, p1_logits, (int) k_eff); // I32 [k_eff, M]

        auto tensor_supports_get_rows = [](ggml_tensor * w) -> bool {
            if (w == nullptr || w->buffer == nullptr) {
                return w != nullptr;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
            ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            if (dev == nullptr) {
                return true;
            }
            ggml_tensor dummy_idx = {};
            dummy_idx.type  = GGML_TYPE_I32;
            dummy_idx.ne[0] = 1; dummy_idx.ne[1] = 1; dummy_idx.ne[2] = 1; dummy_idx.ne[3] = 1;
            dummy_idx.nb[0] = sizeof(int32_t); dummy_idx.nb[1] = sizeof(int32_t);
            dummy_idx.nb[2] = sizeof(int32_t); dummy_idx.nb[3] = sizeof(int32_t);

            ggml_tensor dummy_op = {};
            dummy_op.op     = GGML_OP_GET_ROWS;
            dummy_op.type   = GGML_TYPE_F32;
            dummy_op.ne[0]  = w->ne[0]; dummy_op.ne[1] = 1; dummy_op.ne[2] = 1; dummy_op.ne[3] = 1;
            dummy_op.nb[0]  = sizeof(float);
            dummy_op.nb[1]  = (size_t) w->ne[0] * sizeof(float);
            dummy_op.nb[2]  = dummy_op.nb[1];
            dummy_op.nb[3]  = dummy_op.nb[1];
            dummy_op.src[0] = w;
            dummy_op.src[1] = &dummy_idx;
            return ggml_backend_dev_supports_op(dev, &dummy_op);
        };

        const bool use_p1_for_tail = (sl_2d != nullptr) && tensor_supports_get_rows(lm_head_p1);
        ggml_tensor * p1_cand_global = nullptr;
        if (sl_2d != nullptr && !use_p1_for_tail) {
            p1_cand_global = ggml_reshape_2d(ctx0,
                    ggml_get_rows(ctx0, sl_2d, ggml_reshape_1d(ctx0, p1_cand_local, k_eff * M)),
                    k_eff, M);
        }

        const bool use_innov    = (u_spine != nullptr && e_in_last != nullptr);
        const bool tail_has_lm  = (ds.tail_lm_norm != nullptr);
        const bool tail_has_pfx = (ds.tail_pfx_q   != nullptr);

        ggml_tensor * h_raw_3d      = ggml_reshape_3d(ctx0, h_raw, H, B, N);
        ggml_tensor * e_in_last_3d  = use_innov ? ggml_reshape_3d(ctx0, e_in_last, H, B, N) : nullptr;
        ggml_tensor * u_spine_3d    = use_innov ? ggml_reshape_3d(ctx0, u_spine, spine_dim, B, N) : nullptr;
        ggml_tensor * cand_src      = use_p1_for_tail ? lm_head_p1 : lm_head_full;
        ggml_tensor * cand_pool_3d  = ggml_reshape_3d(ctx0,
                (sl_2d != nullptr && !use_p1_for_tail) ? p1_cand_global : p1_cand_local,
                k_eff, B, N);

        ggml_tensor * cur_tok   = inp->t_anc_tok; // I32 [N]
        ggml_tensor * cur_local = nullptr;        // I32 [N]
        ggml_tensor * w_anc     = tail_has_lm ? ggml_get_rows(ctx0, lm_head_full, inp->t_anc_tok) : nullptr; // [H, N]
        ggml_tensor * k_hist    = nullptr;        // [tail_hd, s+1, tail_nh, N]
        ggml_tensor * v_hist    = nullptr;        // [tail_hd, s+1, tail_nh, N]

        res->t_dspine_tail_tokens.clear();
        res->t_dspine_tail_tokens.reserve((size_t) tail_steps);

        for (int32_t s = 0; s < tail_steps; ++s) {
            ggml_tensor * hs = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, h_raw_3d, H, 1, N,
                    h_raw_3d->nb[1], h_raw_3d->nb[2], (size_t) s * h_raw_3d->nb[1]), H, N); // [H, N]
            ggml_tensor * e  = (s == 0) ? raw_e_a : ggml_get_rows(ctx0, tok_embd, cur_tok); // [H, N]

            ggml_tensor * h_base = hs;
            if (use_innov) {
                ggml_tensor * eh     = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, e_in_last_3d, H, 1, N,
                        e_in_last_3d->nb[1], e_in_last_3d->nb[2], (size_t) s * e_in_last_3d->nb[1]), H, N);
                ggml_tensor * us     = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, u_spine_3d, spine_dim, 1, N,
                        u_spine_3d->nb[1], u_spine_3d->nb[2], (size_t) s * u_spine_3d->nb[1]), spine_dim, N);
                ggml_tensor * diff_n = build_rms_norm_w(ctx0, ggml_sub(ctx0, e, eh), ds.bridge_innov_norm, eps);
                ggml_tensor * us_n   = build_rms_norm_w(ctx0, us,                    ds.bridge_spine_norm, eps);
                ggml_tensor * in_lat = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.bridge_innov_down, ggml_concat(ctx0, diff_n, us_n, 0)));
                h_base = ggml_add(ctx0, hs, ggml_mul_mat(ctx0, ds.bridge_innov_up, in_lat));
            }

            ggml_tensor * hn_s = build_rms_norm_w(ctx0, h_base, ds.tail_h_norm,     eps);
            ggml_tensor * en_s = build_rms_norm_w(ctx0, e,      ds.tail_embed_norm, eps);
            ggml_tensor * tcat = nullptr;
            if (tail_has_lm) {
                ggml_tensor * w = (s == 0) ? w_anc
                        : (use_p1_for_tail ? ggml_get_rows(ctx0, lm_head_p1, cur_local)
                                           : ggml_get_rows(ctx0, lm_head_full, cur_tok));
                ggml_tensor * wn_s = build_rms_norm_w(ctx0, w, ds.tail_lm_norm, eps);
                tcat = ggml_concat(ctx0, ggml_concat(ctx0, hn_s, en_s, 0), wn_s, 0); // [3*H, N]
            } else {
                tcat = ggml_concat(ctx0, hn_s, en_s, 0); // [2*H, N]
            }

            ggml_tensor * sw_act = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, ds.tail_gate_proj, tcat),
                    ggml_mul_mat(ctx0, ds.tail_up_proj, tcat));
            ggml_tensor * sw_del = ggml_mul_mat(ctx0, ds.tail_down_proj, sw_act); // [H, N]

            ggml_tensor * m_s   = ggml_add(ctx0, h_base, sw_del); // [H, N]
            ggml_tensor * fin_h = m_s;
            if (tail_has_pfx) {
                ggml_tensor * mn_s = build_rms_norm_w(ctx0, m_s, ds.tail_pfx_norm, eps); // [H, N]
                ggml_tensor * qt   = ggml_cont(ctx0, ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_q, mn_s), tail_hd, tail_nh, 1, N), 0, 2, 1, 3)); // [tail_hd, 1, tail_nh, N]
                ggml_tensor * kt   = ggml_cont(ctx0, ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_k, mn_s), tail_hd, tail_nh, 1, N), 0, 2, 1, 3));
                ggml_tensor * vt   = ggml_cont(ctx0, ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_v, mn_s), tail_hd, tail_nh, 1, N), 0, 2, 1, 3));

                k_hist = k_hist ? ggml_concat(ctx0, k_hist, kt, 1) : kt;
                v_hist = v_hist ? ggml_concat(ctx0, v_hist, vt, 1) : vt;

                ggml_tensor * ao_t = nullptr;
                if (s == 0) {
                    ao_t = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, vt, 0, 2, 1, 3)), H, N);
                } else {
                    const float t_scale = 1.0f / std::sqrt((float) tail_hd);
                    ggml_tensor * sc_t  = ggml_scale(ctx0, ggml_mul_mat(ctx0, k_hist, qt), t_scale); // [s+1, 1, tail_nh, N]
                    ggml_tensor * ab_s  = ggml_cont(ctx0, ggml_view_3d(ctx0, inp->t_tail_alibi, s + 1, 1, tail_nh,
                            inp->t_tail_alibi->nb[1], inp->t_tail_alibi->nb[2], (size_t) s * inp->t_tail_alibi->nb[1]));
                    ggml_tensor * p_t   = ggml_soft_max(ctx0, ggml_add(ctx0, sc_t, ab_s)); // [s+1, 1, tail_nh, N]
                    ggml_tensor * vh_t  = ggml_cont(ctx0, ggml_transpose(ctx0, v_hist));   // [s+1, tail_hd, tail_nh, N]
                    ao_t = ggml_reshape_2d(ctx0,
                            ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vh_t, p_t), 0, 2, 1, 3)), H, N);
                }
                ggml_tensor * pfx_del = ggml_mul_mat(ctx0, ds.tail_pfx_o, ao_t);
                fin_h                 = ggml_add(ctx0, m_s, pfx_del);
            }

            ggml_tensor * cids_s  = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, cand_pool_3d, k_eff, 1, N,
                    cand_pool_3d->nb[1], cand_pool_3d->nb[2], (size_t) s * cand_pool_3d->nb[1]), k_eff, N); // I32 [k_eff, N]
            ggml_tensor * cids_1d = ggml_reshape_1d(ctx0, cids_s, k_eff * N);
            ggml_tensor * cand_w  = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, cand_src, cids_1d), H, k_eff, N); // [H, k_eff, N]
            ggml_tensor * cand_sc = ggml_reshape_2d(ctx0,
                    ggml_mul_mat(ctx0, cand_w, ggml_reshape_3d(ctx0, fin_h, H, 1, N)), k_eff, N); // [k_eff, N]
            ggml_tensor * best_i  = ggml_argmax(ctx0, cand_sc); // I32 [N]
            ggml_tensor * best_p  = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cids_s, 1, k_eff, N), ggml_reshape_2d(ctx0, best_i, 1, N)),
                    N); // I32 [N]
            ggml_tensor * best_t  = use_p1_for_tail
                    ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, best_p), N)
                    : best_p; // I32 [N]

            cur_local = use_p1_for_tail ? best_p : nullptr;
            cur_tok   = best_t;
            ggml_set_output(best_t);
            res->t_dspine_tail_tokens.push_back(best_t);
            ggml_build_forward_expand(gf, best_t);
        }

        if (tail_steps < (int32_t) B) {
            ggml_set_output(p1_argmax);
            res->t_dspine_tokens = p1_argmax;
            ggml_build_forward_expand(gf, p1_argmax);
        }

        res->add_input(std::move(inp));
        return;
    }

    const bool valid_prev_graph = params.dspine_valid_prev;
    const bool use_host_res_ctx = st.layer_fusion_probs_loaded &&
                                  st.layer_fusion_probs_host.size() == (size_t) (6 * n_layer);

    const int32_t gdn_lid_0 = resolve_dspine_gdn_lid0(ds.gdn_target_layers);
    const ggml_tensor * s0_ref = (!use_ext && has_gdn && tgt_recr != nullptr &&
                                  (size_t) gdn_lid_0 < tgt_recr->s_l.size())
            ? tgt_recr->s_l[gdn_lid_0]
            : nullptr;
    const bool htp_gdn_direct = !use_ext && has_gdn && tgt_recr != nullptr && s0_ref != nullptr &&
                                dspine_same_htp_dev(model.layers[0].wq, s0_ref);

    const bool    use_qsa_rot_k  = !use_ext && qsa_n_kv > 0 && params.dspine_qsa_rot_k_n > 0;
    const bool    use_qsa_rot_v  = !use_ext && qsa_n_kv > 0 && params.dspine_qsa_rot_v_n > 0;
    ggml_tensor * t_qsa_rot_k    = use_qsa_rot_k ? st.t_qsa_rot_k : nullptr;
    ggml_tensor * t_qsa_rot_v    = use_qsa_rot_v ? st.t_qsa_rot_v : nullptr;
    if (use_qsa_rot_k) {
        GGML_ASSERT(t_qsa_rot_k != nullptr && t_qsa_rot_k->ne[0] == params.dspine_qsa_rot_k_n);
    }
    if (use_qsa_rot_v) {
        GGML_ASSERT(t_qsa_rot_v != nullptr && t_qsa_rot_v->ne[0] == params.dspine_qsa_rot_v_n);
    }

    // --- 0. Graph Inputs ---
    auto inp = std::make_unique<llm_graph_input_dspine>(
            &st, n_layer, H, B, qsa_n_kv, qsp_nh, tail_nh, use_ext, has_gdn, use_host_embd, valid_prev_graph,
            params.dspine_qsa_rot_k_n, params.dspine_qsa_rot_v_n,
            params.dspine_tgt_kv_gen, params.dspine_tgt_recr_gen, params.dspine_tgt_kv_alloc,
            params.dspine_tgt_kv_n_stream);

    if (use_host_embd) {
        inp->t_raw_e_a = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 1);
        ggml_set_input(inp->t_raw_e_a);
        if (S_snd > 0) {
            inp->t_anc_rms = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
            ggml_set_input(inp->t_anc_rms);
        }
    } else {
        inp->t_anc_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->t_anc_tok);
    }
    inp->t_pos        = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    if (!valid_prev_graph) {
        inp->t_valid_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
        ggml_set_input(inp->t_valid_prev);
    }
    inp->t_taps6 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 6);
    ggml_set_input(inp->t_taps6);
    if (use_host_res_ctx) {
        inp->t_res_ctx_5 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, n_layer);
        ggml_set_input(inp->t_res_ctx_5);
    }
    inp->t_gdn_bnd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, H, 6);
    if (qsa_fa_mode < 2) {
        inp->t_qsa_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tot_kv, B);
        ggml_set_input(inp->t_qsa_mask);
    }
    if (qsa_fa_mode >= 1) {
        inp->t_qsa_mask_f16 = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_tot_kv, B);
        ggml_set_input(inp->t_qsa_mask_f16);
    }
    ggml_set_input(inp->t_pos);
    ggml_set_input(inp->t_gdn_bnd);

    if (!no_bridge) {
        inp->t_qsp_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, qsp_nh);
        ggml_set_input(inp->t_qsp_alibi);
    }
    if (tail_steps > 1 && ds.tail_pfx_q != nullptr) {
        inp->t_tail_alibi = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, B, B, tail_nh);
        ggml_set_input(inp->t_tail_alibi);
    }

    if (use_ext) {
        if (qsa_n_kv > 0) {
            for (int li = 0; li < n_layer; ++li) {
                inp->t_qsa_k_ext[li] = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_hd, n_head_kv, qsa_n_kv);
                inp->t_qsa_v_ext[li] = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_hd, n_head_kv, qsa_n_kv);
                ggml_set_input(inp->t_qsa_k_ext[li]);
                ggml_set_input(inp->t_qsa_v_ext[li]);
            }
        }
        if (has_gdn) {
            for (int gi = 0; gi < 2; ++gi) {
                inp->t_gdn_s_ext[gi] = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, 1);
                ggml_set_input(inp->t_gdn_s_ext[gi]);
            }
        }
    } else if (qsa_n_kv > 0) {
        for (int li = 0; li < n_layer; ++li) {
            inp->t_qsa_cells[li] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, qsa_n_kv);
            ggml_set_input(inp->t_qsa_cells[li]);
        }
    }
    if (htp_gdn_direct) {
        inp->t_gdn_slot = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->t_gdn_slot);
    } else if (!use_ext && has_gdn && tgt_recr != nullptr) {
        if (params.dspine_gdn_from_snap || (s0_ref != nullptr && s0_ref->ne[1] > 1)) {
            inp->t_gdn_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 64);
            ggml_set_input(inp->t_gdn_rows);
        }
    }

    auto maybe_mask_vp = [&](ggml_tensor * x) -> ggml_tensor * {
        return valid_prev_graph ? x : ggml_mul(ctx0, x, inp->t_valid_prev);
    };

    // --- 1. Entry & 5-Layer Target Context Conditioning ---
    ggml_tensor * raw_e_a = use_host_embd
            ? inp->t_raw_e_a
            : ggml_get_rows(ctx0, tok_embd, inp->t_anc_tok); // [H, 1]
    ggml_tensor * anc_rms = nullptr;
    if (S_snd > 0) {
        anc_rms = use_host_embd
                ? inp->t_anc_rms
                : ggml_sqrt(ctx0, ggml_clamp(ctx0,
                        ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, raw_e_a)), 1.0f / (float) H),
                        1.0e-6f, 1.0e30f)); // [1]
    }

    ggml_tensor * t_aux_v = ggml_view_2d(ctx0, inp->t_taps6, H, 5, (size_t) H * sizeof(float), 0);
    ggml_tensor * t_h_v   = ggml_view_2d(ctx0, inp->t_taps6, H, 1, (size_t) H * sizeof(float), (size_t) (5 * H) * sizeof(float));

    // Aux 5-tap RMSNorm + SiLU bottleneck -> h_fused
    ggml_tensor * aux_norm = maybe_mask_vp(ggml_mul(ctx0, ggml_rms_norm(ctx0, t_aux_v, eps), ds.aux_fusion_norm)); // [H, 5]
    ggml_tensor * aux_cat  = ggml_reshape_2d(ctx0, aux_norm, 5 * H, 1);
    ggml_tensor * aux_lat  = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.aux_fusion_down, aux_cat)); // [512, 1]
    ggml_tensor * h_fused  = ggml_add(ctx0, t_h_v, ggml_mul_mat(ctx0, ds.aux_fusion_up, aux_lat)); // [H, 1]

    // Slot-0 MTP delta
    ggml_tensor * mtp_e     = build_rms_norm_w(ctx0, raw_e_a, ds.mtp_slot0_enorm, eps);
    ggml_tensor * mtp_h     = maybe_mask_vp(build_rms_norm_w(ctx0, h_fused, ds.mtp_slot0_hnorm, eps));
    ggml_tensor * mtp_cat   = ggml_concat(ctx0, mtp_e, mtp_h, 0); // [2*H, 1]
    ggml_tensor * mtp_delta = maybe_mask_vp(
            ggml_mul(ctx0, ggml_mul_mat(ctx0, ds.mtp_slot0_eh_proj, mtp_cat), ds.mtp_slot0_gate)); // [H, 1]

    // 5-layer context conditioning deltas
    // t_taps6 is already zeroed on host when !valid_prev.
    ggml_tensor * base_ctx  = ggml_mul_mat(ctx0, model.fc, ggml_reshape_2d(ctx0, inp->t_taps6, 6 * H, 1)); // [H, 1]
    ggml_tensor * res_ctx_5 = nullptr;
    if (use_host_res_ctx) {
        res_ctx_5 = inp->t_res_ctx_5; // [H, n_layer]
    } else {
        ggml_tensor * probs_5x6 = ggml_soft_max(ctx0, ds.layer_fusion_weights); // [6, 5]
        ggml_tensor * taps6_t   = ggml_cont(ctx0, ggml_transpose(ctx0, inp->t_taps6)); // [6, H]
        res_ctx_5 = ggml_mul_mat(ctx0, taps6_t, probs_5x6); // [H, 5]
    }
    ggml_tensor * ctx5_n    = build_rms_norm_w(ctx0, ggml_add(ctx0, res_ctx_5, base_ctx), model.output_norm_enc, eps); // [H, 5]

    std::vector<ggml_tensor *> ctx_deltas(n_layer, nullptr);
    for (int li = 0; li < n_layer; ++li) {
        ggml_tensor * cn_i = ggml_view_2d(ctx0, ctx5_n, H, 1, ctx5_n->nb[1], (size_t) li * ctx5_n->nb[1]);
        ggml_tensor * ci   = ggml_mul_mat(ctx0, model.layers[li].dspine.ctx_inject_proj, cn_i);
        ctx_deltas[li]     = maybe_mask_vp(ggml_mul(ctx0, ci, model.layers[li].dspine.ctx_inject_gate));
    }

    // Initial h [H, B] and hn = input_layernorm_0(h)
    ggml_tensor * h_slot0   = ggml_add(ctx0, raw_e_a, mtp_delta); // [H, 1]
    ggml_tensor * h_init    = h_slot0;
    if (S_snd > 0) {
        // Slots 1..S_snd_full tail init delta (sliced to S_snd when B < B_full)
        ggml_tensor * si_e       = build_rms_norm_w(ctx0, raw_e_a, ds.slot_init_enorm, eps);
        ggml_tensor * si_h       = maybe_mask_vp(build_rms_norm_w(ctx0, h_fused, ds.slot_init_hnorm, eps));
        ggml_tensor * si_cat     = ggml_concat(ctx0, si_e, si_h, 0); // [2*H, 1]
        ggml_tensor * si_lat     = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.slot_init_down, si_cat)); // [S_snd_full*512, 1]
        ggml_tensor * si_lat_3d  = ggml_reshape_3d(ctx0, si_lat, hparams.dspine_ctx_slot_rank, 1, S_snd_full);
        ggml_tensor * tail_delta = maybe_mask_vp(ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, ds.slot_init_up, si_lat_3d), H, S_snd_full)); // [H, S_snd_full]
        ggml_tensor * h_slots16  = ggml_mul(ctx0, ggml_add(ctx0, ds.slot_init_embed, tail_delta), anc_rms); // [H, S_snd_full]
        if (S_snd < S_snd_full) {
            h_slots16 = ggml_view_2d(ctx0, h_slots16, H, S_snd, h_slots16->nb[1], 0);
        }
        h_init = ggml_concat(ctx0, h_slot0, h_slots16, 1); // [H, B]
    }
    ggml_tensor * h         = ggml_add(ctx0, h_init, ctx_deltas[0]); // [H, B]
    ggml_tensor * hn        = build_rms_norm_w(ctx0, h, model.layers[0].attn_norm, eps); // [H, B]

    // Use persistent pre-materialized QSP-Bridge core tables when cached (zero per-step gather/transpose),
    // falling back to per-step get_rows only when caching is explicitly disabled.
    const bool minimal_spine   = (!no_bridge && ds.bridge_cluster_toks == nullptr);
    ggml_tensor * lm_core    = nullptr;
    ggml_tensor * emb_core_t = nullptr;
    if (!no_bridge) {
        if (has_core_cache && st.t_lm_core != nullptr && (minimal_spine || st.t_emb_core_t != nullptr)) {
            lm_core    = st.t_lm_core;
            emb_core_t = st.t_emb_core_t;
        } else {
            lm_core = ggml_get_rows(ctx0, lm_head_full, ds.bridge_core_ids); // [H, 8192]
            if (!minimal_spine) {
                ggml_tensor * emb_core = ggml_get_rows(ctx0, tok_embd, ds.bridge_core_ids); // [H, 8192]
                emb_core_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_core)); // [8192, H]
            }
        }
    }

    // --- 2. Five-Layer Backbone (QSA + CLSM GDN + Dense SwiGLU + QSP-Bridge) ---
    int32_t    minimal_hop_idx = 0;
    ggml_tensor * q_steer   = nullptr;
    ggml_tensor * u_spine   = nullptr;
    ggml_tensor * e_in_last = nullptr;

    ggml_tensor * s0_cached[2] = { nullptr, nullptr };
    auto get_gdn_state = [&](int32_t target_lid) -> ggml_tensor * {
        const int gi = (target_lid == gdn_lid_0) ? 0 : 1;
        if (s0_cached[gi] != nullptr) {
            return s0_cached[gi];
        }
        ggml_tensor * s_out = nullptr;
        if (use_ext) {
            if (!has_gdn || inp->t_gdn_s_ext[gi] == nullptr) {
                s_out = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, 1), 0.0f);
            } else {
                s_out = inp->t_gdn_s_ext[gi];
            }
        } else if (!has_gdn || tgt_recr == nullptr) {
            s_out = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 128, 128, 32, 1), 0.0f);
        } else {
            ggml_tensor * s_all  = tgt_recr->s_l.at(target_lid);
            ggml_tensor * s_snap = ((size_t) target_lid < tgt_recr->s_snap_l.size()) ? tgt_recr->s_snap_l[target_lid] : nullptr;
            GGML_ASSERT(s_all != nullptr);
            const int64_t s_elems = 128 * 128 * 32;
            GGML_ASSERT(s_all->ne[0] == s_elems);
            if (params.dspine_gdn_from_snap && s_snap != nullptr) {
                // FP16 rollback snapshot planes (rows 0..n_rs_seq-1 correspond to gdn_cell 1..n_rs_seq):
                // 64x8192 chunked GET_ROWS upcasts F16 -> F32 natively across all HVX threads without rebuilding.
                GGML_ASSERT(inp->t_gdn_rows != nullptr);
                ggml_tensor * s_2d   = ggml_reshape_2d(ctx0, s_snap, 8192, 64 * s_snap->ne[1]);
                ggml_tensor * s_gath = ggml_get_rows(ctx0, s_2d, inp->t_gdn_rows); // F32 [8192, 64]
                s_out = ggml_reshape_4d(ctx0, s_gath, 128, 128, 32, 1);
            } else if (s_all->ne[1] == 1) {
                s_out = ggml_reshape_4d(ctx0, s_all, 128, 128, 32, 1);
            } else {
                GGML_ASSERT(inp->t_gdn_rows != nullptr);
                ggml_tensor * s_2d   = ggml_reshape_2d(ctx0, s_all, 8192, 64 * s_all->ne[1]);
                ggml_tensor * s_gath = ggml_get_rows(ctx0, s_2d, inp->t_gdn_rows); // F32 [8192, 64]
                s_out = ggml_reshape_4d(ctx0, s_gath, 128, 128, 32, 1);
            }
        }
        s0_cached[gi] = s_out;
        return s_out;
    };

    for (int li = 0; li < n_layer; ++li) {
        const auto & layer = model.layers[li];
        const auto & dl    = layer.dspine;

        ggml_tensor * res_attn = h;
        ggml_tensor * ak       = ggml_mul_mat(ctx0, layer.dflash_attn_conv_proj, hn);
        ggml_tensor * hn_conv  = build_dspine_conv2(*this, hn, ak, layer.dflash_attn_conv_base, 0);

        ggml_tensor * q_in  = q_steer ? ggml_add(ctx0, hn_conv, q_steer) : hn_conv;
        ggml_tensor * kv_in = q_steer ? ggml_add(ctx0, hn_conv, ggml_scale(ctx0, q_steer, 0.5f)) : hn_conv;

        const int32_t gmode = ds.gdn_modes[li];

        // 2A. QSA Reader (Target QSA KV prefix + causal 7-slot block + sink + output gate + QO adapter)
        ggml_tensor * Q_full = ggml_mul_mat(ctx0, layer.wq, q_in); // [n_head * 2 * n_hd, B]
        ggml_tensor * K_lin  = ggml_mul_mat(ctx0, layer.wk, kv_in); // [n_head_kv * n_hd, B]
        ggml_tensor * V_lin  = ggml_mul_mat(ctx0, layer.wv, kv_in); // [n_head_kv * n_hd, B]

        // Hoist GDN hn_conv projections so shared-input fan-out matmuls coalesce into
        // contiguous MUL_MAT_NX groups (up to HTP_OP_MAX_OUTPUTS = 4):
        //   Group 1: {wq, wk, wv[, gdn_in_proj_z]} when q_in == kv_in == hn_conv
        //            (or {wk, wv} on kv_in + {gdn_in_proj_z[, clsm_h_down, a_lin, b_lin]} on hn_conv)
        //   Group 2: {[clsm_h_down,] gdn_in_proj_a, gdn_in_proj_b} on GDN gmode==2 layers.
        // Expanding z_lin and {a_lin, b_lin} up front also keeps RMS_NORM_MUL + GLU_SIGMOID
        // adjacent (for HTP_FUSE_RMS_NORM_MUL_SIGMOID) and GDN_GATE_PREP + SIGMOID(b_lin)
        // adjacent (for HTP_FUSE_GDN_GATE_PREP -> GDN_GATE_BETA).
        ggml_tensor * z_lin = nullptr;
        ggml_tensor * lat_h = nullptr;
        ggml_tensor * a_lin = nullptr;
        ggml_tensor * b_lin = nullptr;
        if (gmode > 0) {
            z_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_z, hn_conv); // [4096, B]
            if (dl.clsm_h_down != nullptr) {
                lat_h = ggml_mul_mat(ctx0, dl.clsm_h_down, hn_conv); // [128, B]
            }
            if (gmode != 1) {
                a_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_a, hn_conv); // [32, B]
                b_lin = ggml_mul_mat(ctx0, dl.gdn_in_proj_b, hn_conv); // [32, B]
            }
        }

        ggml_build_forward_expand(gf, Q_full);
        ggml_build_forward_expand(gf, K_lin);
        ggml_build_forward_expand(gf, V_lin);
        if (z_lin != nullptr) {
            ggml_build_forward_expand(gf, z_lin);
        }
        if (lat_h != nullptr) {
            ggml_build_forward_expand(gf, lat_h);
        }
        if (a_lin != nullptr) {
            ggml_build_forward_expand(gf, a_lin);
        }
        if (b_lin != nullptr) {
            ggml_build_forward_expand(gf, b_lin);
        }

        ggml_tensor * Q_raw  = ggml_view_3d(ctx0, Q_full, n_hd, n_head, B,
                ggml_element_size(Q_full) * n_hd * 2,
                ggml_element_size(Q_full) * n_hd * 2 * n_head, 0);
        ggml_tensor * Q_gate = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, Q_full, n_hd, n_head, B,
                ggml_element_size(Q_full) * n_hd * 2,
                ggml_element_size(Q_full) * n_hd * 2 * n_head,
                ggml_element_size(Q_full) * n_hd), n_hd * n_head, B);

        ggml_tensor * Q = build_rms_norm_w(ctx0, Q_raw, layer.attn_q_norm, eps);
        Q = ggml_rope_ext(ctx0, Q, inp->t_pos, nullptr,
                n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        Q = ggml_mul(ctx0, Q, dl.qsa_q_scale); // [n_hd, n_head, B]

        ggml_tensor * K_blk = ggml_reshape_3d(ctx0, K_lin, n_hd, n_head_kv, B);
        K_blk = build_rms_norm_w(ctx0, K_blk, layer.attn_k_norm, eps);
        K_blk = ggml_rope_ext(ctx0, K_blk, inp->t_pos, nullptr,
                n_rot, GGML_ROPE_TYPE_NEOX, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        ggml_tensor * V_blk = ggml_reshape_3d(ctx0, V_lin, n_hd, n_head_kv, B);

        // When target KV cache uses Hadamard rotation (e.g. quantized Q8_0/Q4_0 KV), K_pre/V_pre
        // fetched from tgt_kv->get_{k,v}_raw() are already stored as H_k*K_pre / H_v*V_pre.
        // Rotate draft Q, K_blk, V_blk into the same Hadamard basis so K_pre/V_pre stay untouched
        // (preserving 100% fused HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 and HTP_FUSE_FA_QSA_STATS).
        if (t_qsa_rot_k != nullptr) {
            Q     = llama_mul_mat_hadamard(ctx0, Q,     t_qsa_rot_k);
            K_blk = llama_mul_mat_hadamard(ctx0, K_blk, t_qsa_rot_k);
        }
        if (t_qsa_rot_v != nullptr) {
            V_blk = llama_mul_mat_hadamard(ctx0, V_blk, t_qsa_rot_v);
        }

        ggml_tensor * K_pre = nullptr;
        ggml_tensor * V_pre = nullptr;
        if (qsa_n_kv > 0) {
            if (use_ext) {
                K_pre = inp->t_qsa_k_ext[li];
                V_pre = inp->t_qsa_v_ext[li];
            } else {
                const int32_t tl = ds.qsa_target_layers[li];
                ggml_tensor * k_raw = tgt_kv->get_k_raw(tl);
                ggml_tensor * v_raw = tgt_kv->get_v_raw(tl);
                GGML_ASSERT(k_raw != nullptr && v_raw != nullptr);
                const int64_t kv_alloc   = (int64_t) tgt_kv->get_kv_alloc_size();
                const int64_t kv_streams = std::max<int64_t>(1, k_raw->ne[2]);
                const int64_t kv_tot     = kv_alloc * kv_streams;
                GGML_ASSERT(k_raw->ne[1] == kv_alloc);
                GGML_ASSERT(v_raw->ne[1] == kv_alloc);
                GGML_ASSERT(std::max<int64_t>(1, v_raw->ne[2]) == kv_streams);
                GGML_ASSERT(kv_streams == 1 || (size_t) k_raw->nb[2] == (size_t) k_raw->nb[1] * (size_t) kv_alloc);
                ggml_tensor * k_2d = ggml_view_2d(ctx0, k_raw, n_hd * n_head_kv, kv_tot, k_raw->nb[1], 0);
                K_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, k_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);

                if (!tgt_kv->get_v_trans()) {
                    GGML_ASSERT(kv_streams == 1 || (size_t) v_raw->nb[2] == (size_t) v_raw->nb[1] * (size_t) kv_alloc);
                    ggml_tensor * v_2d = ggml_view_2d(ctx0, v_raw, n_hd * n_head_kv, kv_tot, v_raw->nb[1], 0);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                } else if (kv_streams == 1) {
                    // Transposed V layout: [kv_alloc, n_head_kv, n_hd] -> transpose to [n_hd, n_head_kv, kv_alloc]
                    ggml_tensor * v_3d = ggml_view_3d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc), 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_3d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_alloc);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                } else {
                    // Multi-stream transposed V layout: [kv_alloc, n_head_kv, n_hd, kv_streams]
                    // -> permute to [n_hd, n_head_kv, kv_alloc, kv_streams] -> flatten to [n_hd * n_head_kv, kv_tot]
                    ggml_tensor * v_4d = ggml_view_4d(ctx0, v_raw, kv_alloc, n_head_kv, n_hd, kv_streams,
                            ggml_row_size(v_raw->type, kv_alloc * n_hd),
                            ggml_row_size(v_raw->type, kv_alloc),
                            v_raw->nb[2], 0);
                    ggml_tensor * v_nt = ggml_cont(ctx0, ggml_permute(ctx0, v_4d, 2, 1, 0, 3));
                    ggml_tensor * v_2d = ggml_reshape_2d(ctx0, v_nt, n_hd * n_head_kv, kv_tot);
                    V_pre = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_2d, inp->t_qsa_cells[li]), n_hd, n_head_kv, qsa_n_kv);
                }
            }
        }

        ggml_tensor * Q_p = ggml_permute(ctx0, Q, 0, 2, 1, 3); // [n_hd, B, n_head]

        const float   kq_scale  = 1.0f / std::sqrt((float) n_hd); // 0.0625
        ggml_tensor * O_flat    = nullptr;
        ggml_tensor * qsa_stats = nullptr;

        const bool use_qsa_fa = (qsa_fa_mode >= 1 && gmode == 0) || (qsa_fa_mode >= 2 && gmode > 0);
        if (use_qsa_fa) {
            // Pass permuted Q directly to FLASH_ATTN_EXT (uses native q_transposed path, no CONT copy).
            // When target QSA KV cache uses a native HTP KV format (Q8_0/Q4_0/TQ4_0/TQ3_0) on the
            // same HTP device (with non-transposed V), keep K and V independently in their native
            // types so HEAD_SPLIT_{Q8_0,Q4_0,TQ4_0,TQ3_0} and HTP_FUSE_FA_QSA_GATHER stay active
            // with zero dequant to F16.
            auto resolve_native_qsa_kv_type = [&](const ggml_tensor * raw) -> ggml_type {
                if (qsa_n_kv <= 0 || use_ext || !raw || !dspine_same_htp_dev(model.layers[li].wq, raw)) {
                    return GGML_TYPE_F16;
                }
                switch (raw->type) {
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0:
                        return (n_hd % 32) == 0 ? raw->type : GGML_TYPE_F16;
                    case GGML_TYPE_TQ4_0:
                    case GGML_TYPE_TQ3_0:
                        return (n_hd >= 128 && (n_hd % 128) == 0) ? raw->type : GGML_TYPE_F16;
                    default:
                        return GGML_TYPE_F16;
                }
            };
            const ggml_type qsa_k_type = resolve_native_qsa_kv_type(tgt_kv ? tgt_kv->get_k_raw(ds.qsa_target_layers[li]) : nullptr);
            const ggml_type qsa_v_type = (!tgt_kv || tgt_kv->get_v_trans())
                    ? GGML_TYPE_F16
                    : resolve_native_qsa_kv_type(tgt_kv->get_v_raw(ds.qsa_target_layers[li]));

            ggml_tensor * Q_c = Q_p;
            ggml_tensor * K_f16 = nullptr;
            ggml_tensor * V_f16 = nullptr;
            const bool htp_kv_concat = dspine_same_htp_dev(model.layers[li].wq, model.layers[li].wq);
            if (htp_kv_concat || qsa_n_kv == 0) {
                ggml_tensor * K_blk_kv = ggml_cast(ctx0, ggml_permute(ctx0, K_blk, 0, 2, 1, 3), qsa_k_type);
                ggml_tensor * V_blk_kv = ggml_cast(ctx0, ggml_permute(ctx0, V_blk, 0, 2, 1, 3), qsa_v_type);
                K_f16 = K_blk_kv;
                V_f16 = V_blk_kv;
                if (qsa_n_kv > 0) {
                    // Expand tiny current-block K/V projections first so each
                    // GET_ROWS -> RESHAPE -> PERMUTE -> CPY(native KV) -> CONCAT(dim=1) chain
                    // stays strictly adjacent for single-pass HTP_GET_ROWS_KERNEL_HEAD_SPLIT_* fusion.
                    ggml_build_forward_expand(gf, K_blk_kv);
                    ggml_build_forward_expand(gf, V_blk_kv);
                    ggml_tensor * K_pre_kv = ggml_cast(ctx0, ggml_permute(ctx0, K_pre, 0, 2, 1, 3), qsa_k_type);
                    ggml_tensor * V_pre_kv = ggml_cast(ctx0, ggml_permute(ctx0, V_pre, 0, 2, 1, 3), qsa_v_type);
                    K_f16 = ggml_concat(ctx0, K_pre_kv, K_blk_kv, 1); // [n_hd, n_tot_kv, n_head_kv]
                    V_f16 = ggml_concat(ctx0, V_pre_kv, V_blk_kv, 1); // [n_hd, n_tot_kv, n_head_kv]
                }
            } else {
                // Non-HTP backends (e.g., CUDA ggml_cuda_op_concat) require F32 inputs to ggml_concat.
                ggml_tensor * K_all = ggml_concat(ctx0, K_pre, K_blk, 2); // [n_hd, n_head_kv, n_tot_kv]
                ggml_tensor * V_all = ggml_concat(ctx0, V_pre, V_blk, 2);
                K_f16 = ggml_cast(ctx0, ggml_permute(ctx0, K_all, 0, 2, 1, 3), GGML_TYPE_F16);
                V_f16 = ggml_cast(ctx0, ggml_permute(ctx0, V_all, 0, 2, 1, 3), GGML_TYPE_F16);
            }

            if (gmode == 0 || dl.clsm_h_down == nullptr) {
                // Non-GDN or static-CLSM layers need no qsa_stats -> direct FLASH_ATTN_EXT with learned sinks
                ggml_tensor * O_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_add_sinks(O_fa, layer.attn_sinks);
                O_flat = ggml_reshape_2d(ctx0, O_fa, n_hd * n_head, B);
            } else {
                // Dual-FA norm-ratio path on GDN layers (O_sink = w_kv * O_kv):
                // recovers w_kv = ||O_sink||_2 / ||O_kv||_2 and lse_kv = s_sink + log(w_kv / (1 - w_kv)).
                // Expanded contiguously so HTP_FUSE_FA_QSA_STATS collapses all 18 ops into 1 single FA pass!
                ggml_tensor * O_kv_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_tensor * O_sk_fa = ggml_flash_attn_ext(ctx0, Q_c, K_f16, V_f16, inp->t_qsa_mask_f16, kq_scale, 0.0f, 0.0f);
                ggml_flash_attn_ext_add_sinks(O_sk_fa, layer.attn_sinks);

                ggml_tensor * sq_kv   = ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_kv_fa)), 1.0e-12f, 1.0e30f);
                ggml_tensor * sq_sk   = ggml_sum_rows(ctx0, ggml_sqr(ctx0, O_sk_fa));
                ggml_tensor * w_kv_t  = ggml_reshape_2d(ctx0,
                        ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_div(ctx0, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f),
                        n_head, B);
                ggml_tensor * p_sink_t   = ggml_scale_bias(ctx0, w_kv_t, -1.0f, 1.0f); // 1 - w_kv
                ggml_tensor * lse_kv_t   = ggml_add(ctx0, ggml_sub(ctx0, ggml_log(ctx0, w_kv_t), ggml_log(ctx0, p_sink_t)), layer.attn_sinks);
                ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, lse_kv_t, 0.1f));
                qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0);
                ggml_build_forward_expand(gf, O_sk_fa);
                ggml_build_forward_expand(gf, qsa_stats);
                O_flat    = ggml_reshape_2d(ctx0, O_sk_fa, n_hd * n_head, B);
            }
        } else {
            // Exact explicit QSA + lse_kv = sc_max - log(p_max) (100% native on Hexagon HTP, zero CPU fallback).
            ggml_tensor * K_all  = (qsa_n_kv > 0) ? ggml_concat(ctx0, K_pre, K_blk, 2) : K_blk;
            ggml_tensor * V_all  = (qsa_n_kv > 0) ? ggml_concat(ctx0, V_pre, V_blk, 2) : V_blk;
            ggml_tensor * K_p    = ggml_permute(ctx0, K_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv]
            ggml_tensor * V_p    = ggml_permute(ctx0, V_all, 0, 2, 1, 3); // [n_hd, n_tot_kv, n_head_kv]
            ggml_tensor * V_t    = ggml_cont(ctx0, ggml_transpose(ctx0, V_p)); // [n_tot_kv, n_hd, n_head_kv]
            ggml_tensor * scores = ggml_add(ctx0,
                    ggml_scale(ctx0, ggml_mul_mat(ctx0, K_p, Q_p), kq_scale),
                    inp->t_qsa_mask); // [n_tot_kv, B, n_head]

            ggml_tensor * probs_kv  = ggml_soft_max(ctx0, scores); // [n_tot_kv, B, n_head]
            ggml_tensor * O_kv      = ggml_mul_mat(ctx0, V_t, probs_kv); // [n_hd, B, n_head]

            const int64_t bh = B * n_head;
            ggml_tensor * sc_2d   = ggml_reshape_2d(ctx0, scores,   n_tot_kv, bh);
            ggml_tensor * pr_2d   = ggml_reshape_2d(ctx0, probs_kv, n_tot_kv, bh);
            ggml_tensor * arg_max = ggml_argmax(ctx0, sc_2d); // I32 [bh]
            ggml_tensor * idx_2d  = ggml_reshape_2d(ctx0, arg_max, 1, bh);

            ggml_tensor * sc_max = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, sc_2d, 1, n_tot_kv, bh), idx_2d), bh);
            ggml_tensor * p_max  = ggml_reshape_1d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, pr_2d, 1, n_tot_kv, bh), idx_2d), bh);
            ggml_tensor * lse_kv = ggml_reshape_2d(ctx0, ggml_sub(ctx0, sc_max, ggml_log(ctx0, p_max)), B, n_head); // [B, n_head]

            ggml_tensor * lse_minus_s = ggml_sub(ctx0, lse_kv, ggml_reshape_2d(ctx0, layer.attn_sinks, 1, n_head)); // [B, n_head]
            ggml_tensor * w_kv        = ggml_sigmoid(ctx0, lse_minus_s); // 1 - p_sink
            ggml_tensor * O_sink      = ggml_mul(ctx0, O_kv, ggml_reshape_3d(ctx0, w_kv, 1, B, n_head));

            if (gmode > 0 && dl.clsm_h_down != nullptr) {
                ggml_tensor * p_sink     = ggml_sigmoid(ctx0, ggml_scale(ctx0, lse_minus_s, -1.0f)); // [B, n_head]
                ggml_tensor * p_sink_t   = ggml_cont(ctx0, ggml_transpose(ctx0, p_sink)); // [n_head, B]
                ggml_tensor * tanh_lse_t = ggml_tanh(ctx0, ggml_scale(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, lse_kv)), 0.1f)); // [n_head, B]
                qsa_stats = ggml_concat(ctx0, p_sink_t, tanh_lse_t, 0); // [2*n_head, B]
            }

            O_flat = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, O_sink, 0, 2, 1, 3)), n_hd * n_head, B);
        }

        // Unrotate V-side attention output after QSA stats (orthogonal H_v preserves ||O||_2 so
        // HTP_FUSE_FA_QSA_STATS stays exact, and H_v^2 = I restores unrotated [n_hd * n_head, B]).
        if (t_qsa_rot_v != nullptr) {
            O_flat = llama_mul_mat_hadamard(ctx0, O_flat, t_qsa_rot_v);
        }

        ggml_tensor * ao_heads = ggml_mul(ctx0, O_flat, ggml_sigmoid(ctx0, Q_gate));
        ggml_tensor * ao       = ggml_mul_mat(ctx0, layer.wo, ao_heads); // [H, B]
        ao = ggml_add(ctx0, ao, ggml_mul_mat(ctx0, dl.qsa_oadapt_up,
                ggml_silu(ctx0, ggml_mul_mat(ctx0, dl.qsa_oadapt_down, ao))));

        // 2B. CLSM GDN Reader (L2: readonly, L3 & L4: inblock_wy) + CLSM Gate
        if (gmode > 0) {
            const int32_t g_lid = ds.gdn_target_layers[li];
            ggml_tensor * bnd_x = (g_lid == gdn_lid_0)
                    ? ggml_view_2d(ctx0, inp->t_gdn_bnd, H, 3, (size_t) H * sizeof(float), 0)
                    : ggml_view_2d(ctx0, inp->t_gdn_bnd, H, 3, (size_t) H * sizeof(float), (size_t) (3 * H) * sizeof(float)); // [H, 3]
            ggml_tensor * s_all_direct  = htp_gdn_direct ? tgt_recr->s_l.at(g_lid) : nullptr;
            ggml_tensor * s_snap_direct = (htp_gdn_direct && (size_t) g_lid < tgt_recr->s_snap_l.size())
                    ? tgt_recr->s_snap_l[g_lid] : nullptr;
            ggml_tensor * s0 = htp_gdn_direct ? nullptr : get_gdn_state(g_lid); // [128(K), 128(V), 32(H), 1]

            // Concatenate [bnd_x(3), q_in(B)] BEFORE linear projection so gdn_q_proj (and gdn_kv_proj
            // below) read their Q4_0 weights ONCE on M=10 instead of twice (M=3 + M=7), and fuse
            // cleanly via MUL_MAT_NX when q_in == hn_conv.
            ggml_tensor * q_in_cat = ggml_concat(ctx0, bnd_x, q_in, 1);         // [H, 3 + B]
            ggml_tensor * q_cat    = ggml_mul_mat(ctx0, dl.gdn_q_proj, q_in_cat); // [2048, 3 + B]
            ggml_tensor * q_sx     = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, q_cat)), 3 + B, 2048, 1);
            ggml_tensor * q_conv   = ggml_silu(ctx0, ggml_ssm_conv(ctx0, q_sx, dl.gdn_conv_q)); // [2048, B, 1]

            ggml_tensor * z      = ggml_reshape_4d(ctx0, z_lin, 128, 32, B, 1);
            ggml_tensor * gdn_o  = nullptr;

            if (gmode == 1) {
                if (htp_gdn_direct) {
                    // Direct HTP readonly query on FP32/FP16 target state (zero GET_ROWS, zero REPEAT/CONT/MUL_MAT,
                    // L2_NORM fused directly into GATED_DELTA_NET via HTP_FUSE_L2_NORM_GDN).
                    // Pass q_raw_4d as unused src[1] so q_l2 keeps use_count == 1 for L2_NORM_GDN fusion.
                    ggml_build_forward_expand(gf, z);
                    if (lat_h) {
                        ggml_build_forward_expand(gf, lat_h);
                    }
                    ggml_build_forward_expand(gf, q_conv);
                    ggml_tensor * q_raw_4d = ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1);
                    ggml_tensor * q_l2     = ggml_l2_norm(ctx0, q_raw_4d, eps);
                    ggml_tensor * dummy_g  = ggml_view_4d(ctx0, z, 1, 32, B, 1,
                            sizeof(float), 32 * sizeof(float), (size_t) (32 * B) * sizeof(float), 0);
                    ggml_tensor * gdn_res  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 128 * 32, B);
                    gdn_res->op     = GGML_OP_GATED_DELTA_NET;
                    gdn_res->src[0] = q_l2;
                    gdn_res->src[1] = q_raw_4d;
                    gdn_res->src[2] = z;
                    gdn_res->src[3] = dummy_g;
                    gdn_res->src[4] = dummy_g;
                    gdn_res->src[5] = s_all_direct;
                    gdn_res->src[6] = inp->t_gdn_slot;
                    gdn_res->src[7] = s_snap_direct;
                    gdn_res->op_params[0] = 1;
                    gdn_res->op_params[6] = 3; // NO_STATE_OUT | READONLY_QUERY
                    gdn_o = ggml_reshape_4d(ctx0, gdn_res, 128, 32, B, 1);
                } else {
                    // Readonly state query: o = (1/sqrt(128)) * S_0 @ q_32
                    ggml_tensor * q_l2   = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1), eps); // [128, 16, 7, 1]
                    ggml_tensor * q_32   = ggml_repeat_4d(ctx0, q_l2, 128, 32, B, 1); // tiled [16 -> 32], matches target s_l!
                    ggml_tensor * q_perm = ggml_cont(ctx0, ggml_permute(ctx0, q_32, 0, 2, 1, 3)); // [128(K), 7(B), 32(H), 1]
                    ggml_tensor * o_perm = ggml_scale(ctx0, ggml_mul_mat(ctx0, s0, q_perm), 0.08838834764831845f); // [128(V), 7, 32, 1]
                    gdn_o = ggml_cont(ctx0, ggml_permute(ctx0, o_perm, 0, 2, 1, 3)); // [128, 32, 7, 1]
                }
            } else {
                // Exact 7-step in-block Gated Delta Net recurrence (algebraically identical to 7x7 nilpotent WY inverse;
                // ggml_gated_delta_net reads s0 read-only without mutating target's recurrent state!)
                ggml_tensor * kv_in_cat = (q_in == hn_conv) ? q_in_cat : ggml_concat(ctx0, bnd_x, hn_conv, 1);
                ggml_tensor * kv_cat    = ggml_mul_mat(ctx0, dl.gdn_kv_proj, kv_in_cat); // [6144, 3 + B]
                if (q_in == hn_conv) {
                    // Keep gdn_q_proj and gdn_kv_proj adjacent on shared q_in_cat so MUL_MAT_NX fuses them.
                    ggml_build_forward_expand(gf, q_cat);
                    ggml_build_forward_expand(gf, kv_cat);
                }
                ggml_tensor * kv_sx     = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, kv_cat)), 3 + B, 6144, 1);
                ggml_tensor * kv_c      = ggml_silu(ctx0, ggml_ssm_conv(ctx0, kv_sx, dl.gdn_conv_kv)); // [6144, B, 1]

                const size_t nb1_kv = kv_c->nb[1];
                // Strided row-contiguous views directly into kv_c (zero intermediate CONT copies)
                ggml_tensor * k_4d  = ggml_view_4d(ctx0, kv_c, 128, 16, B, 1,
                        128 * sizeof(float), nb1_kv, nb1_kv * (size_t) B, 0);
                ggml_tensor * v_4d  = ggml_view_4d(ctx0, kv_c, 128, 32, B, 1,
                        128 * sizeof(float), nb1_kv, nb1_kv * (size_t) B, 2048 * sizeof(float));

                ggml_tensor * g_val = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, a_lin, dl.gdn_dt_bias)), dl.gdn_a); // [32, B]
                ggml_tensor * g_4d  = ggml_reshape_4d(ctx0, g_val, 1, 32, B, 1);
                ggml_tensor * b_4d  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, b_lin), 1, 32, B, 1);

                // Keep both L2_NORM ops immediately adjacent to GATED_DELTA_NET so HTP_FUSE_L2_NORM_GDN fuses them,
                // and expand a_lin/b_lin before g_4d so GDN_GATE_PREP + SIGMOID(b_lin) stay adjacent for GDN_GATE_BETA.
                ggml_build_forward_expand(gf, q_conv);
                ggml_build_forward_expand(gf, kv_c);
                ggml_build_forward_expand(gf, a_lin);
                ggml_build_forward_expand(gf, b_lin);
                ggml_build_forward_expand(gf, g_4d);
                ggml_build_forward_expand(gf, b_4d);
                if (!htp_gdn_direct) {
                    ggml_build_forward_expand(gf, s0);
                }
                ggml_tensor * q_l2  = ggml_l2_norm(ctx0, ggml_reshape_4d(ctx0, q_conv, 128, 16, B, 1), eps);
                ggml_tensor * k_l2  = ggml_l2_norm(ctx0, k_4d, eps);

                if (htp_gdn_direct) {
                    // Direct FP32/FP16 state input + NO_STATE_OUT (skips Pass 2 & 2 MiB state writeback).
                    ggml_tensor * gdn_res = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 128 * 32, B);
                    gdn_res->op     = GGML_OP_GATED_DELTA_NET;
                    gdn_res->src[0] = q_l2;
                    gdn_res->src[1] = k_l2;
                    gdn_res->src[2] = v_4d;
                    gdn_res->src[3] = g_4d;
                    gdn_res->src[4] = b_4d;
                    gdn_res->src[5] = s_all_direct;
                    gdn_res->src[6] = inp->t_gdn_slot;
                    gdn_res->src[7] = s_snap_direct;
                    gdn_res->op_params[0] = 1;
                    gdn_res->op_params[6] = 1; // NO_STATE_OUT
                    gdn_o = ggml_reshape_4d(ctx0, gdn_res, 128, 32, B, 1);
                } else {
                    ggml_tensor * gdn_res = ggml_gated_delta_net(ctx0, q_l2, k_l2, v_4d, g_4d, b_4d, s0, /*K=*/1);
                    // First 128*32*B floats are attn_out; discard trailing new_state (target s0 untouched)
                    gdn_o = ggml_view_4d(ctx0, gdn_res, 128, 32, B, 1,
                            128 * sizeof(float), 128 * 32 * sizeof(float), 128 * 32 * B * sizeof(float), 0);
                }
            }

            // NOTE: DSpine2 GDN reader uses sigmoid(z), NOT silu(z)!
            ggml_tensor * o_gated = ggml_mul(ctx0, build_rms_norm_w(ctx0, gdn_o, dl.gdn_norm, eps), ggml_sigmoid(ctx0, z));
            ggml_tensor * go      = ggml_mul_mat(ctx0, dl.gdn_out_proj, ggml_reshape_2d(ctx0, o_gated, 4096, B)); // [H, B]

            if (dl.clsm_h_down != nullptr) {
                // CLSM dynamic gate: ao += go * (base_scale + 0.5 * tanh(gate_up(silu(h_down(hn_conv) + s_down(qsa_stats) + b))))
                ggml_tensor * lat_s = ggml_add(ctx0, ggml_mul_mat(ctx0, dl.clsm_s_down, qsa_stats), dl.clsm_s_down_b);
                ggml_tensor * lat_g = ggml_silu(ctx0, ggml_add(ctx0, lat_h, lat_s));
                ggml_tensor * dyn_g = ggml_mul_mat(ctx0, dl.clsm_gate_up, lat_g);
                ggml_tensor * gate_c = ggml_add(ctx0, ggml_scale(ctx0, ggml_tanh(ctx0, dyn_g), 0.5f), dl.clsm_base_scale);
                ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, gate_c));
            } else {
                // Official DSpine2 static CLSM gate: ao += go * base_scale
                ao = ggml_add(ctx0, ao, ggml_mul(ctx0, go, dl.clsm_base_scale));
            }
        }

        // 2C. Finish Attn Conv + Residual + Optional Pre-MLP Top-16 Minimal Spine Hop -> Post-Attn RMSNorm
        ggml_tensor * ao_fin  = build_dspine_conv2(*this, ao, ak, layer.dflash_attn_conv_base, 1);
        h                     = ggml_add(ctx0, res_attn, ao_fin);
        if (minimal_spine && dl.bridge_read_norm != nullptr) {
            const int32_t hop = minimal_hop_idx++;
            GGML_ASSERT(ds.bridge_read_res_scale != nullptr && hop < ds.bridge_read_res_scale->ne[0]);
            GGML_ASSERT(ds.bridge_raw_inv_temp   != nullptr && hop < ds.bridge_raw_inv_temp->ne[0]);
            GGML_ASSERT(ds.bridge_write_scale    != nullptr && hop < ds.bridge_write_scale->ne[0]);
            GGML_ASSERT(core_k > 0);
            const int32_t k_top_m = (int32_t) std::min<int64_t>(16, core_k);
            ggml_tensor * h_snd  = ggml_cont(ctx0, ggml_view_2d(ctx0, h, H, S_snd, h->nb[1], 0)); // [H, 6]
            ggml_tensor * hq_n   = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);        // [H, 6]
            ggml_tensor * hn_7   = build_rms_norm_w(ctx0, h,     dl.bridge_state_norm, eps);       // [H, 7]

            ggml_tensor * v_act  = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                    ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n)); // [384, 6]
            ggml_tensor * r_sc   = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) hop * sizeof(float));
            ggml_tensor * h_q    = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc)); // [H, 6]

            // Core-8192 Top-16 Sharp Soft-Token Readout
            ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6]
            ggml_tensor * top_loc     = ggml_top_k(ctx0, logits_core, k_top_m); // I32 [16, 6]
            ggml_tensor * top_loc_1d  = ggml_reshape_1d(ctx0, top_loc, (int64_t) k_top_m * S_snd); // I32 [96]

            ggml_tensor * top_logits  = ggml_reshape_2d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits_core, 1, core_k, S_snd), top_loc),
                    k_top_m, S_snd); // [16, 6]

            ggml_tensor * raw_t  = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) hop * sizeof(float));
            ggml_tensor * beta_t = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f); // [1]
            ggml_tensor * p_top  = ggml_soft_max(ctx0, ggml_mul(ctx0, top_logits, beta_t)); // [16, 6]

            ggml_tensor * core_2d   = ggml_reshape_2d(ctx0, ds.bridge_core_ids, 1, core_k);
            ggml_tensor * top_gid   = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, core_2d, top_loc_1d), (int64_t) k_top_m * S_snd);
            ggml_tensor * emb_top   = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, top_gid), H, k_top_m, S_snd);
            ggml_tensor * emb_top_t = ggml_cont(ctx0, ggml_transpose(ctx0, emb_top)); // [16, H, 6]
            ggml_tensor * e_pred    = ggml_reshape_2d(ctx0,
                    ggml_mul_mat(ctx0, emb_top_t, ggml_reshape_3d(ctx0, p_top, k_top_m, 1, S_snd)), H, S_snd); // [H, 6]

            ggml_tensor * e_in_7 = ggml_concat(ctx0, raw_e_a, e_pred, 1); // [H, 7]
            ggml_tensor * en_7   = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm, eps); // [H, 7]

            // 8-Head 7x7 Causal ALiBi Minimal Spine
            ggml_tensor * q_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_q, hn_7); // [512, 7]
            ggml_tensor * k_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_k, en_7); // [512, 7]
            ggml_tensor * v_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_v, en_7); // [512, 7]

            ggml_tensor * qp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, q_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * kp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, k_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, v_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_t   = ggml_cont(ctx0, ggml_transpose(ctx0, vp_3d)); // [7, 64, 8]

            ggml_tensor * sp_sc  = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_3d, qp_3d), 0.125f), inp->t_qsp_alibi);
            ggml_tensor * sp_pr  = ggml_soft_max(ctx0, sp_sc); // [7, 7, 8]
            ggml_tensor * agg_v  = ggml_reshape_2d(ctx0,
                    ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                    spine_dim, B); // [512, 7]
            ggml_tensor * wp_out = ggml_mul_mat(ctx0, dl.bridge_write_proj, agg_v); // [H, 7]

            // RMS-scaled writeback
            ggml_tensor * h_sqm  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
            ggml_tensor * h_rms  = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f)); // [1, 7]
            ggml_tensor * w_sc   = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) hop * sizeof(float));
            h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
        }
        hn                    = build_rms_norm_w(ctx0, h, layer.ffn_norm, eps);

        ggml_tensor * res_mlp = h;
        ggml_tensor * mk      = ggml_mul_mat(ctx0, layer.dflash_ffn_conv_proj, hn);
        ggml_tensor * mlp_in  = build_dspine_conv2(*this, hn, mk, layer.dflash_ffn_conv_base, 0);

        ggml_tensor * mlp_act = ggml_swiglu_split(ctx0,
                ggml_mul_mat(ctx0, layer.ffn_gate, mlp_in),
                ggml_mul_mat(ctx0, layer.ffn_up, mlp_in));
        ggml_tensor * mo      = ggml_mul_mat(ctx0, layer.ffn_down, mlp_act);
        ggml_tensor * mo_fin  = build_dspine_conv2(*this, mo, mk, layer.dflash_ffn_conv_base, 1);
        h                     = ggml_add(ctx0, res_mlp, mo_fin);

        const bool is_last        = (li == n_layer - 1);
        const bool has_bridge_hop = (!no_bridge) && (!minimal_spine) && (!is_last) && (li < (int) hparams.dspine_bridge_hops);

        if (has_bridge_hop) {
            // 2D. Inter-Layer QSP-Bridge Hop (L0->L1 .. L3->L4)
            ggml_tensor * h_snd  = ggml_cont(ctx0, ggml_view_2d(ctx0, h, H, S_snd, h->nb[1], 0)); // [H, 6]
            ggml_tensor * hq_n   = build_rms_norm_w(ctx0, h_snd, dl.bridge_read_norm, eps);        // [H, 6]
            ggml_tensor * v_act  = ggml_swiglu_split(ctx0,
                    ggml_mul_mat(ctx0, dl.bridge_read_gate, hq_n),
                    ggml_mul_mat(ctx0, dl.bridge_read_down, hq_n)); // [384, 6]
            ggml_tensor * r_sc   = ggml_view_1d(ctx0, ds.bridge_read_res_scale, 1, (size_t) li * sizeof(float));
            ggml_tensor * h_q    = ggml_add(ctx0, hq_n, ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_read_up, v_act), r_sc)); // [H, 6]

            // Core logits [8192, 6] + Dynamic top-2 cluster logits [512, 6]
            ggml_tensor * logits_core = ggml_mul_mat(ctx0, lm_core, h_q); // [8192, 6]
            ggml_tensor * c_logits    = ggml_mul_mat(ctx0, dl.bridge_router, h_q); // [1024, 6]
            ggml_tensor * top_c       = ggml_top_k(ctx0, c_logits, (int) top_c_k); // I32 [2, 6]
            ggml_tensor * top_c_1d    = ggml_reshape_1d(ctx0, top_c, top_c_k * S_snd);

            // Gather dynamic cluster token IDs [256, 2*6] -> [512, 6] and additive novelty mask [512, 6]
            ggml_tensor * dyn_ids_raw = ggml_get_rows(ctx0, ds.bridge_cluster_toks, top_c_1d); // I32 [256, 12]
            ggml_tensor * dyn_ids_1d  = ggml_reshape_1d(ctx0, dyn_ids_raw, k_dyn * S_snd);
            ggml_tensor * dyn_msk     = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ds.bridge_cluster_mask, top_c_1d), k_dyn, S_snd);

            ggml_tensor * dyn_lm      = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, lm_head_full, dyn_ids_1d), H, k_dyn, S_snd);
            ggml_tensor * h_q_3d      = ggml_reshape_3d(ctx0, h_q, H, 1, S_snd);
            ggml_tensor * logits_dyn  = ggml_add(ctx0,
                    ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_lm, h_q_3d), k_dyn, S_snd),
                    dyn_msk); // [512, 6]

            // Joint online softmax with learned inverse temperature beta = 0.5 + 11.5 * sigmoid(raw_inv_temp[li])
            ggml_tensor * raw_t  = ggml_view_1d(ctx0, ds.bridge_raw_inv_temp, 1, (size_t) li * sizeof(float));
            ggml_tensor * beta_t = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, raw_t), 11.5f, 0.5f); // [1]
            ggml_tensor * logits_all = ggml_mul(ctx0, ggml_concat(ctx0, logits_core, logits_dyn, 0), beta_t); // [8704, 6]
            ggml_tensor * p_all      = ggml_soft_max(ctx0, logits_all); // [8704, 6]

            ggml_tensor * p_core = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, core_k, S_snd, p_all->nb[1], 0));
            ggml_tensor * p_dyn  = ggml_cont(ctx0, ggml_view_2d(ctx0, p_all, k_dyn,  S_snd, p_all->nb[1], (size_t) core_k * sizeof(float)));

            // Expected next-token embedding e_pred = p_core @ emb_core + sum_k p_dyn[k] * emb[dyn_ids[k]]
            ggml_tensor * e_core   = ggml_mul_mat(ctx0, emb_core_t, p_core); // [H, 6]
            ggml_tensor * dyn_emb  = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, tok_embd, dyn_ids_1d), H, k_dyn, S_snd);
            ggml_tensor * dyn_et   = ggml_cont(ctx0, ggml_transpose(ctx0, dyn_emb)); // [k_dyn, H, 6]
            ggml_tensor * e_dyn    = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, dyn_et, ggml_reshape_3d(ctx0, p_dyn, k_dyn, 1, S_snd)), H, S_snd);
            ggml_tensor * e_pred   = ggml_add(ctx0, e_core, e_dyn); // [H, 6]

            ggml_tensor * e_in_7 = ggml_concat(ctx0, raw_e_a, e_pred, 1); // [H, 7]
            e_in_last = e_in_7;

            // 8-Head Causal ALiBi Spine + Recurrent Gate
            ggml_tensor * en_7 = build_rms_norm_w(ctx0, e_in_7, dl.bridge_emb_norm,   eps); // [H, 7]
            ggml_tensor * hn_7 = build_rms_norm_w(ctx0, h,      dl.bridge_state_norm, eps); // [H, 7]

            ggml_tensor * q_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_q,  hn_7); // [512, 7]
            ggml_tensor * gq_p   = ggml_mul_mat(ctx0, ds.bridge_gate_q, hn_7); // [512, 7]
            ggml_tensor * ctx_r  = ggml_mul_mat(ctx0, dl.bridge_ctx_mod, hn_7); // [512, 7]

            ggml_tensor * k_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_k,  en_7); // [512, 7]
            ggml_tensor * v_p    = ggml_mul_mat(ctx0, ds.bridge_pfx_v,  en_7); // [512, 7]
            ggml_tensor * adj_v  = ggml_mul_mat(ctx0, ds.bridge_adj_v,  en_7); // [512, 7]
            ggml_tensor * ge_p   = ggml_mul_mat(ctx0, ds.bridge_gate_e, en_7); // [512, 7]
            ggml_tensor * e_lat  = ggml_mul_mat(ctx0, dl.bridge_steer_e, en_7); // [512, 7]

            ggml_tensor * qp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, q_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * kp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, k_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_3d  = ggml_permute(ctx0, ggml_reshape_3d(ctx0, v_p, qsp_hd, qsp_nh, B), 0, 2, 1, 3); // [64, 7, 8]
            ggml_tensor * vp_t   = ggml_cont(ctx0, ggml_transpose(ctx0, vp_3d)); // [7, 64, 8]

            ggml_tensor * sp_sc  = ggml_add(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, kp_3d, qp_3d), 0.125f), inp->t_qsp_alibi);
            ggml_tensor * sp_pr  = ggml_soft_max(ctx0, sp_sc); // [7, 7, 8]
            ggml_tensor * agg_v  = ggml_reshape_2d(ctx0,
                    ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, vp_t, sp_pr), 0, 2, 1, 3)),
                    spine_dim, B); // [512, 7]

            ggml_tensor * g_bias = ggml_view_1d(ctx0, ds.bridge_gate_biases, spine_dim, (size_t) li * ds.bridge_gate_biases->nb[1]);
            ggml_tensor * gate_s = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gq_p, ge_p), g_bias));
            ggml_tensor * msg    = ggml_mul(ctx0, gate_s, ggml_add(ctx0, agg_v, adj_v)); // [512, 7]

            if (li > 0 && u_spine != nullptr) {
                ggml_tensor * r_bias = ggml_view_1d(ctx0, ds.bridge_rec_biases, spine_dim, (size_t) (li - 1) * ds.bridge_rec_biases->nb[1]);
                u_spine = ggml_add(ctx0, ggml_mul(ctx0, u_spine, ggml_sigmoid(ctx0, r_bias)), msg);
            } else {
                u_spine = msg;
            }

            ggml_tensor * ctx_m   = ggml_tanh(ctx0, ctx_r);
            ggml_tensor * u_mod   = ggml_mul(ctx0, u_spine, ggml_scale_bias(ctx0, ctx_m, 1.0f, 1.0f)); // [512, 7]
            ggml_tensor * wp_out  = ggml_mul_mat(ctx0, dl.bridge_write_proj, u_mod); // [H, 7]

            // RMS-scaled writeback + next layer ctx_delta + next layer input_layernorm
            ggml_tensor * h_sqm   = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h)), 1.0f / (float) H);
            ggml_tensor * h_rms   = ggml_sqrt(ctx0, ggml_clamp(ctx0, h_sqm, 1.0e-30f, 1.0e30f)); // [1, 7]
            ggml_tensor * w_sc    = ggml_view_1d(ctx0, ds.bridge_write_scale, 1, (size_t) li * sizeof(float));
            h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_mul(ctx0, wp_out, h_rms), w_sc));
            h = ggml_add(ctx0, h, ctx_deltas[li + 1]);
            hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);

            // Next layer query steering
            ggml_tensor * st_in = ggml_concat(ctx0, e_lat, u_spine, 0); // [1024, 7]
            ggml_tensor * st_sc = ggml_view_1d(ctx0, ds.bridge_steer_scale, 1, (size_t) li * sizeof(float));
            q_steer = ggml_mul(ctx0, ggml_mul_mat(ctx0, dl.bridge_steer_out, st_in), st_sc); // [H, 7]
        } else if (!is_last) {
            h  = ggml_add(ctx0, h, ctx_deltas[li + 1]);
            hn = build_rms_norm_w(ctx0, h, model.layers[li + 1].attn_norm, eps);
        } else {
            hn = build_rms_norm_w(ctx0, h, model.output_norm, eps);
        }
    }

    ggml_tensor * h_raw = hn; // [H, B]
    if (params.dspine_capture_debug) {
        ggml_set_output(h_raw);
        res->t_dspine_h_raw = h_raw;
        ggml_build_forward_expand(gf, h_raw);
    }

    // --- 3. Pass-1 LM-Head (Full or Optional Shortlist) ---
    ggml_tensor * p1_logits = ggml_mul_mat(ctx0, lm_head_p1, h_raw); // [V_head, B]
    if (params.dspine_capture_debug) {
        ggml_set_output(p1_logits);
        res->t_dspine_p1_logits = p1_logits;
        ggml_build_forward_expand(gf, p1_logits);
    }

    if (tail_steps == 0) {
        if (use_selector || use_minitail) {
            // CLSM-DFlash direct host reranker (Markov Selector / MiniTail-GRU / Hybrid):
            // keep only TOP_K + GET_ROWS(unary) (+ optional selector_hidden) on the draft device
            // (zero HTP->CPU graph split), and run the 7-step walk directly on host CPU.
            if (use_selector) {
                // Hoist sel_gate adjacent to p1_logits (shared input h_raw) BEFORE TOP_K + GET_ROWS
                // so HTP fuses {lm_head_p1, dflash_selector_hidden} into a 2-weight MUL_MAT_NX
                // while keeping TOP_K + GET_ROWS strictly adjacent for HTP_FUSE_TOP_K_VALUES.
                ggml_build_forward_expand(gf, p1_logits);
                ggml_tensor * sel_gate = ggml_mul_mat(ctx0, model.dflash_selector_hidden, h_raw); // F32 [rank, B]
                ggml_set_output(sel_gate);
                res->t_dspine_sel_gate = sel_gate;
                ggml_build_forward_expand(gf, sel_gate);
            }

            const int64_t raw_top_k = params.dspine_sel_topk > 0
                    ? (int64_t) params.dspine_sel_topk
                    : (use_minitail
                            ? (int64_t) (hparams.dspine_minitail_top_k > 0 ? hparams.dspine_minitail_top_k : 32)
                            : (int64_t) hparams.dflash_selector_top_k);
            const int64_t top_k = std::clamp<int64_t>(raw_top_k > 0 ? raw_top_k : (use_minitail ? 32 : 16), 1, p1_logits->ne[0]);
            ggml_tensor * sel_cand    = ggml_top_k(ctx0, p1_logits, (int) top_k); // I32 [top_k, B]
            ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, p1_logits, 1, p1_logits->ne[0], B);
            ggml_tensor * sel_unary   = ggml_get_rows(ctx0, logits_rows, sel_cand); // F32 [1, top_k, B]

            ggml_set_output(sel_cand);
            ggml_set_output(sel_unary);
            res->t_dspine_sel_cand  = sel_cand;
            res->t_dspine_sel_unary = sel_unary;
            ggml_build_forward_expand(gf, sel_cand);
            ggml_build_forward_expand(gf, sel_unary);

            if (use_minitail && res->t_dspine_h_raw == nullptr) {
                ggml_set_output(h_raw);
                res->t_dspine_h_raw = h_raw;
                ggml_build_forward_expand(gf, h_raw);
            }
            res->add_input(std::move(inp));
            return;
        }

        ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [B]
        ggml_tensor * p1_out = p1_argmax_local;
        // When shortlist_ids is on host CPU, export the 7 local argmax indices directly (28 B)
        // and map via shortlist_ids on host to avoid an HTP->CPU graph split.
        if (sl_ids != nullptr && !dspine_host_table_readable(sl_ids)) {
            ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0]);
            p1_out = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), B);
        }
        ggml_set_output(p1_out);
        res->t_dspine_tokens = p1_out;
        ggml_build_forward_expand(gf, p1_out);
        res->add_input(std::move(inp));
        return;
    }

    ggml_tensor * p1_argmax_local = ggml_argmax(ctx0, p1_logits); // I32 [B]
    ggml_tensor * p1_argmax = p1_argmax_local;
    if (sl_ids != nullptr) {
        ggml_tensor * sl_2d = ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0]);
        p1_argmax = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, p1_argmax_local), B);
    }

    // Extract top-K_cand candidate local indices per slot (in [0, V_head - 1])
    const int64_t k_eff = std::min<int64_t>(k_cand, p1_logits->ne[0]);
    ggml_tensor * p1_cand_local = ggml_top_k(ctx0, p1_logits, (int) k_eff); // I32 [k_eff, B]
    ggml_tensor * sl_2d = (sl_ids != nullptr)
            ? ggml_reshape_2d(ctx0, sl_ids, 1, sl_ids->ne[0])
            : nullptr;

    // Check whether lm_head_p1's buffer supports GET_ROWS directly (e.g. true on Hexagon HTP tiled
    // Q4_0 and flat CPU buffers; false on CPU_REPACK extra buffer types which only support MUL_MAT).
    auto tensor_supports_get_rows = [](ggml_tensor * w) -> bool {
        if (w == nullptr || w->buffer == nullptr) {
            return w != nullptr;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        if (dev == nullptr) {
            return true;
        }
        ggml_tensor dummy_idx = {};
        dummy_idx.type  = GGML_TYPE_I32;
        dummy_idx.ne[0] = 1; dummy_idx.ne[1] = 1; dummy_idx.ne[2] = 1; dummy_idx.ne[3] = 1;
        dummy_idx.nb[0] = sizeof(int32_t);
        dummy_idx.nb[1] = sizeof(int32_t);
        dummy_idx.nb[2] = sizeof(int32_t);
        dummy_idx.nb[3] = sizeof(int32_t);

        ggml_tensor dummy_op = {};
        dummy_op.op     = GGML_OP_GET_ROWS;
        dummy_op.type   = GGML_TYPE_F32;
        dummy_op.ne[0]  = w->ne[0]; dummy_op.ne[1] = 1; dummy_op.ne[2] = 1; dummy_op.ne[3] = 1;
        dummy_op.nb[0]  = sizeof(float);
        dummy_op.nb[1]  = (size_t) w->ne[0] * sizeof(float);
        dummy_op.nb[2]  = dummy_op.nb[1];
        dummy_op.nb[3]  = dummy_op.nb[1];
        dummy_op.src[0] = w;
        dummy_op.src[1] = &dummy_idx;
        return ggml_backend_dev_supports_op(dev, &dummy_op);
    };

    const bool use_p1_for_tail = (sl_2d != nullptr) && tensor_supports_get_rows(lm_head_p1);
    ggml_tensor * p1_cand_global = nullptr;
    if (sl_2d != nullptr && !use_p1_for_tail) {
        p1_cand_global = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, sl_2d, ggml_reshape_1d(ctx0, p1_cand_local, k_eff * B)),
                k_eff, B);
    }

    // --- 4. CausalTailCorrector Walk (0..tail_steps-1) ---
    // When a shortlist head supports GET_ROWS (e.g. Hexagon HTP tiled Q4_0), all Pass-1 top-K
    // candidate scoring and s > 0 feedback read lm_head_p1 via local indices with zero hops to
    // lm_head_full. When lm_head_p1 is in a MUL_MAT-only buffer (e.g. CPU_REPACK), fall back cleanly
    // to lm_head_full via mapped global IDs.
    const bool use_innov    = (u_spine != nullptr && e_in_last != nullptr);
    const bool tail_has_lm  = (ds.tail_lm_norm != nullptr);
    const bool tail_has_pfx = (ds.tail_pfx_q   != nullptr);
    ggml_tensor * cur_tok   = inp->t_anc_tok; // I32 [1] (global vocab ID)
    ggml_tensor * cur_local = nullptr;        // I32 [1] (local index into lm_head_p1 for s > 0)
    ggml_tensor * w_anc     = tail_has_lm ? ggml_get_rows(ctx0, lm_head_full, inp->t_anc_tok) : nullptr; // [H, 1]
    ggml_tensor * k_hist    = nullptr;        // [tail_hd, s+1, tail_nh]
    ggml_tensor * v_hist    = nullptr;        // [tail_hd, s+1, tail_nh]
    ggml_tensor * out_cat   = nullptr;        // I32 [B]

    for (int32_t s = 0; s < tail_steps; ++s) {
        ggml_tensor * hs = ggml_cont(ctx0, ggml_view_2d(ctx0, h_raw, H, 1, h_raw->nb[1], (size_t) s * h_raw->nb[1]));
        ggml_tensor * e  = (s == 0) ? raw_e_a : ggml_get_rows(ctx0, tok_embd, cur_tok); // [H, 1]

        ggml_tensor * h_base = hs;
        if (use_innov) {
            ggml_tensor * eh     = ggml_cont(ctx0, ggml_view_2d(ctx0, e_in_last, H, 1, e_in_last->nb[1], (size_t) s * e_in_last->nb[1]));
            ggml_tensor * us     = ggml_cont(ctx0, ggml_view_2d(ctx0, u_spine, spine_dim, 1, u_spine->nb[1], (size_t) s * u_spine->nb[1]));
            ggml_tensor * diff_n = build_rms_norm_w(ctx0, ggml_sub(ctx0, e, eh), ds.bridge_innov_norm, eps);
            ggml_tensor * us_n   = build_rms_norm_w(ctx0, us,                    ds.bridge_spine_norm, eps);
            ggml_tensor * in_lat = ggml_silu(ctx0, ggml_mul_mat(ctx0, ds.bridge_innov_down, ggml_concat(ctx0, diff_n, us_n, 0)));
            h_base = ggml_add(ctx0, hs, ggml_mul_mat(ctx0, ds.bridge_innov_up, in_lat));
        }

        ggml_tensor * hn_s = build_rms_norm_w(ctx0, h_base, ds.tail_h_norm,     eps);
        ggml_tensor * en_s = build_rms_norm_w(ctx0, e,      ds.tail_embed_norm, eps);
        ggml_tensor * tcat = nullptr;
        if (tail_has_lm) {
            ggml_tensor * w = (s == 0) ? w_anc
                    : (use_p1_for_tail ? ggml_get_rows(ctx0, lm_head_p1, cur_local)
                                       : ggml_get_rows(ctx0, lm_head_full, cur_tok)); // [H, 1]
            ggml_tensor * wn_s = build_rms_norm_w(ctx0, w, ds.tail_lm_norm, eps);
            tcat = ggml_concat(ctx0, ggml_concat(ctx0, hn_s, en_s, 0), wn_s, 0); // [3*H, 1]
        } else {
            tcat = ggml_concat(ctx0, hn_s, en_s, 0); // [2*H, 1]
        }

        ggml_tensor * sw_act = ggml_swiglu_split(ctx0,
                ggml_mul_mat(ctx0, ds.tail_gate_proj, tcat),
                ggml_mul_mat(ctx0, ds.tail_up_proj, tcat));
        ggml_tensor * sw_del = ggml_mul_mat(ctx0, ds.tail_down_proj, sw_act); // [H, 1]

        ggml_tensor * m_s   = ggml_add(ctx0, h_base, sw_del); // [H, 1]
        ggml_tensor * fin_h = m_s;
        if (tail_has_pfx) {
            ggml_tensor * mn_s = build_rms_norm_w(ctx0, m_s, ds.tail_pfx_norm, eps); // [H, 1]

            ggml_tensor * qt = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_q, mn_s), tail_hd, 1, tail_nh);
            ggml_tensor * kt = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_k, mn_s), tail_hd, 1, tail_nh);
            ggml_tensor * vt = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, ds.tail_pfx_v, mn_s), tail_hd, 1, tail_nh);

            k_hist = k_hist ? ggml_concat(ctx0, k_hist, kt, 1) : kt;
            v_hist = v_hist ? ggml_concat(ctx0, v_hist, vt, 1) : vt;

            ggml_tensor * ao_t = nullptr;
            if (s == 0) {
                ao_t = ggml_reshape_2d(ctx0, vt, H, 1);
            } else {
                const float t_scale = 1.0f / std::sqrt((float) tail_hd); // 0.08838834764831845
                ggml_tensor * sc_t  = ggml_scale(ctx0, ggml_mul_mat(ctx0, k_hist, qt), t_scale); // [s+1, 1, tail_nh]
                ggml_tensor * ab_s  = ggml_cont(ctx0, ggml_view_3d(ctx0, inp->t_tail_alibi, s + 1, 1, tail_nh,
                        inp->t_tail_alibi->nb[1], inp->t_tail_alibi->nb[2], (size_t) s * inp->t_tail_alibi->nb[1]));
                ggml_tensor * p_t   = ggml_soft_max(ctx0, ggml_add(ctx0, sc_t, ab_s)); // [s+1, 1, tail_nh]
                ggml_tensor * vh_t  = ggml_cont(ctx0, ggml_transpose(ctx0, v_hist));   // [s+1, tail_hd, tail_nh]
                ao_t = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, vh_t, p_t), H, 1);
            }

            ggml_tensor * pfx_del = ggml_mul_mat(ctx0, ds.tail_pfx_o, ao_t); // [H, 1]
            fin_h                 = ggml_add(ctx0, m_s, pfx_del);            // [H, 1]
        }

        ggml_tensor * cand_src  = use_p1_for_tail ? lm_head_p1 : lm_head_full;
        ggml_tensor * cand_pool = (sl_2d != nullptr && !use_p1_for_tail) ? p1_cand_global : p1_cand_local;
        ggml_tensor * cids_s    = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, cand_pool, k_eff, 1,
                cand_pool->nb[1], (size_t) s * cand_pool->nb[1]), k_eff); // I32 [k_eff]
        ggml_tensor * cand_w  = ggml_get_rows(ctx0, cand_src, cids_s);    // [H, k_eff]
        ggml_tensor * cand_sc = ggml_mul_mat(ctx0, cand_w, fin_h);        // [k_eff, 1]
        ggml_tensor * best_i  = ggml_argmax(ctx0, cand_sc);               // I32 [1]
        ggml_tensor * best_p  = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, cids_s, 1, k_eff), best_i), 1); // I32 [1]
        ggml_tensor * best_t  = use_p1_for_tail
                ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sl_2d, best_p), 1)
                : best_p; // I32 [1]

        cur_local = use_p1_for_tail ? best_p : nullptr;
        cur_tok   = best_t;
        out_cat   = out_cat ? ggml_concat(ctx0, out_cat, best_t, 0) : best_t;
    }

    // Any remaining slots beyond tail_steps keep Pass-1 argmax (exact match to ablation hook)
    if (tail_steps < (int32_t) B) {
        ggml_tensor * rem = ggml_cont_1d(ctx0,
                ggml_view_1d(ctx0, p1_argmax, B - tail_steps, (size_t) tail_steps * sizeof(int32_t)),
                B - tail_steps);
        out_cat = out_cat ? ggml_concat(ctx0, out_cat, rem, 0) : rem;
    }

    ggml_set_output(out_cat);
    res->t_dspine_tokens = out_cat;
    ggml_build_forward_expand(gf, out_cat);

    res->add_input(std::move(inp));
}

