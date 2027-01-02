#include "htp-fusion-internal.h"
#include "ggml-hexagon-config.h"
#include "htp-kparams.h"
#include "htp/binary-ops.h"
#include "htp/unary-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>

bool fuse_gdn_cpy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_GATED_DELTA_NET || prev.outputs.empty() || prev.outputs.size() > 2) return false;

    const ggml_tensor * gdn_out  = prev.outputs[0];
    const ggml_tensor * cpy_node = cur.node;
    const ggml_tensor * cpy_src  = cur.src0();
    const ggml_tensor * cpy_dst  = cur.dst();

    if (gdn_out->type != GGML_TYPE_F32 || cpy_src->type != GGML_TYPE_F32) return false;
    if ((gdn_out->flags & GGML_TENSOR_FLAG_OUTPUT) || (cpy_node->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;

    const ggml_tensor * v = prev.node->src[2];
    if (!v) return false;

    const int64_t S_v       = v->ne[0];
    const int64_t H         = v->ne[1];
    const int64_t n_tokens  = v->ne[2];
    const int64_t n_seqs    = v->ne[3];
    const int64_t K         = ggml_get_op_params_i32(prev.node, 0);
    const size_t  tail_off  = (size_t) S_v * H * n_tokens * n_seqs * sizeof(float);
    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    if (prev.outputs.size() == 1) {
        if (cpy_dst->type != GGML_TYPE_F32) return false;
        if (cpy_src->op != GGML_OP_VIEW || !htp_same_tensor_data(cpy_src->view_src, gdn_out) ||
            cpy_src->view_offs != tail_off || !ggml_is_contiguous(cpy_src)) {
            return false;
        }
        const bool match_all   = (cpy_dst->ne[2] == n_written);
        const bool match_slot0 = (cpy_dst->ne[2] == 1 && n_written > 1);
        if (cpy_dst->ne[0] != D || cpy_dst->ne[1] != n_seqs || (!match_all && !match_slot0) ||
            !ggml_is_contiguous(cpy_dst)) {
            return false;
        }
        prev.outputs.push_back(cpy_dst);
        prev.fused.push_back(cur.node);
        return true;
    }

    // Second CPY fusion: FP16 rollback snapshot planes 1..n_written-1 -> dsts[2]
    if (prev.outputs[1]->type != GGML_TYPE_F32 || prev.outputs[1]->ne[2] != 1 || n_written <= 1) {
        return false;
    }
    if (cpy_dst->type != GGML_TYPE_F16) return false;

    const size_t snap_src_off = tail_off + (size_t) D * (size_t) n_seqs * sizeof(float);
    if (cpy_src->op != GGML_OP_VIEW || !htp_same_tensor_data(cpy_src->view_src, gdn_out) ||
        cpy_src->view_offs != snap_src_off || !ggml_is_contiguous(cpy_src)) {
        return false;
    }
    const bool shape_flat = (cpy_dst->ne[0] == D && cpy_dst->ne[1] == n_seqs &&
                             cpy_dst->ne[2] == n_written - 1 && cpy_dst->ne[3] == 1);
    const bool shape_sv   = (n_seqs == 1 && cpy_dst->ne[0] == S_v && cpy_dst->ne[1] == S_v * H &&
                             cpy_dst->ne[2] == n_written - 1 && cpy_dst->ne[3] == 1);
    if ((!shape_flat && !shape_sv) || !ggml_are_same_shape(cpy_src, cpy_dst) ||
        !ggml_is_contiguous(cpy_dst)) {
        return false;
    }

    prev.outputs.push_back(cpy_dst);
    prev.fused.push_back(cur.node);
    auto * kp = prev.kparams<htp_gdn_kernel_params>();
    kp->flags |= HTP_GDN_FLAG_FP16_SNAP_OUT;
    return true;
}

bool fuse_ssm_conv_silu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_SSM_CONV) return false;

    auto * kparams = prev.kparams<htp_ssm_conv_kernel_params>();
    if (kparams->silu) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * conv_dst = prev.dst();
    const ggml_tensor * dst      = (cur.node && cur.node->data == cur.dst()->data &&
                                    ggml_nelements(cur.node) == ggml_nelements(cur.dst()) &&
                                    ggml_is_contiguous(cur.node) && ggml_is_contiguous(cur.dst()))
                                   ? cur.node : cur.dst();
    if (!ggml_are_same_layout(conv_dst, dst)) return false;
    const ggml_tensor * in0 = prev.inputs[0];
    const ggml_tensor * in1 = prev.inputs[1];
    const bool direct_overlap_ok =
        (kparams->direct == HTP_SSM_CONV_DIRECT_UNTRANSPOSED) ||
        ((kparams->direct != 0) && (dst->data == in0->data) && (dst->nb[1] == in0->nb[0]));
    if ((!direct_overlap_ok && htp_tensors_overlap(dst, in0)) || htp_tensors_overlap(dst, in1)) return false;
    // In direct==1 mode, op_ssm_conv_f32_direct copies all of src2 (state) into VTCM and flushes
    // dma0 before any HVX worker writes dst, so dst overlapping prev.inputs[2] is safe.
    if (kparams->direct == 0 && prev.inputs.size() > 2 && htp_tensors_overlap(dst, prev.inputs[2])) return false;

    kparams->silu   = 1;
    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    return true;
}

bool fuse_cont_transpose_ssm_conv(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_CPY || cur.opcode != HTP_OP_SSM_CONV) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (!prev.fused.empty() || !cur.fused.empty()) return false;
    if (!prev.node || prev.node->op != GGML_OP_CONT) return false;
    if (prev.inputs.size() != 1 || prev.outputs.size() != 1 || cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * cont_dst = prev.outputs[0];
    if (!cont_dst || !ggml_hexagon_tensor_is_fuseable(cont_dst)) return false;
    if (!htp_same_tensor_data(cur.inputs[0], cont_dst)) return false;

    const ggml_tensor * tr = prev.inputs[0];
    if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->type != GGML_TYPE_F32 || tr->view_offs != 0) return false;
    const ggml_tensor * raw_in = tr->src[0];
    if (!raw_in || raw_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(raw_in)) return false;

    const auto * sk = cur.kparams<htp_ssm_conv_kernel_params>();
    if (sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0 ||
        sk->d_conv != 4u || sk->n_s != 1u || sk->n_t == 0u || sk->n_t > 16u ||
        (sk->d_inner & 31u) != 0u) {
        return false;
    }

    const uint32_t C   = sk->d_inner;
    const uint32_t n_t = sk->n_t;
    if (raw_in->ne[0] != (int64_t) C || raw_in->ne[1] != (int64_t) (3u + n_t) ||
        raw_in->ne[2] != 1 || raw_in->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * kernel = cur.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!kernel || !dst || kernel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(dst)) return false;
    // op_ssm_conv_f32_direct_untransposed synchronizes all threads after src0 DMA completes
    // when dst overlaps raw_in, so only dst/kernel overlap is disallowed.
    if (htp_tensors_overlap(dst, kernel)) return false;

    const uint32_t max_hvx   = htp_session_n_hvx(sess);
    const uint32_t c_blocks  = C / 32u;
    const uint32_t n_hvx     = (std::min)(max_hvx, c_blocks > 0u ? c_blocks : 1u);
    const uint32_t c_per_hvx = hex_round_up((C + n_hvx - 1u) / n_hvx, 32u);
    const size_t   w_raw_b   = hex_round_up((size_t) c_per_hvx * 4u * sizeof(float), 128) + 128;
    const size_t   w_T_b     = hex_round_up((size_t) 4u * c_per_hvx * sizeof(float), 128);
    const size_t   seq_row_b = hex_round_up((size_t) c_per_hvx * sizeof(float), 128);
    const size_t   seq_T_b   = (size_t) (3u + n_t) * seq_row_b;
    const size_t   dst_b     = (size_t) n_t * seq_row_b;
    const size_t   tot_vtcm  = (size_t) n_hvx * (w_raw_b + w_T_b + seq_T_b + dst_b);
    if (tot_vtcm > htp_session_vtcm_size(sess)) return false;

    htp_ssm_conv_kernel_params new_kp = *sk;
    new_kp.n_hvx     = n_hvx;
    new_kp.direct    = HTP_SSM_CONV_DIRECT_UNTRANSPOSED;
    new_kp.vtcm_size = (uint32_t) tot_vtcm;

    const ggml_tensor * cont_node = prev.node;
    prev.opcode = HTP_OP_SSM_CONV;
    prev.node   = cur.node;
    memcpy(prev.params, cur.params, sizeof(prev.params));
    prev.inputs  = { raw_in, kernel };
    prev.outputs = { dst };
    prev.set_kparams(new_kp);
    if (cont_node) prev.fused.push_back(cont_node);
    return true;
}

bool fuse_concat_ssm_conv(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_CONCAT || cur.opcode != HTP_OP_SSM_CONV) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;
    if (prev.inputs.size() != 2 || cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const auto * ck = prev.kparams<htp_concat_kernel_params>();
    const auto * sk = cur.kparams<htp_ssm_conv_kernel_params>();
    if (ck->dim != 0 || sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0) return false;
    if (sk->d_conv != 4 || sk->n_s != 1 || sk->n_t < 16 || (sk->d_inner & 31u) != 0) return false;

    const ggml_tensor * state   = prev.inputs[0];
    const ggml_tensor * x_trans = prev.inputs[1];
    const ggml_tensor * kernel  = cur.inputs[1];
    const ggml_tensor * dst     = cur.dst();
    if (!state || !x_trans || !kernel || !dst) return false;

    if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32 ||
        kernel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t C = sk->d_inner;
    const int64_t T = sk->n_t;
    if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 ||
        !ggml_is_contiguous(state)) {
        return false;
    }
    if (x_trans->ne[0] != T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1) {
        return false;
    }
    // x_trans must be transposed [T, C] backed by contiguous token rows [C, T]
    if (x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const bool inplace_x = (dst->data == x_trans->data) && (dst->nb[1] == x_trans->nb[0]);
    if ((!inplace_x && htp_tensors_overlap(dst, x_trans)) ||
        htp_tensors_overlap(dst, kernel) || htp_tensors_overlap(dst, state)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_raw_b   = ((size_t) C * 4 * sizeof(float) + 127u) & ~127u;
    const size_t w_T_b     = ((size_t) 4 * C * sizeof(float) + 127u) & ~127u;
    const size_t st_raw_b  = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
    const size_t st_T_b    = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
    const size_t row_b     = ((size_t) C * sizeof(float) + 127u) & ~127u;
    const size_t bnd_b     = (n_hvx > 1) ? (size_t) (n_hvx - 1) * 3u * row_b : 0;
    const size_t total_vtcm = (w_raw_b + 128u) + w_T_b + (st_raw_b + 128u) + st_T_b + bnd_b + (size_t) n_hvx * 7u * row_b;
    if (total_vtcm > htp_session_vtcm_size(sess)) {
        return false;
    }

    htp_ssm_conv_kernel_params new_kp = *sk;
    new_kp.n_hvx     = n_hvx;
    new_kp.direct    = 1;
    new_kp.vtcm_size = (uint32_t) total_vtcm;

    prev.opcode  = HTP_OP_SSM_CONV;
    prev.inputs  = { x_trans, kernel, state };
    prev.outputs = { dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.set_kparams(new_kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

void htp_fusion_elide_gdn_get_rows(struct ggml_cgraph * graph) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_GDN_CPY)) {
        return;
    }
    if (!ggml_hexagon_cfg_resolve_q4_gdn_direct_slot()) {
        return;
    }

    for (int i_gdn = 0; i_gdn < graph->n_nodes; ++i_gdn) {
        ggml_tensor * gdn = graph->nodes[i_gdn];
        if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET ||
            (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            gdn->src[6] != nullptr ||
            strstr(gdn->name, "/q4_nf") != nullptr) {
            continue;
        }
        const ggml_tensor * v = gdn->src[2];
        if (!v || v->ne[3] != 1) {
            continue;
        }
        const int64_t S_v = v->ne[0];
        const int64_t H   = v->ne[1];
        if (S_v <= 0 || S_v > 128 || H <= 0) {
            continue;
        }
        const int64_t D = S_v * S_v * H;

        ggml_tensor * state_in = gdn->src[5];
        if (!state_in) {
            continue;
        }

        ggml_tensor * res_node = nullptr;
        ggml_tensor * gr       = nullptr;
        if (state_in->op == GGML_OP_GET_ROWS) {
            gr = state_in;
        } else if (state_in->op == GGML_OP_RESHAPE &&
                   state_in->view_src != nullptr &&
                   state_in->view_offs == 0 &&
                   state_in->view_src->op == GGML_OP_GET_ROWS) {
            res_node = state_in;
            gr       = state_in->view_src;
        } else {
            continue;
        }

        if (res_node != nullptr) {
            if ((res_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                continue;
            }
            int i_res = -1;
            for (int j = i_gdn - 1; j >= 0; --j) {
                if (graph->nodes[j] == res_node) {
                    i_res = j;
                    break;
                }
            }
            if (i_res < 0 || ggml_node_get_use_count(graph, i_res) != 1) {
                continue;
            }
        }

        int i_gr = -1;
        for (int j = i_gdn - 1; j >= 0; --j) {
            if (graph->nodes[j] == gr) {
                i_gr = j;
                break;
            }
        }
        if (i_gr < 0 ||
            (gr->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ggml_node_get_use_count(graph, i_gr) != 1) {
            continue;
        }
        if (gr->type != GGML_TYPE_F32 || gr->ne[0] != D ||
            gr->ne[1] != 1 || gr->ne[2] != 1 || gr->ne[3] != 1 ||
            !ggml_is_contiguous(gr)) {
            continue;
        }

        ggml_tensor * cache_table = gr->src[0];
        ggml_tensor * slot_idx    = gr->src[1];
        if (!cache_table || !slot_idx ||
            cache_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(cache_table) ||
            cache_table->ne[0] != D || cache_table->ne[1] < 1 ||
            cache_table->ne[2] != 1 || cache_table->ne[3] != 1 ||
            cache_table->data == nullptr) {
            continue;
        }
        if (slot_idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(slot_idx) ||
            ggml_nelements(slot_idx) != 1 || slot_idx->data == nullptr) {
            continue;
        }

        ggml_tensor * snap_in = gdn->src[7];
        if (snap_in != nullptr) {
            if (snap_in->type != GGML_TYPE_F16 || !ggml_is_contiguous(snap_in) ||
                snap_in->ne[0] != D || snap_in->ne[1] < 1 ||
                snap_in->ne[2] != 1 || snap_in->ne[3] != 1 ||
                snap_in->data == nullptr) {
                continue;
            }
        }

        bool hazard = false;
        for (int m = i_gr + 1; m < i_gdn; ++m) {
            const ggml_tensor * u = graph->nodes[m];
            if (!u || u == res_node) {
                continue;
            }
            if (ggml_op_is_empty(u->op) || ggml_is_empty(u) || (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (htp_tensors_overlap(u, cache_table) ||
                htp_tensors_overlap(u, slot_idx) ||
                (snap_in && htp_tensors_overlap(u, snap_in)) ||
                htp_tensors_overlap(u, gr)) {
                hazard = true;
                break;
            }
            if (u->op == GGML_OP_CPY && u->src[1] &&
                (htp_tensors_overlap(u->src[1], cache_table) ||
                 htp_tensors_overlap(u->src[1], slot_idx) ||
                 (snap_in && htp_tensors_overlap(u->src[1], snap_in)) ||
                 htp_tensors_overlap(u->src[1], gr))) {
                hazard = true;
                break;
            }
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (u->src[si] && htp_tensors_overlap(u->src[si], gr)) {
                    hazard = true;
                    break;
                }
            }
            if (hazard) {
                break;
            }
        }
        if (hazard) {
            continue;
        }

        for (int si = 0; si < 5; ++si) {
            const ggml_tensor * in = gdn->src[si];
            if (in && (htp_tensors_overlap(in, cache_table) ||
                       htp_tensors_overlap(in, slot_idx) ||
                       (snap_in && htp_tensors_overlap(in, snap_in)))) {
                hazard = true;
                break;
            }
        }
        if (hazard ||
            htp_tensors_overlap(gdn, cache_table) ||
            htp_tensors_overlap(gdn, slot_idx) ||
            (snap_in && htp_tensors_overlap(gdn, snap_in))) {
            continue;
        }

        gr->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        gdn->src[5] = cache_table;
        gdn->src[6] = slot_idx;
    }
}

bool htp_fusion_try_fuse_l2_gdn(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int n_ops,
        const uint32_t * op_flags,
        unsigned int & rm_idx0,
        unsigned int & rm_idx1) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_L2_NORM_GDN)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 2) return false;

    htp_opnode & gdn = ops[n_ops - 1];
    if (gdn.opcode != HTP_OP_GATED_DELTA_NET || op_flags[n_ops - 1] != 0) return false;
    if (gdn.node && strstr(gdn.node->name, "/q4_nf") != nullptr) return false;
    if (gdn.inputs.size() < 6 || gdn.inputs.size() > 8 || gdn.outputs.empty()) return false;

    const auto * kp = gdn.kparams<htp_gdn_kernel_params>();
    const bool readonly_query = (kp->flags & HTP_GDN_FLAG_READONLY_QUERY) != 0;
    if (!readonly_query && n_ops < 3) return false;
    const bool supported_kernel = (kp->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) ||
                                  (kp->kernel_type == HTP_GDN_KERNEL_HVX_RECURRENT && !kp->kda);
    if (!supported_kernel || kp->S_v != 128 || kp->l2_norm_qk != 0) return false;

    const ggml_tensor * gdn_q = gdn.inputs[0];
    const ggml_tensor * gdn_k = gdn.inputs[1];
    if (!gdn_q || !gdn_k) return false;

    int idx_q = -1;
    int idx_k = -1;
    uint32_t mode_q = HTP_GDN_L2_NORM_NONE;
    uint32_t mode_k = HTP_GDN_L2_NORM_NONE;
    const float inv_sqrt_128 = 1.0f / std::sqrt(128.0f);
    auto match_l2_cand = [&](const htp_opnode & cand, uint32_t & mode_out) -> bool {
        if (cand.params[15] != 0 || cand.inputs.size() != 1 || cand.outputs.size() != 1) return false;
        if (cand.node && strstr(cand.node->name, "/q4_nf") != nullptr) return false;
        if (cand.opcode == HTP_OP_L2_NORM && cand.fused.empty()) {
            mode_out = HTP_GDN_L2_NORM_CLAMP;
            return true;
        }
        // Match Qwen3.5 build_gdn_l2_norm(): RMS_NORM(eps/128) + SCALE(1/sqrt(128))
        // previously fused by fuse_rms_norm_scale into HTP_OP_RMS_NORM with params[1] == 1/sqrt(128).
        if (cand.opcode == HTP_OP_RMS_NORM && cand.fused.size() == 1 &&
            cand.fused[0] != nullptr && cand.fused[0]->op == GGML_OP_SCALE) {
            float eps_rms = 0.0f;
            float scale   = 0.0f;
            memcpy(&eps_rms, &cand.params[0], sizeof(float));
            memcpy(&scale,   &cand.params[1], sizeof(float));
            if (std::isfinite(eps_rms) && eps_rms > 0.0f &&
                std::isfinite(eps_rms * 128.0f) && eps_rms * 128.0f > 0.0f &&
                std::isfinite(scale) && std::fabs(scale - inv_sqrt_128) <= 1e-6f) {
                mode_out = HTP_GDN_L2_NORM_RMS_SCALE;
                return true;
            }
        }
        return false;
    };

    const unsigned int min_scan = n_ops > 12u ? (n_ops - 12u) : 0u;
    for (int j = (int) n_ops - 2; j >= (int) min_scan; --j) {
        if (op_flags[j] != 0) continue;
        const htp_opnode & cand = ops[j];
        uint32_t cand_mode = HTP_GDN_L2_NORM_NONE;
        if (!match_l2_cand(cand, cand_mode)) continue;
        const ggml_tensor * dst = cand.outputs[0];
        if (!dst || !ggml_hexagon_tensor_is_fuseable(dst)) continue;
        if (idx_q < 0 && htp_same_tensor_data(dst, gdn_q)) {
            idx_q  = j;
            mode_q = cand_mode;
            if (readonly_query) {
                idx_k  = j;
                mode_k = cand_mode;
                break;
            }
        } else if (idx_k < 0 && htp_same_tensor_data(dst, gdn_k)) {
            idx_k  = j;
            mode_k = cand_mode;
        }
        if (idx_q >= 0 && idx_k >= 0) break;
    }
    if (idx_q < 0 || idx_k < 0 || (!readonly_query && idx_q == idx_k) || mode_q != mode_k) return false;
    if (ops[idx_q].params[0] != ops[idx_k].params[0]) return false;
    if (mode_q == HTP_GDN_L2_NORM_RMS_SCALE && ops[idx_q].params[1] != ops[idx_k].params[1]) return false;

    const ggml_tensor * q_raw = ops[idx_q].inputs[0];
    const ggml_tensor * k_raw = readonly_query ? gdn_k : ops[idx_k].inputs[0];
    const ggml_tensor * q_dst = ops[idx_q].outputs[0];
    const ggml_tensor * k_dst = readonly_query ? q_dst : ops[idx_k].outputs[0];
    if (!q_raw || !k_raw || !q_dst || !k_dst) return false;

    if (q_raw->type != GGML_TYPE_F32 || (!readonly_query && k_raw->type != GGML_TYPE_F32)) return false;
    if (!ggml_are_same_shape(q_raw, gdn_q) || (!readonly_query && !ggml_are_same_shape(k_raw, gdn_k))) return false;
    if (!ggml_are_same_stride(q_dst, gdn_q) || (!readonly_query && !ggml_are_same_stride(k_dst, gdn_k))) return false;
    if (q_raw->nb[0] != sizeof(float) || (!readonly_query && k_raw->nb[0] != sizeof(float))) return false;
    if (q_raw->nb[1] != 128u * sizeof(float) || (!readonly_query && k_raw->nb[1] != 128u * sizeof(float))) return false;
    if (q_raw->nb[2] >= (1u << 24) || (!readonly_query && k_raw->nb[2] >= (1u << 24))) return false;

    const unsigned int first_rm = (unsigned int) std::min(idx_q, idx_k);
    const unsigned int second_rm = (unsigned int) std::max(idx_q, idx_k);

    for (unsigned int m = first_rm + 1; m < n_ops - 1; ++m) {
        if (m == second_rm) continue;
        for (const auto * in : ops[m].inputs) {
            if (!in) continue;
            if (htp_tensors_overlap(in, q_dst) || (!readonly_query && htp_tensors_overlap(in, k_dst))) return false;
        }
        for (const auto * out : ops[m].outputs) {
            if (!out) continue;
            if (htp_tensors_overlap(out, q_raw) || (!readonly_query && htp_tensors_overlap(out, k_raw)) ||
                htp_tensors_overlap(out, q_dst) || (!readonly_query && htp_tensors_overlap(out, k_dst))) {
                return false;
            }
        }
    }

    for (const auto * out : gdn.outputs) {
        if (!out) continue;
        if (htp_tensors_overlap(out, q_raw) || (!readonly_query && htp_tensors_overlap(out, k_raw))) return false;
    }

    htp_gdn_kernel_params new_kp = *kp;
    new_kp.l2_norm_qk = mode_q;
    float eps_param = 0.0f;
    memcpy(&eps_param, &ops[idx_q].params[0], sizeof(float));
    new_kp.l2_eps = (mode_q == HTP_GDN_L2_NORM_RMS_SCALE) ? (eps_param * 128.0f) : eps_param;

    gdn.inputs[0] = q_raw;
    if (!readonly_query) {
        gdn.inputs[1] = k_raw;
    }
    gdn.set_kparams(new_kp);
    if (ops[idx_q].node) gdn.fused.push_back(ops[idx_q].node);
    for (const auto * f : ops[idx_q].fused) gdn.fused.push_back(f);
    if (!readonly_query) {
        if (ops[idx_k].node) gdn.fused.push_back(ops[idx_k].node);
        for (const auto * f : ops[idx_k].fused) gdn.fused.push_back(f);
    }

    rm_idx0 = first_rm;
    rm_idx1 = second_rm;
    return true;
}

// Fuse non-adjacent CONCAT + CPY(last 3 cols -> conv_state_update) + ... + SSM_CONV(+SILU)
// into a single direct SSM_CONV(+SILU) op with dsts[1] = conv_state_update.
// Matches Qwen3.5 / Sage-A1.5 prefill where CPY(conv_state_last) and SCALE(cache_s) sit
// between CONCAT and SSM_CONV.
bool htp_fusion_try_fuse_concat_cpy_ssm_conv(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int n_ops,
        const uint32_t * op_flags,
        unsigned int & rm_idx0,
        unsigned int & rm_idx1) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 3) return false;

    htp_opnode & conv = ops[n_ops - 1];
    if (conv.opcode != HTP_OP_SSM_CONV || op_flags[n_ops - 1] != 0) return false;
    if (conv.node && strstr(conv.node->name, "/q4_nf") != nullptr) return false;
    if (conv.inputs.size() != 2 || conv.outputs.size() != 1) return false;

    const auto * sk = conv.kparams<htp_ssm_conv_kernel_params>();
    if (sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0 ||
        sk->d_conv != 4 || sk->n_s != 1 || sk->n_t < 1 || (sk->d_inner & 31u) != 0) {
        return false;
    }

    const ggml_tensor * conv_in = conv.inputs[0];
    const ggml_tensor * kernel  = conv.inputs[1];
    const ggml_tensor * dst     = conv.outputs[0];
    if (!conv_in || !kernel || !dst) return false;
    if (kernel->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(dst)) return false;

    const int64_t C = sk->d_inner;
    const int64_t T = sk->n_t;

    int idx_cat = -1;
    const unsigned int min_scan = n_ops > 8u ? (n_ops - 8u) : 0u;
    for (int j = (int) n_ops - 2; j >= (int) min_scan; --j) {
        const htp_opnode & cand = ops[j];
        if (cand.opcode != HTP_OP_CONCAT || op_flags[j] != 0 || !cand.fused.empty()) continue;
        if (cand.inputs.size() != 2 || cand.outputs.size() != 1) continue;
        if (cand.node && strstr(cand.node->name, "/q4_nf") != nullptr) continue;
        const auto * ck = cand.kparams<htp_concat_kernel_params>();
        if (ck->dim != 0) continue;
        const ggml_tensor * cat_dst = cand.outputs[0];
        if (!cat_dst || !ggml_hexagon_tensor_is_fuseable(cat_dst)) continue;
        if (htp_same_tensor_data(cat_dst, conv_in)) {
            idx_cat = j;
            break;
        }
    }
    if (idx_cat < 0) return false;

    const ggml_tensor * state   = ops[idx_cat].inputs[0];
    const ggml_tensor * x_trans = ops[idx_cat].inputs[1];
    const ggml_tensor * cat_dst = ops[idx_cat].outputs[0];
    if (!state || !x_trans || !cat_dst) return false;
    if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32) return false;
    if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 || !ggml_is_contiguous(state)) {
        return false;
    }
    if (x_trans->ne[0] != T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1) {
        return false;
    }
    if (x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
        return false;
    }

    int idx_cpy = -1;
    for (unsigned int j = (unsigned int) idx_cat + 1; j < n_ops - 1; ++j) {
        const htp_opnode & cand = ops[j];
        if (cand.opcode != HTP_OP_CPY || op_flags[j] != 0 || !cand.fused.empty() || !cand.node || cand.node->op != GGML_OP_CPY) continue;
        if (cand.inputs.size() != 2 || cand.outputs.size() != 1) continue;
        if (strstr(cand.node->name, "/q4_nf") != nullptr) continue;
        const ggml_tensor * cpy_src = cand.inputs[0];
        const ggml_tensor * cpy_dst = cand.outputs[0];
        if (!cpy_src || !cpy_dst) continue;
        if (cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32) continue;
        if (cpy_src->ne[0] != 3 || cpy_src->ne[1] != C || cpy_src->ne[2] != 1 || cpy_src->ne[3] != 1) continue;
        if (cpy_src->nb[0] != sizeof(float) || cpy_src->nb[1] != cat_dst->nb[1]) continue;
        if ((uintptr_t) cpy_src->data != (uintptr_t) cat_dst->data + (size_t) T * sizeof(float)) continue;
        if (ggml_nelements(cpy_dst) != 3 * C || !ggml_is_contiguous(cpy_dst)) continue;
        idx_cpy = (int) j;
        break;
    }
    if (idx_cpy < 0) return false;

    const ggml_tensor * cpy_dst = ops[idx_cpy].outputs[0];
    const bool inplace_x = (dst->data == x_trans->data) && (dst->nb[1] == x_trans->nb[0]);
    // In direct==1 mode, op_ssm_conv_f32_direct copies all of src2 (state) into VTCM and flushes
    // dma0 before any HVX worker writes dst or dsts[1]. In direct==2 mode, op_ssm_conv_f32_direct_snap
    // synchronizes all HVX workers via dma_in_done barrier when dst/dst_snap overlaps src0/src2.
    const bool use_channel_parallel = (T < 16);
    if ((!inplace_x && htp_tensors_overlap(dst, x_trans)) ||
        htp_tensors_overlap(dst, kernel) ||
        htp_tensors_overlap(cpy_dst, dst) || htp_tensors_overlap(cpy_dst, x_trans) ||
        htp_tensors_overlap(cpy_dst, kernel)) {
        return false;
    }

    // Verify no intervening op reads/writes cat_dst or cpy_dst, or overwrites our inputs.
    for (unsigned int m = (unsigned int) idx_cat + 1; m < n_ops - 1; ++m) {
        if ((int) m == idx_cpy) continue;
        for (const auto * in : ops[m].inputs) {
            if (!in) continue;
            if (htp_tensors_overlap(in, cat_dst) || htp_tensors_overlap(in, cpy_dst)) return false;
        }
        for (const auto * out : ops[m].outputs) {
            if (!out) continue;
            if (htp_tensors_overlap(out, cat_dst) || htp_tensors_overlap(out, cpy_dst) ||
                htp_tensors_overlap(out, x_trans) || htp_tensors_overlap(out, state) ||
                htp_tensors_overlap(out, kernel)) {
                return false;
            }
        }
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    htp_ssm_conv_kernel_params new_kp = *sk;
    if (use_channel_parallel) {
        // 1 <= T <= 15 (single-token decode & short verify): route through channel-parallel
        // op_ssm_conv_f32_direct_snap (direct == 2u, snap_slots == 1) across all HVX threads.
        const uint32_t n_hvx     = std::max<uint32_t>(1u, std::min<uint32_t>(max_hvx > 0 ? max_hvx : 1u, (uint32_t) (C / 32)));
        const uint32_t c_per_hvx = (uint32_t) ((((size_t) C + n_hvx - 1u) / n_hvx + 31u) & ~31u);
        const size_t w_raw_b     = (((size_t) c_per_hvx * 4u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t w_T_b       = ((size_t) 4u * c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t st_raw_b    = (((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t seq_row_b   = ((size_t) c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t seq_T_b     = (size_t) (3u + T) * seq_row_b;
        const size_t dst_b       = (size_t) T * seq_row_b;
        const size_t snap_b      = ((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u;
        const size_t total_vtcm  = (size_t) n_hvx * (w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b);
        if (total_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }
        new_kp.n_hvx       = n_hvx;
        new_kp.direct      = 2u;
        new_kp.snap_slots  = 1u;
        new_kp.snap_stride = 0u;
        new_kp.vtcm_size   = (uint32_t) total_vtcm;
    } else {
        const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
        const size_t w_raw_b   = ((size_t) C * 4 * sizeof(float) + 127u) & ~127u;
        const size_t w_T_b     = ((size_t) 4 * C * sizeof(float) + 127u) & ~127u;
        const size_t st_raw_b  = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
        const size_t st_T_b    = ((size_t) 3 * C * sizeof(float) + 127u) & ~127u;
        const size_t row_b     = ((size_t) C * sizeof(float) + 127u) & ~127u;
        const size_t bnd_b     = (n_hvx > 1) ? (size_t) (n_hvx - 1) * 3u * row_b : 0;
        const size_t total_vtcm = (w_raw_b + 128u) + w_T_b + (st_raw_b + 128u) + st_T_b + bnd_b + (size_t) n_hvx * 7u * row_b;
        if (total_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }
        new_kp.n_hvx     = n_hvx;
        new_kp.direct    = 1;
        new_kp.vtcm_size = (uint32_t) total_vtcm;
    }

    conv.inputs  = { x_trans, kernel, state };
    conv.outputs = { dst, cpy_dst };
    conv.set_kparams(new_kp);
    if (ops[idx_cat].node) conv.fused.push_back(ops[idx_cat].node);
    if (ops[idx_cpy].node) conv.fused.push_back(ops[idx_cpy].node);

    rm_idx0 = (unsigned int) idx_cat;
    rm_idx1 = (unsigned int) idx_cpy;
    return true;
}

static bool htp_fusion_try_fuse_conv_snap_tree(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (n_ops < 9) return false;

    const unsigned int max_back = std::min<unsigned int>(n_ops, 27u);
    for (unsigned int back = 9; back <= max_back; back += 3) {
        const unsigned int base = n_ops - back;
        if (ops[base].opcode != HTP_OP_CONCAT || ops[base + 1].opcode != HTP_OP_SSM_CONV) {
            continue;
        }
        const auto * ck = ops[base].kparams<htp_concat_kernel_params>();
        const auto * sk = ops[base + 1].kparams<htp_ssm_conv_kernel_params>();
        if ((sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) == 0) {
            continue;
        }
        if (ck->dim != 0 || sk->direct != 0 || sk->d_conv != 4 || sk->n_s != 1 || (sk->d_inner & 31u) != 0) {
            return false;
        }
        const uint32_t T = sk->n_t;
        if (T < 2 || T > 8 || back != 3u + 3u * T) {
            return false;
        }

        for (unsigned int k = base; k < n_ops; ++k) {
            if (op_flags[k] != 0) return false;
            if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
        }

        if (ops[base].inputs.size() != 2 || ops[base].outputs.size() != 1 ||
            ops[base + 1].inputs.size() != 2 || ops[base + 1].outputs.size() != 1) {
            return false;
        }

        const ggml_tensor * state      = ops[base].inputs[0];
        const ggml_tensor * x_trans    = ops[base].inputs[1];
        const ggml_tensor * conv_input = ops[base].dst();
        const ggml_tensor * kernel     = ops[base + 1].inputs[1];
        const ggml_tensor * conv_dst   = ops[base + 1].dst();
        if (!state || !x_trans || !conv_input || !kernel || !conv_dst) return false;
        if (ops[base + 1].inputs[0] != conv_input) return false;
        if (!ggml_hexagon_tensor_is_fuseable(conv_input)) return false;

        const int64_t C = sk->d_inner;
        if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32 ||
            conv_input->type != GGML_TYPE_F32 || kernel->type != GGML_TYPE_F32 ||
            conv_dst->type != GGML_TYPE_F32) {
            return false;
        }
        if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 ||
            !ggml_is_contiguous(state)) {
            return false;
        }
        if (x_trans->ne[0] != (int64_t) T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1 ||
            x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
            return false;
        }
        if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(conv_dst)) {
            return false;
        }
        if (conv_dst->ne[0] != C || conv_dst->ne[1] != (int64_t) T || conv_dst->ne[2] != 1 || conv_dst->ne[3] != 1) {
            return false;
        }

        // ops[base + 2]: tokens_all = CONT(TRANSPOSE(conv_input)) -> [C, 3 + T, 1, 1]
        const htp_opnode & tr_cont_op = ops[base + 2u];
        if (tr_cont_op.opcode != HTP_OP_CPY || !tr_cont_op.node || tr_cont_op.node->op != GGML_OP_CONT ||
            tr_cont_op.inputs.size() != 1 || tr_cont_op.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * tr_in      = tr_cont_op.src0();
        const ggml_tensor * tokens_all = tr_cont_op.dst();
        if (!tr_in || !tokens_all || tr_in->op != GGML_OP_TRANSPOSE || tr_in->view_src != conv_input ||
            tr_in->view_offs != 0 || tokens_all->type != GGML_TYPE_F32 || !ggml_is_contiguous(tokens_all) ||
            !ggml_hexagon_tensor_is_fuseable(tokens_all) ||
            tokens_all->ne[0] != C || tokens_all->ne[1] != (int64_t) (3u + T) ||
            tokens_all->ne[2] != 1 || tokens_all->ne[3] != 1) {
            return false;
        }

        const ggml_tensor * snap_dst0 = nullptr;
        const ggml_tensor * idx_base  = nullptr;
        size_t snap_stride = 0;
        const size_t st_bytes = (size_t) 3 * (size_t) C * sizeof(float);
        for (uint32_t t = 0; t < T; ++t) {
            const htp_opnode & gr_op   = ops[base + 3u + 3u * t + 0u];
            const htp_opnode & cont_op = ops[base + 3u + 3u * t + 1u];
            const htp_opnode & cpy_op  = ops[base + 3u + 3u * t + 2u];
            if (gr_op.opcode   != HTP_OP_GET_ROWS || !gr_op.node   || gr_op.node->op   != GGML_OP_GET_ROWS) return false;
            if (cont_op.opcode != HTP_OP_CPY      || !cont_op.node || cont_op.node->op != GGML_OP_CONT)     return false;
            if (cpy_op.opcode  != HTP_OP_CPY      || !cpy_op.node  || cpy_op.node->op  != GGML_OP_CPY)      return false;
            if (gr_op.inputs.size() != 2 || gr_op.outputs.size() != 1 ||
                cont_op.inputs.size() != 1 || cont_op.outputs.size() != 1 ||
                cpy_op.inputs.size() != 2 || cpy_op.outputs.size() != 1) {
                return false;
            }

            if (gr_op.inputs[0] != tokens_all) return false;
            const ggml_tensor * sidx      = gr_op.inputs[1];
            const ggml_tensor * snap_rows = gr_op.dst();
            if (!sidx || !snap_rows || sidx->type != GGML_TYPE_I32 || !ggml_is_contiguous(sidx) ||
                sidx->ne[0] != 3 || sidx->ne[1] != 1 || sidx->ne[2] != 1 || sidx->ne[3] != 1) {
                return false;
            }
            if (sidx->op != GGML_OP_VIEW || !sidx->view_src ||
                strncmp(sidx->view_src->name, "conv_tree_snap_idx", 18) != 0 ||
                sidx->view_src->type != GGML_TYPE_I32 || sidx->view_src->ne[0] != (int64_t) (3u * T) ||
                sidx->view_offs != (size_t) (t * 3u) * sizeof(int32_t)) {
                return false;
            }
            if (t == 0) {
                idx_base = sidx->view_src;
            } else if (sidx->view_src != idx_base) {
                return false;
            }
            if (snap_rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(snap_rows) ||
                !ggml_hexagon_tensor_is_fuseable(snap_rows) ||
                snap_rows->ne[0] != C || snap_rows->ne[1] != 3 || snap_rows->ne[2] != 1 || snap_rows->ne[3] != 1) {
                return false;
            }

            const ggml_tensor * tr_snap = cont_op.src0();
            const ggml_tensor * snap_t  = cont_op.dst();
            if (!tr_snap || !snap_t || tr_snap->op != GGML_OP_TRANSPOSE || tr_snap->view_src != snap_rows ||
                tr_snap->view_offs != 0 || snap_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(snap_t) ||
                !ggml_hexagon_tensor_is_fuseable(snap_t) ||
                snap_t->ne[0] != 3 || snap_t->ne[1] != C || snap_t->ne[2] != 1 || snap_t->ne[3] != 1) {
                return false;
            }

            const ggml_tensor * cpy_src = cpy_op.src0();
            const ggml_tensor * cpy_dst = cpy_op.dst();
            if (!cpy_src || !cpy_dst || !htp_same_tensor_data(cpy_src, snap_t) ||
                cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(cpy_dst) || (size_t) ggml_nelements(cpy_dst) != (size_t) 3u * (size_t) C) {
                return false;
            }

            if (t == 0) {
                snap_dst0 = cpy_dst;
            } else {
                const uint8_t * base_ptr = (const uint8_t *) snap_dst0->data;
                const uint8_t * cur_ptr  = (const uint8_t *) cpy_dst->data;
                if (cur_ptr <= base_ptr) return false;
                if (t == 1) {
                    snap_stride = (size_t) (cur_ptr - base_ptr);
                    if (snap_stride < st_bytes || snap_stride > 0xffffffffu) return false;
                } else {
                    if ((size_t) (cur_ptr - base_ptr) != (size_t) t * snap_stride) return false;
                }
            }
        }

        const bool snap_inplace_x = (conv_dst->data == x_trans->data) && (conv_dst->nb[1] == x_trans->nb[0]);
        if ((!snap_inplace_x && htp_tensors_overlap(conv_dst, x_trans)) || htp_tensors_overlap(conv_dst, kernel) ||
            htp_tensors_overlap(conv_dst, state)) {
            return false;
        }
        const uintptr_t snap_lo = (uintptr_t) snap_dst0->data;
        const uintptr_t snap_hi = snap_lo + (size_t) (T - 1u) * snap_stride + st_bytes;
        auto range_overlaps = [&](const ggml_tensor * t_chk) {
            const uintptr_t t_lo = (uintptr_t) t_chk->data;
            const uintptr_t t_hi = t_lo + ggml_nbytes(t_chk);
            return snap_lo < t_hi && t_lo < snap_hi;
        };
        if (range_overlaps(conv_dst) || range_overlaps(x_trans) || range_overlaps(kernel)) {
            return false;
        }

        const uint32_t max_hvx   = htp_session_n_hvx(sess);
        const uint32_t n_hvx     = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, C / 32);
        const uint32_t c_per_hvx = (uint32_t) ((((size_t) C + n_hvx - 1u) / n_hvx + 31u) & ~31u);
        const size_t w_raw_b    = (((size_t) c_per_hvx * 4u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t w_T_b      = ((size_t) 4u * c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t st_raw_b   = (((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t seq_row_b  = ((size_t) c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t seq_T_b    = (size_t) (3u + T) * seq_row_b;
        const size_t dst_b      = (size_t) T * seq_row_b;
        const size_t snap_b     = ((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u;
        const size_t total_vtcm = (size_t) n_hvx * (w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b);
        if (total_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }

        htp_ssm_conv_kernel_params new_kp = *sk;
        new_kp.n_hvx       = n_hvx;
        new_kp.direct      = 2u;
        new_kp.snap_slots  = T;
        new_kp.snap_stride = (uint32_t) snap_stride;
        new_kp.vtcm_size   = (uint32_t) total_vtcm;

        ops[base].opcode  = HTP_OP_SSM_CONV;
        ops[base].inputs  = { x_trans, kernel, state };
        ops[base].outputs = { conv_dst, snap_dst0 };
        memset(ops[base].params, 0, sizeof(ops[base].params));
        ops[base].set_kparams(new_kp);
        for (unsigned int k = base + 1; k < n_ops; ++k) {
            if (ops[k].node && ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                ops[base].fused.push_back(ops[k].node);
            }
            for (const auto * f : ops[k].fused) {
                if (ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                    ops[base].fused.push_back(f);
                }
            }
        }
        n_ops = base + 1;
        return true;
    }

    return false;
}

bool htp_fusion_try_fuse_conv_snap(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 6) return false;

    if (htp_fusion_try_fuse_conv_snap_tree(sess, ops, n_ops, op_flags)) {
        return true;
    }

    const unsigned int max_back = std::min<unsigned int>(n_ops, 34u);
    for (unsigned int back = 6; back <= max_back; back += 2) {
        const unsigned int base = n_ops - back;
        if (ops[base].opcode != HTP_OP_CONCAT || ops[base + 1].opcode != HTP_OP_SSM_CONV) {
            continue;
        }
        const auto * ck = ops[base].kparams<htp_concat_kernel_params>();
        const auto * sk = ops[base + 1].kparams<htp_ssm_conv_kernel_params>();
        if (ck->dim != 0 || sk->direct != 0 || (sk->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0 ||
            sk->d_conv != 4 || sk->n_s != 1 || (sk->d_inner & 31u) != 0) {
            return false;
        }
        const uint32_t T = sk->n_t;
        if (T < 2 || T > 15 || back != 2u + 2u * T) {
            return false;
        }

        for (unsigned int k = base; k < n_ops; ++k) {
            if (op_flags[k] != 0) return false;
            if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
        }

        if (ops[base].inputs.size() != 2 || ops[base].outputs.size() != 1 ||
            ops[base + 1].inputs.size() != 2 || ops[base + 1].outputs.size() != 1) {
            return false;
        }

        const ggml_tensor * state      = ops[base].inputs[0];
        const ggml_tensor * x_trans    = ops[base].inputs[1];
        const ggml_tensor * conv_input = ops[base].dst();
        const ggml_tensor * kernel     = ops[base + 1].inputs[1];
        const ggml_tensor * conv_dst   = ops[base + 1].dst();
        if (!state || !x_trans || !conv_input || !kernel || !conv_dst) return false;
        if (ops[base + 1].inputs[0] != conv_input) return false;
        if (!ggml_hexagon_tensor_is_fuseable(conv_input)) return false;

        const int64_t C = sk->d_inner;
        if (state->type != GGML_TYPE_F32 || x_trans->type != GGML_TYPE_F32 ||
            conv_input->type != GGML_TYPE_F32 || kernel->type != GGML_TYPE_F32 ||
            conv_dst->type != GGML_TYPE_F32) {
            return false;
        }
        if (state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 ||
            !ggml_is_contiguous(state)) {
            return false;
        }
        if (x_trans->ne[0] != (int64_t) T || x_trans->ne[1] != C || x_trans->ne[2] != 1 || x_trans->ne[3] != 1 ||
            x_trans->nb[1] != sizeof(float) || x_trans->nb[0] < (size_t) C * sizeof(float)) {
            return false;
        }
        if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(conv_dst)) {
            return false;
        }
        if (conv_dst->ne[0] != C || conv_dst->ne[1] != (int64_t) T || conv_dst->ne[2] != 1 || conv_dst->ne[3] != 1) {
            return false;
        }

        const ggml_tensor * snap_dst0 = nullptr;
        size_t snap_stride = 0;
        const size_t st_bytes = (size_t) 3 * (size_t) C * sizeof(float);
        for (uint32_t s = 0; s < T; ++s) {
            const htp_opnode & cont_op = ops[base + 2u + 2u * s];
            const htp_opnode & cpy_op  = ops[base + 3u + 2u * s];
            if (cont_op.opcode != HTP_OP_CPY || !cont_op.node || cont_op.node->op != GGML_OP_CONT) return false;
            if (cpy_op.opcode  != HTP_OP_CPY || !cpy_op.node  || cpy_op.node->op  != GGML_OP_CPY)  return false;
            if (cont_op.inputs.size() != 1 || cont_op.outputs.size() != 1 ||
                cpy_op.inputs.size()  != 2 || cpy_op.outputs.size()  != 1) return false;

            const ggml_tensor * cont_src = cont_op.src0();
            const ggml_tensor * tmp      = cont_op.dst();
            const ggml_tensor * cpy_dst  = cpy_op.dst();
            if (!cont_src || !tmp || !cpy_dst || cpy_op.src0() != tmp) return false;
            if (cont_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32) return false;
            if (cont_src->ne[0] != 3 || cont_src->ne[1] != C || cont_src->ne[2] != 1 || cont_src->ne[3] != 1) return false;
            if (cont_src->nb[0] != sizeof(float) || cont_src->nb[1] != conv_input->nb[1]) return false;
            const uint8_t * expected_src = (const uint8_t *) conv_input->data + (size_t) (T - s) * sizeof(float);
            if ((const uint8_t *) cont_src->data != expected_src) return false;
            if (!ggml_is_contiguous(cpy_dst) || (size_t) ggml_nelements(cpy_dst) != (size_t) 3 * (size_t) C) return false;

            if (s == 0) {
                snap_dst0 = cpy_dst;
            } else {
                const uint8_t * base_ptr = (const uint8_t *) snap_dst0->data;
                const uint8_t * cur_ptr  = (const uint8_t *) cpy_dst->data;
                if (cur_ptr <= base_ptr) return false;
                if (s == 1) {
                    snap_stride = (size_t) (cur_ptr - base_ptr);
                    if (snap_stride < st_bytes || snap_stride > 0xffffffffu) return false;
                } else {
                    if ((size_t) (cur_ptr - base_ptr) != (size_t) s * snap_stride) return false;
                }
            }
        }

        const bool snap_inplace_x = (conv_dst->data == x_trans->data) && (conv_dst->nb[1] == x_trans->nb[0]);
        if ((!snap_inplace_x && htp_tensors_overlap(conv_dst, x_trans)) || htp_tensors_overlap(conv_dst, kernel) ||
            htp_tensors_overlap(conv_dst, state)) {
            return false;
        }
        // Check snap_dst range does not overlap conv_dst, x_trans, or kernel
        const uintptr_t snap_lo = (uintptr_t) snap_dst0->data;
        const uintptr_t snap_hi = snap_lo + (size_t) (T - 1u) * snap_stride + st_bytes;
        auto range_overlaps = [&](const ggml_tensor * t) {
            const uintptr_t t_lo = (uintptr_t) t->data;
            const uintptr_t t_hi = t_lo + ggml_nbytes(t);
            return snap_lo < t_hi && t_lo < snap_hi;
        };
        if (range_overlaps(conv_dst) || range_overlaps(x_trans) || range_overlaps(kernel)) {
            return false;
        }

        const uint32_t max_hvx   = htp_session_n_hvx(sess);
        const uint32_t n_hvx     = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, C / 32);
        const uint32_t c_per_hvx = (uint32_t) ((((size_t) C + n_hvx - 1u) / n_hvx + 31u) & ~31u);
        const size_t w_raw_b    = (((size_t) c_per_hvx * 4u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t w_T_b      = ((size_t) 4u * c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t st_raw_b   = (((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u) + 128u;
        const size_t seq_row_b  = ((size_t) c_per_hvx * sizeof(float) + 127u) & ~127u;
        const size_t seq_T_b    = (size_t) (3u + T) * seq_row_b;
        const size_t dst_b      = (size_t) T * seq_row_b;
        const size_t snap_b     = ((size_t) c_per_hvx * 3u * sizeof(float) + 127u) & ~127u;
        const size_t total_vtcm = (size_t) n_hvx * (w_raw_b + w_T_b + st_raw_b + seq_T_b + dst_b + 2u * snap_b);
        if (total_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }

        htp_ssm_conv_kernel_params new_kp = *sk;
        new_kp.n_hvx       = n_hvx;
        new_kp.direct      = 2u;
        new_kp.snap_slots  = T;
        new_kp.snap_stride = (uint32_t) snap_stride;
        new_kp.vtcm_size   = (uint32_t) total_vtcm;

        ops[base].opcode  = HTP_OP_SSM_CONV;
        ops[base].inputs  = { x_trans, kernel, state };
        ops[base].outputs = { conv_dst, snap_dst0 };
        memset(ops[base].params, 0, sizeof(ops[base].params));
        ops[base].set_kparams(new_kp);
        for (unsigned int k = base + 1; k < n_ops; ++k) {
            if (ops[k].node) {
                ops[base].fused.push_back(ops[k].node);
            }
            for (const auto * f : ops[k].fused) {
                ops[base].fused.push_back(f);
            }
        }
        n_ops = base + 1;
        return true;
    }

    return false;
}

bool htp_fusion_try_fuse_dflash2_conv(const struct ggml_hexagon_session * sess, struct htp_opnode * ops, unsigned int & n_ops, const uint32_t * op_flags) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_DFLASH2_CONV)) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 7) return false;

    const htp_opnode & last_op = ops[n_ops - 1];
    if (last_op.opcode != HTP_OP_ADD || last_op.params[15] != HTP_BINARY_VARIANT_NONE ||
        last_op.outputs.size() != 1) {
        return false;
    }

    bool fused_add_nx = false;
    unsigned int tap_base = 0;
    if (last_op.inputs.size() == 3) {
        fused_add_nx = true;
        tap_base = n_ops - 6;
    } else if (last_op.inputs.size() == 2) {
        if (n_ops < 8) return false;
        tap_base = n_ops - 7;
    } else {
        return false;
    }

    const htp_opnode & op_fill   = ops[tap_base + 0];
    const htp_opnode & op_concat = ops[tap_base + 1];
    const htp_opnode & op_m_base = ops[tap_base + 2];
    const htp_opnode & op_cont   = ops[tap_base + 3];
    const htp_opnode & op_m_dyn  = ops[tap_base + 4];

    if (op_fill.opcode != HTP_OP_FILL || !op_fill.node || op_fill.node->op != GGML_OP_FILL ||
        op_fill.outputs.size() != 1) {
        return false;
    }
    float fill_val = 1.0f;
    memcpy(&fill_val, &op_fill.params[0], sizeof(float));
    if (fill_val != 0.0f) {
        return false;
    }

    const ggml_tensor * zeros = op_fill.dst();
    if (!zeros || zeros->type != GGML_TYPE_F32 || !ggml_is_contiguous(zeros) ||
        zeros->ne[3] != 1 || !ggml_hexagon_tensor_is_fuseable(zeros)) {
        return false;
    }

    const int64_t H        = zeros->ne[0];
    const int64_t tap      = zeros->ne[1];
    const int64_t n_blocks = zeros->ne[2];
    if (H <= 0 || (H & 31) != 0 || tap < 1 || tap >= HTP_DFLASH2_CONV_MAX_KERNEL || n_blocks < 1) {
        return false;
    }

    if (op_concat.opcode != HTP_OP_CONCAT || !op_concat.node || op_concat.node->op != GGML_OP_CONCAT ||
        op_concat.params[0] != 1 || op_concat.inputs.size() != 2 || op_concat.outputs.size() != 1) {
        return false;
    }
    if (!htp_same_tensor_data(op_concat.inputs[0], zeros)) {
        return false;
    }
    const ggml_tensor * prev_view = op_concat.inputs[1];
    const ggml_tensor * val_t     = op_concat.dst();
    if (!prev_view || !val_t || prev_view->type != GGML_TYPE_F32 || val_t->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(val_t) || !ggml_hexagon_tensor_is_fuseable(val_t)) {
        return false;
    }
    const int64_t block_size = val_t->ne[1];
    if (val_t->ne[0] != H || block_size <= tap || val_t->ne[2] != n_blocks || val_t->ne[3] != 1) {
        return false;
    }
    if (prev_view->ne[0] != H || prev_view->ne[1] != block_size - tap ||
        prev_view->ne[2] != n_blocks || prev_view->ne[3] != 1 ||
        prev_view->nb[0] != sizeof(float) || prev_view->nb[1] != (size_t) H * sizeof(float) ||
        (n_blocks > 1 && prev_view->nb[2] != (size_t) block_size * (size_t) H * sizeof(float))) {
        return false;
    }
    const int64_t T = block_size * n_blocks;

    if (op_m_base.opcode != HTP_OP_MUL || op_m_base.params[15] != HTP_BINARY_VARIANT_NONE ||
        op_m_base.inputs.size() != 2 || op_m_base.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * v3d_a    = op_m_base.inputs[0];
    const ggml_tensor * base_tap = op_m_base.inputs[1];
    const ggml_tensor * m_base   = op_m_base.dst();
    if (!v3d_a || !base_tap || !m_base ||
        v3d_a->type != GGML_TYPE_F32 || base_tap->type != GGML_TYPE_F32 || m_base->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(v3d_a) || !ggml_is_contiguous(base_tap) || !ggml_is_contiguous(m_base) ||
        !ggml_hexagon_tensor_is_fuseable(m_base) ||
        (ggml_hexagon_tensor_get_flags(base_tap) & HTP_TENSOR_TILED) != 0) {
        return false;
    }
    const int64_t group_size = v3d_a->ne[0];
    const int64_t n_groups   = v3d_a->ne[1];
    if (group_size <= 0 || n_groups <= 0 || group_size * n_groups != H ||
        v3d_a->ne[2] != T || v3d_a->ne[3] != 1 || v3d_a->data != val_t->data ||
        base_tap->ne[0] != group_size || base_tap->ne[1] != n_groups ||
        base_tap->ne[2] != 1 || base_tap->ne[3] != 1 ||
        m_base->ne[0] != group_size || m_base->ne[1] != n_groups ||
        m_base->ne[2] != T || m_base->ne[3] != 1) {
        return false;
    }

    if (op_cont.opcode != HTP_OP_CPY || !op_cont.node || op_cont.node->op != GGML_OP_CONT ||
        op_cont.inputs.size() != 1 || op_cont.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * c_src = op_cont.inputs[0];
    const ggml_tensor * c_dst = op_cont.dst();
    if (!c_src || !c_dst || c_src->type != GGML_TYPE_F32 || c_dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(c_dst) || !ggml_hexagon_tensor_is_fuseable(c_dst) ||
        c_src->ne[0] != n_groups || c_src->ne[1] != T || c_src->ne[2] != 1 || c_src->ne[3] != 1 ||
        c_src->nb[0] != sizeof(float) ||
        c_dst->ne[0] != n_groups || c_dst->ne[1] != T || c_dst->ne[2] != 1 || c_dst->ne[3] != 1) {
        return false;
    }
    const size_t dyn_tok_stride = c_src->nb[1];
    if (dyn_tok_stride < (size_t) (tap + 1) * (size_t) n_groups * sizeof(float)) {
        return false;
    }

    if (op_m_dyn.opcode != HTP_OP_MUL || op_m_dyn.params[15] != HTP_BINARY_VARIANT_NONE ||
        op_m_dyn.inputs.size() != 2 || op_m_dyn.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * v3d_b     = op_m_dyn.inputs[0];
    const ggml_tensor * coeff_tap = op_m_dyn.inputs[1];
    const ggml_tensor * m_dyn     = op_m_dyn.dst();
    if (!v3d_b || !coeff_tap || !m_dyn ||
        v3d_b->type != GGML_TYPE_F32 || coeff_tap->type != GGML_TYPE_F32 || m_dyn->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(v3d_b) || !ggml_is_contiguous(coeff_tap) || !ggml_is_contiguous(m_dyn) ||
        !ggml_hexagon_tensor_is_fuseable(m_dyn) ||
        v3d_b->ne[0] != group_size || v3d_b->ne[1] != n_groups || v3d_b->ne[2] != T || v3d_b->ne[3] != 1 ||
        v3d_b->data != val_t->data ||
        coeff_tap->ne[0] != 1 || coeff_tap->ne[1] != n_groups || coeff_tap->ne[2] != T || coeff_tap->ne[3] != 1 ||
        coeff_tap->data != c_dst->data ||
        m_dyn->ne[0] != group_size || m_dyn->ne[1] != n_groups || m_dyn->ne[2] != T || m_dyn->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * prev_acc = nullptr;
    const ggml_tensor * out_t    = last_op.dst();
    if (!out_t || out_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(out_t) ||
        out_t->ne[0] != group_size || out_t->ne[1] != n_groups || out_t->ne[2] != T || out_t->ne[3] != 1) {
        return false;
    }

    if (fused_add_nx) {
        const ggml_tensor * i0 = last_op.inputs[0];
        const ggml_tensor * i1 = last_op.inputs[1];
        const ggml_tensor * i2 = last_op.inputs[2];
        if ((htp_same_tensor_data(i0, m_base) && htp_same_tensor_data(i1, m_dyn)) ||
            (htp_same_tensor_data(i0, m_dyn)  && htp_same_tensor_data(i1, m_base))) {
            prev_acc = i2;
        } else if ((htp_same_tensor_data(i0, m_base) && htp_same_tensor_data(i2, m_dyn)) ||
                   (htp_same_tensor_data(i0, m_dyn)  && htp_same_tensor_data(i2, m_base))) {
            prev_acc = i1;
        } else if ((htp_same_tensor_data(i1, m_base) && htp_same_tensor_data(i2, m_dyn)) ||
                   (htp_same_tensor_data(i1, m_dyn)  && htp_same_tensor_data(i2, m_base))) {
            prev_acc = i0;
        } else {
            return false;
        }
    } else {
        const htp_opnode & op_add1 = ops[tap_base + 5];
        if (op_add1.opcode != HTP_OP_ADD || op_add1.params[15] != HTP_BINARY_VARIANT_NONE ||
            op_add1.inputs.size() != 2 || op_add1.outputs.size() != 1) {
            return false;
        }
        const bool add1_ok =
            (htp_same_tensor_data(op_add1.inputs[0], m_base) && htp_same_tensor_data(op_add1.inputs[1], m_dyn)) ||
            (htp_same_tensor_data(op_add1.inputs[0], m_dyn)  && htp_same_tensor_data(op_add1.inputs[1], m_base));
        if (!add1_ok) {
            return false;
        }
        const ggml_tensor * term_t = op_add1.dst();
        if (!term_t || !ggml_hexagon_tensor_is_fuseable(term_t)) {
            return false;
        }
        if (htp_same_tensor_data(last_op.inputs[0], term_t)) {
            prev_acc = last_op.inputs[1];
        } else if (htp_same_tensor_data(last_op.inputs[1], term_t)) {
            prev_acc = last_op.inputs[0];
        } else {
            return false;
        }
    }
    if (!prev_acc || !ggml_hexagon_tensor_is_fuseable(prev_acc)) {
        return false;
    }

    const uint32_t new_K = (uint32_t) (tap + 1);
    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);

    struct htp_dflash2_conv_vtcm_layout L;
    htp_dflash2_conv_vtcm_layout_build(&L, (uint32_t) H, (uint32_t) n_groups, new_K, (uint32_t) T);
    if (L.total_bytes == 0 || L.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    auto make_base_dummy = [&](const ggml_tensor * base0) {
        ggml_tensor t = *base0;
        t.ne[0] = H;
        t.ne[1] = new_K;
        t.ne[2] = 1;
        t.ne[3] = 1;
        t.nb[0] = sizeof(float);
        t.nb[1] = (size_t) H * sizeof(float);
        t.nb[2] = t.nb[1] * (size_t) new_K;
        t.nb[3] = t.nb[2];
        t.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(base0) & ~HTP_TENSOR_FUSEABLE);
        return t;
    };

    auto make_dyn_dummy = [&](const ggml_tensor * dyn0) {
        ggml_tensor t = *dyn0;
        t.ne[0] = n_groups;
        t.ne[1] = new_K;
        t.ne[2] = T;
        t.ne[3] = 1;
        t.nb[0] = sizeof(float);
        t.nb[1] = (size_t) n_groups * sizeof(float);
        t.nb[2] = dyn_tok_stride;
        t.nb[3] = dyn_tok_stride * (size_t) T;
        t.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(dyn0) & ~HTP_TENSOR_FUSEABLE);
        return t;
    };

    if (tap == 1) {
        if (tap_base < 4) return false;
        const unsigned int base = tap_base - 4;
        for (unsigned int k = base; k < n_ops; ++k) {
            if (op_flags[k] != 0) return false;
            if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
        }

        const htp_opnode & op0_m_base = ops[base + 0];
        const htp_opnode & op0_cont   = ops[base + 1];
        const htp_opnode & op0_m_dyn  = ops[base + 2];
        const htp_opnode & op0_add    = ops[base + 3];

        if (op0_m_base.opcode != HTP_OP_MUL || op0_m_base.params[15] != HTP_BINARY_VARIANT_NONE ||
            op0_m_base.inputs.size() != 2 || op0_m_base.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * h3d_a     = op0_m_base.inputs[0];
        const ggml_tensor * base_tap0 = op0_m_base.inputs[1];
        const ggml_tensor * m0_base   = op0_m_base.dst();
        if (!h3d_a || !base_tap0 || !m0_base ||
            h3d_a->type != GGML_TYPE_F32 || base_tap0->type != GGML_TYPE_F32 || m0_base->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(h3d_a) || !ggml_is_contiguous(base_tap0) || !ggml_is_contiguous(m0_base) ||
            !ggml_hexagon_tensor_is_fuseable(m0_base) ||
            (ggml_hexagon_tensor_get_flags(base_tap0) & HTP_TENSOR_TILED) != 0 ||
            h3d_a->ne[0] != group_size || h3d_a->ne[1] != n_groups || h3d_a->ne[2] != T || h3d_a->ne[3] != 1 ||
            h3d_a->data != prev_view->data || h3d_a->buffer != prev_view->buffer ||
            base_tap0->ne[0] != group_size || base_tap0->ne[1] != n_groups ||
            base_tap0->ne[2] != 1 || base_tap0->ne[3] != 1 ||
            base_tap0->buffer != base_tap->buffer ||
            (const uint8_t *) base_tap->data != (const uint8_t *) base_tap0->data + (size_t) H * sizeof(float)) {
            return false;
        }

        if (op0_cont.opcode != HTP_OP_CPY || !op0_cont.node || op0_cont.node->op != GGML_OP_CONT ||
            op0_cont.inputs.size() != 1 || op0_cont.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * c0_src = op0_cont.inputs[0];
        const ggml_tensor * c0_dst = op0_cont.dst();
        if (!c0_src || !c0_dst || c0_src->type != GGML_TYPE_F32 || c0_dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(c0_dst) || !ggml_hexagon_tensor_is_fuseable(c0_dst) ||
            c0_src->ne[0] != n_groups || c0_src->ne[1] != T || c0_src->ne[2] != 1 || c0_src->ne[3] != 1 ||
            c0_src->nb[0] != sizeof(float) || c0_src->nb[1] != dyn_tok_stride ||
            c0_src->buffer != c_src->buffer ||
            (const uint8_t *) c_src->data != (const uint8_t *) c0_src->data + (size_t) n_groups * sizeof(float)) {
            return false;
        }

        if (op0_m_dyn.opcode != HTP_OP_MUL || op0_m_dyn.params[15] != HTP_BINARY_VARIANT_NONE ||
            op0_m_dyn.inputs.size() != 2 || op0_m_dyn.outputs.size() != 1) {
            return false;
        }
        const ggml_tensor * h3d_b      = op0_m_dyn.inputs[0];
        const ggml_tensor * coeff_tap0 = op0_m_dyn.inputs[1];
        const ggml_tensor * m0_dyn     = op0_m_dyn.dst();
        if (!h3d_b || !coeff_tap0 || !m0_dyn ||
            h3d_b->type != GGML_TYPE_F32 || coeff_tap0->type != GGML_TYPE_F32 || m0_dyn->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(h3d_b) || !ggml_is_contiguous(coeff_tap0) || !ggml_is_contiguous(m0_dyn) ||
            !ggml_hexagon_tensor_is_fuseable(m0_dyn) ||
            h3d_b->ne[0] != group_size || h3d_b->ne[1] != n_groups || h3d_b->ne[2] != T || h3d_b->ne[3] != 1 ||
            h3d_b->data != h3d_a->data ||
            coeff_tap0->ne[0] != 1 || coeff_tap0->ne[1] != n_groups || coeff_tap0->ne[2] != T || coeff_tap0->ne[3] != 1 ||
            coeff_tap0->data != c0_dst->data) {
            return false;
        }

        if (op0_add.opcode != HTP_OP_ADD || op0_add.params[15] != HTP_BINARY_VARIANT_NONE ||
            op0_add.inputs.size() != 2 || op0_add.outputs.size() != 1 ||
            !htp_same_tensor_data(op0_add.dst(), prev_acc)) {
            return false;
        }
        const bool add0_ok =
            (htp_same_tensor_data(op0_add.inputs[0], m0_base) && htp_same_tensor_data(op0_add.inputs[1], m0_dyn)) ||
            (htp_same_tensor_data(op0_add.inputs[0], m0_dyn)  && htp_same_tensor_data(op0_add.inputs[1], m0_base));
        if (!add0_ok) {
            return false;
        }

        ggml_tensor hidden_dummy = *h3d_a;
        hidden_dummy.ne[0] = H;
        hidden_dummy.ne[1] = T;
        hidden_dummy.ne[2] = 1;
        hidden_dummy.ne[3] = 1;
        hidden_dummy.nb[0] = sizeof(float);
        hidden_dummy.nb[1] = (size_t) H * sizeof(float);
        hidden_dummy.nb[2] = hidden_dummy.nb[1] * (size_t) T;
        hidden_dummy.nb[3] = hidden_dummy.nb[2];
        hidden_dummy.extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(h3d_a) & ~HTP_TENSOR_FUSEABLE);

        ggml_tensor base_dummy = make_base_dummy(base_tap0);
        ggml_tensor dyn_dummy  = make_dyn_dummy(c0_src);

        if (htp_tensors_overlap(out_t, &base_dummy) || htp_tensors_overlap(out_t, &dyn_dummy) ||
            (htp_tensors_overlap(out_t, &hidden_dummy) && out_t->data != hidden_dummy.data)) {
            return false;
        }

        const ggml_tensor * hidden_ptr = ops[base].add_dummy(hidden_dummy);
        const ggml_tensor * base_ptr   = ops[base].add_dummy(base_dummy);
        const ggml_tensor * dyn_ptr    = ops[base].add_dummy(dyn_dummy);

        struct htp_binary_kernel_params kp;
        memset(&kp, 0, sizeof(kp));
        kp.n_hvx     = n_hvx;
        kp.vtcm_size = (uint32_t) L.total_bytes;

        ops[base].opcode  = HTP_OP_ADD;
        ops[base].inputs  = { hidden_ptr, base_ptr, dyn_ptr };
        ops[base].outputs = { out_t };
        memset(ops[base].params, 0, sizeof(ops[base].params));
        ops[base].params[0]  = (int32_t) group_size;
        ops[base].params[1]  = (int32_t) n_groups;
        ops[base].params[2]  = (int32_t) new_K;
        ops[base].params[3]  = (int32_t) block_size;
        ops[base].params[4]  = (int32_t) n_blocks;
        ops[base].params[15] = HTP_BINARY_VARIANT_DFLASH2_CONV;
        ops[base].set_kparams(kp);

        for (unsigned int k = base + 1; k < n_ops; ++k) {
            if (ops[k].node && ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                ops[base].fused.push_back(ops[k].node);
            }
            for (const auto * f : ops[k].fused) {
                if (ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                    ops[base].fused.push_back(f);
                }
            }
        }
        n_ops = base + 1;
        return true;
    }

    // Inductive step: extend an existing DFLASH2_CONV(K = tap) to K = tap + 1.
    if (tap_base < 1) return false;
    const unsigned int base = tap_base - 1;
    for (unsigned int k = base; k < n_ops; ++k) {
        if (op_flags[k] != 0) return false;
        if (ops[k].node && strstr(ops[k].node->name, "/q4_nf") != nullptr) return false;
    }

    if (ops[base].opcode != HTP_OP_ADD || ops[base].params[15] != HTP_BINARY_VARIANT_DFLASH2_CONV ||
        ops[base].inputs.size() != 3 || ops[base].outputs.size() != 1 ||
        !htp_same_tensor_data(ops[base].outputs[0], prev_acc)) {
        return false;
    }
    if (ops[base].params[0] != (int32_t) group_size ||
        ops[base].params[1] != (int32_t) n_groups ||
        ops[base].params[2] != (int32_t) tap ||
        ops[base].params[3] != (int32_t) block_size ||
        ops[base].params[4] != (int32_t) n_blocks) {
        return false;
    }

    const ggml_tensor * prev_hidden = ops[base].inputs[0];
    const ggml_tensor * prev_base   = ops[base].inputs[1];
    const ggml_tensor * prev_dyn    = ops[base].inputs[2];
    if (!prev_hidden || !prev_base || !prev_dyn ||
        prev_hidden->data != prev_view->data || prev_hidden->buffer != prev_view->buffer ||
        prev_base->buffer != base_tap->buffer ||
        (const uint8_t *) base_tap->data != (const uint8_t *) prev_base->data + (size_t) tap * (size_t) H * sizeof(float) ||
        prev_dyn->buffer != c_src->buffer || prev_dyn->nb[2] != dyn_tok_stride ||
        (const uint8_t *) c_src->data != (const uint8_t *) prev_dyn->data + (size_t) tap * (size_t) n_groups * sizeof(float)) {
        return false;
    }

    ggml_tensor base_dummy = make_base_dummy(prev_base);
    ggml_tensor dyn_dummy  = make_dyn_dummy(prev_dyn);
    if (htp_tensors_overlap(out_t, &base_dummy) || htp_tensors_overlap(out_t, &dyn_dummy) ||
        (htp_tensors_overlap(out_t, prev_hidden) && out_t->data != prev_hidden->data)) {
        return false;
    }

    const ggml_tensor * base_ptr = ops[base].add_dummy(base_dummy);
    const ggml_tensor * dyn_ptr  = ops[base].add_dummy(dyn_dummy);

    struct htp_binary_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    ops[base].inputs[1]  = base_ptr;
    ops[base].inputs[2]  = dyn_ptr;
    ops[base].outputs[0] = out_t;
    ops[base].params[2]  = (int32_t) new_K;
    ops[base].set_kparams(kp);

    for (unsigned int k = base + 1; k < n_ops; ++k) {
        if (ops[k].node && ops[base].fused.size() < HTP_OP_MAX_FUSED) {
            ops[base].fused.push_back(ops[k].node);
        }
        for (const auto * f : ops[k].fused) {
            if (ops[base].fused.size() < HTP_OP_MAX_FUSED) {
                ops[base].fused.push_back(f);
            }
        }
    }
    n_ops = base + 1;
    return true;
}

bool fuse_dflash2_conv_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ADD || prev.params[15] != HTP_BINARY_VARIANT_DFLASH2_CONV ||
        prev.inputs.size() != 3 || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_ADD || cur.params[15] != HTP_BINARY_VARIANT_NONE ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * conv_out = prev.dst();
    const ggml_tensor * cur_dst  = cur.dst();
    if (!conv_out || !cur_dst || !ggml_hexagon_tensor_is_fuseable(conv_out)) {
        return false;
    }

    const ggml_tensor * in0 = cur.inputs[0];
    const ggml_tensor * in1 = cur.inputs[1];
    if (!in0 || !in1) return false;

    const ggml_tensor * conv_in = nullptr;
    const ggml_tensor * res_t   = nullptr;
    if (htp_same_tensor_data(in0, conv_out) && !htp_same_tensor_data(in1, conv_out)) {
        conv_in = in0;
        res_t   = in1;
    } else if (htp_same_tensor_data(in1, conv_out) && !htp_same_tensor_data(in0, conv_out)) {
        conv_in = in1;
        res_t   = in0;
    } else {
        return false;
    }

    // If ADD consumes a view/reshape of conv_out, verify the view itself is single-use and non-output.
    if (conv_in != conv_out && !ggml_hexagon_tensor_is_fuseable(conv_in)) {
        return false;
    }

    const ggml_tensor * x_t    = prev.inputs[0];
    const ggml_tensor * base_t = prev.inputs[1];
    const ggml_tensor * dyn_t  = prev.inputs[2];
    if (!x_t || !base_t || !dyn_t) return false;

    const uint32_t H        = (uint32_t) x_t->ne[0];
    const uint32_t T        = (uint32_t) x_t->ne[1];
    const uint32_t n_groups = (uint32_t) prev.params[1];
    const uint32_t K        = (uint32_t) prev.params[2];
    const int64_t  n_elems  = (int64_t) H * (int64_t) T;

    if (res_t->type != GGML_TYPE_F32 || cur_dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(res_t) || !ggml_is_contiguous(cur_dst) ||
        (ggml_hexagon_tensor_get_flags(res_t) & HTP_TENSOR_TILED) != 0 ||
        ggml_nelements(res_t) != n_elems || ggml_nelements(cur_dst) != n_elems) {
        return false;
    }
    if (htp_tensors_overlap(cur_dst, base_t) || htp_tensors_overlap(cur_dst, dyn_t) ||
        (htp_tensors_overlap(cur_dst, x_t) && cur_dst->data != x_t->data) ||
        (htp_tensors_overlap(cur_dst, res_t) && cur_dst->data != res_t->data)) {
        return false;
    }

    struct htp_dflash2_conv_vtcm_layout L;
    htp_dflash2_conv_add_vtcm_layout_build(&L, H, n_groups, K, T);
    if (L.total_bytes == 0 || L.total_bytes > htp_session_vtcm_size(sess)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, (int64_t) T);
    struct htp_binary_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.inputs.push_back(res_t);
    prev.outputs    = cur.outputs;
    prev.params[15] = HTP_BINARY_VARIANT_DFLASH2_CONV_ADD;
    prev.set_kparams(kp);
    if (cur.node && prev.fused.size() < HTP_OP_MAX_FUSED) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        if (prev.fused.size() < HTP_OP_MAX_FUSED) {
            prev.fused.push_back(f);
        }
    }
    return true;
}

bool fuse_add_softplus(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_ADD || cur.opcode != HTP_OP_UNARY_SOFTPLUS) return false;
    if (prev.params[15] != HTP_BINARY_VARIANT_NONE || cur.params[15] != HTP_UNARY_VARIANT_NONE) return false;
    if (!prev.fused.empty() || !cur.fused.empty()) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;

    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * add_dst = prev.dst();
    const ggml_tensor * sp_in   = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * sp_dst  = cur.node ? cur.node : cur.outputs[0];
    if (!add_dst || !sp_in || !sp_dst) return false;
    if (!ggml_are_same_shape(add_dst, sp_in) || !ggml_is_contiguous(sp_in)) return false;

    const ggml_tensor * in0 = prev.inputs[0];
    const ggml_tensor * in1 = prev.inputs[1];
    if (!in0 || !in1 || in0->type != GGML_TYPE_F32 || in1->type != GGML_TYPE_F32 || sp_dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t H = sp_dst->ne[0];
    if (H <= 0 || H > 0xFFFF) return false;

    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * bias  = nullptr;
    if (htp_is_1d_f32_row_bcast(in1, H) && ggml_are_same_shape(in0, sp_dst)) {
        alpha = in0;
        bias  = in1;
    } else if (htp_is_1d_f32_row_bcast(in0, H) && ggml_are_same_shape(in1, sp_dst)) {
        alpha = in1;
        bias  = in0;
    } else {
        return false;
    }

    if (!ggml_is_contiguous(sp_dst)) return false;
    if (htp_inplace_overlap_unsafe(sp_dst, alpha) || htp_tensors_overlap(sp_dst, bias)) return false;

    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) alpha->ne[0], (uint32_t) alpha->ne[1], (uint32_t) alpha->ne[2], (uint32_t) alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) H, nrows, /*has_scale=*/ false, /*has_beta=*/ false,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode  = HTP_OP_UNARY_SOFTPLUS;
    prev.inputs  = { alpha, bias };
    prev.outputs = { sp_dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_UNARY_VARIANT_ADD_SOFTPLUS;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

bool fuse_gdn_gate_prep(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_UNARY_SOFTPLUS || prev.params[15] != HTP_UNARY_VARIANT_ADD_SOFTPLUS) return false;
    if (cur.opcode != HTP_OP_MUL || cur.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (prev.inputs.size() != 2 || prev.outputs.size() != 1 || cur.inputs.size() != 2 || cur.outputs.size() != 1) return false;

    const ggml_tensor * scale = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &scale)) return false;

    const ggml_tensor * sp_out = prev.dst();
    const ggml_tensor * sp_in  = (scale == cur.src1()) ? cur.src0() : cur.src1();
    const ggml_tensor * alpha  = prev.inputs[0];
    const ggml_tensor * bias   = prev.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!sp_out || !sp_in || !alpha || !bias || !scale || !dst) return false;
    if (!ggml_are_same_shape(sp_out, sp_in) || !ggml_is_contiguous(sp_in)) return false;

    const int64_t H = alpha->ne[0];
    if (!htp_is_1d_f32_row_bcast(scale, H)) return false;
    if (dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(alpha, dst) || !ggml_is_contiguous(dst)) return false;
    if (htp_inplace_overlap_unsafe(dst, alpha) || htp_tensors_overlap(dst, bias) || htp_tensors_overlap(dst, scale)) {
        return false;
    }

    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) alpha->ne[0], (uint32_t) alpha->ne[1], (uint32_t) alpha->ne[2], (uint32_t) alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) H, nrows, /*has_scale=*/ true, /*has_beta=*/ false,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode  = HTP_OP_UNARY_SOFTPLUS;
    prev.inputs  = { alpha, bias, scale };
    prev.outputs = { dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_UNARY_VARIANT_GDN_GATE_PREP;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}

bool fuse_gdn_gate_beta_prep(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (htp_session_mdev_count(sess) > 1) return false;
    if (prev.opcode != HTP_OP_UNARY_SOFTPLUS || prev.params[15] != HTP_UNARY_VARIANT_GDN_GATE_PREP) return false;
    if (cur.opcode != HTP_OP_UNARY_SIGMOID || cur.params[15] != HTP_UNARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (prev.inputs.size() != 3 || prev.outputs.size() != 1 || cur.inputs.size() != 1 || cur.outputs.size() != 1) return false;

    const ggml_tensor * alpha    = prev.inputs[0];
    const ggml_tensor * bias     = prev.inputs[1];
    const ggml_tensor * scale    = prev.inputs[2];
    const ggml_tensor * gate_dst = prev.outputs[0];
    // Use uncollapsed graph tensors so we never retain pointers into cur.dummy
    // and so small-H contiguous beta ([1, H<32, T, 1]) is not over-collapsed.
    const ggml_tensor * beta_src = cur.node ? cur.node->src[0] : cur.inputs[0];
    const ggml_tensor * beta_dst = cur.node ? cur.node : cur.outputs[0];
    if (!alpha || !bias || !scale || !gate_dst || !beta_src || !beta_dst) return false;
    if (beta_src->type != GGML_TYPE_F32 || beta_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(beta_dst)) return false;

    const int64_t H = alpha->ne[0];
    uint32_t nrows = 0;
    size_t alpha_stride = 0;
    if (!htp_unary_gdn_extract_row_stride_f32(
            (uint32_t) alpha->ne[0], (uint32_t) alpha->ne[1], (uint32_t) alpha->ne[2], (uint32_t) alpha->ne[3],
            alpha->nb[0], alpha->nb[1], alpha->nb[2], alpha->nb[3],
            &nrows, &alpha_stride)) {
        return false;
    }

    uint32_t beta_nrows = 0;
    size_t beta_stride = 0;
    const bool beta_4d = (alpha->ne[3] == 1 &&
                          beta_src->ne[0] == 1 && beta_src->ne[1] == H &&
                          beta_src->ne[2] == alpha->ne[1] && beta_src->ne[3] == alpha->ne[2] &&
                          ggml_are_same_shape(beta_src, beta_dst));
    const bool beta_3d = (ggml_are_same_shape(beta_src, alpha) && ggml_are_same_shape(beta_src, beta_dst));
    if (beta_4d) {
        if (!htp_unary_gdn_extract_row_stride_f32(
                (uint32_t) beta_src->ne[1], (uint32_t) beta_src->ne[2], (uint32_t) beta_src->ne[3], 1,
                beta_src->nb[1], beta_src->nb[2], beta_src->nb[3], 0,
                &beta_nrows, &beta_stride)) {
            return false;
        }
    } else if (beta_3d) {
        if (!htp_unary_gdn_extract_row_stride_f32(
                (uint32_t) beta_src->ne[0], (uint32_t) beta_src->ne[1], (uint32_t) beta_src->ne[2], (uint32_t) beta_src->ne[3],
                beta_src->nb[0], beta_src->nb[1], beta_src->nb[2], beta_src->nb[3],
                &beta_nrows, &beta_stride)) {
            return false;
        }
    } else {
        return false;
    }
    if (beta_nrows != nrows) return false;

    // Preserve exact sequential semantics when merging independent gate and beta ops:
    // gate_dst must not overlap beta_src (would alter beta_src before sigmoid), and
    // beta_dst must not overlap gate_dst or any gate inputs, nor unsafely alias beta_src.
    if (htp_tensors_overlap(gate_dst, beta_src) ||
        htp_tensors_overlap(beta_dst, gate_dst) ||
        htp_tensors_overlap(beta_dst, alpha) ||
        htp_tensors_overlap(beta_dst, bias) ||
        htp_tensors_overlap(beta_dst, scale) ||
        htp_inplace_overlap_unsafe(beta_dst, beta_src)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 1u;
    htp_unary_gdn_layout L;
    if (!htp_unary_gdn_solve_layout(&L, (uint32_t) H, nrows, /*has_scale=*/ true, /*has_beta=*/ true,
                                    max_hvx, htp_session_vtcm_size(sess))) {
        return false;
    }

    htp_unary_kernel_params kp {};
    kp.n_hvx     = L.n_hvx;
    kp.block     = L.block_rows;
    kp.vtcm_size = (uint32_t) L.total_bytes;

    prev.opcode  = HTP_OP_UNARY_SOFTPLUS;
    prev.inputs  = { alpha, bias, scale, beta_src };
    prev.outputs = { gate_dst, beta_dst };
    memset(prev.params, 0, sizeof(prev.params));
    prev.params[15] = HTP_UNARY_VARIANT_GDN_GATE_BETA;
    prev.set_kparams(kp);
    prev.fused.push_back(cur.node);
    return true;
}
