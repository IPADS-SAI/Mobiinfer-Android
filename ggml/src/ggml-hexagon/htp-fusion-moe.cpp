#include "htp-fusion-internal.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-elastic.h"
#include "htp-caps.h"
#include "htp-kparams.h"
#include "htp/argsort-ops.h"
#include "htp/binary-ops.h"
#include "htp/sum-rows-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static bool is_supported_mul_mat_id_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams) {
    if (kparams->n_hmx) {
        return kparams->kernel_type == HTP_MM_KERNEL_HMX_2D;
    }
    return ggml_hexagon_tensor_is_tiled(src0) &&
           (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK);
}

// NX has a single activation pack and reduction policy. In particular,
// a precision override on either operand must survive re-solving the pair.
static bool same_mmid_int_hmx_plan(const htp_opnode & a, const htp_opnode & b) {
    const auto * lhs = a.kparams<htp_mm_kernel_params>();
    const auto * rhs = b.kparams<htp_mm_kernel_params>();
    return lhs->w8a8_group_tiles == rhs->w8a8_group_tiles &&
           (!lhs->w8a8_group_tiles || lhs->w8a8_fwht == rhs->w8a8_fwht);
}

bool fuse_mul_mat_id_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT_ID && prev.opcode != HTP_OP_MUL_MAT_ID_NX) return false;
    if (prev.params[15] != HTP_MM_VARIANT_NONE || cur.params[15] != HTP_MM_VARIANT_NONE) return false;

    const uint32_t curr_n = (uint32_t) prev.outputs.size();
    if (curr_n >= HTP_OP_MAX_OUTPUTS || curr_n + 2 >= HTP_OP_MAX_INPUTS) return false;

    const ggml_tensor * w0     = prev.inputs[0];
    const ggml_tensor * x      = prev.inputs[curr_n];
    const ggml_tensor * ids    = prev.inputs[curr_n + 1];
    const ggml_tensor * w_in   = cur.src0();
    const ggml_tensor * x_in   = cur.src1();
    const ggml_tensor * ids_in = cur.node->src[2];
    const ggml_tensor * d_in   = cur.dst();

    auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    const auto * cur_kparams = cur.kparams<htp_mm_kernel_params>();

    if (x_in != x || ids_in != ids || w_in->type != w0->type || prev.params[0] != cur.params[0] ||
        !same_mmid_int_hmx_plan(prev, cur) || w_in->ne[0] != w0->ne[0] || w_in->ne[2] != w0->ne[2] ||
        ggml_hexagon_tensor_is_tiled(w_in) != ggml_hexagon_tensor_is_tiled(w0) ||
        ggml_hexagon_tensor_is_q3k_compact(w_in) != ggml_hexagon_tensor_is_q3k_compact(w0) ||
        orig_kparams->n_hmx != cur_kparams->n_hmx) {
        return false;
    }

    struct htp_mm_kernel_params kparams;
    if (d_in->nb[1] == prev.node->nb[1]) {
        kparams = *orig_kparams;
        kparams.n_weights = curr_n + 1;
    } else if (!htp_kparams_solve_mmidnx(sess, w0, x, d_in, curr_n + 1, &kparams)) {
        return false;
    }
    if (!is_supported_mul_mat_id_nx_kernel(w0, &kparams)) return false;

    prev.opcode = HTP_OP_MUL_MAT_ID_NX;
    prev.inputs.insert(prev.inputs.begin() + curr_n, w_in);
    prev.outputs.push_back(d_in);
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

// M2 slab-NX: fuse two slab/chunk/slab-N MUL_MAT_ID ops (gate/up sharing act/ids) into
// one HTP_OP_MUL_MAT_ID_SLAB_NX or HTP_OP_MUL_MAT_ID_CHUNKS_NX op (N=2).
bool fuse_mul_mat_id_slab_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    const bool chunks = cur.opcode == HTP_OP_MUL_MAT_ID_CHUNKS;
    const bool slab_n = cur.opcode == HTP_OP_MUL_MAT_ID_SLAB_N;
    if (prev.opcode != cur.opcode ||
        (!chunks && !slab_n && cur.opcode != HTP_OP_MUL_MAT_ID_SLAB)) return false;
    if (prev.params[0] != cur.params[0] || !same_mmid_int_hmx_plan(prev, cur)) {
        return false;
    }
    if (!ggml_hexagon_slab_nx_fuse_enabled()) return false;
    if (slab_n) {
        // Multi-peer slab-N NX:
        //   - K = 2..4 (2*K + 2 <= HTP_OP_MAX_INPUTS): explicit weight inputs for both families.
        //   - K = 5..8 (K + 2 <= HTP_OP_MAX_INPUTS): colocated chunk-buffer encoding
        //     (HTP_MM_VARIANT_SLAB_NX_COLOCATED) when every active chunk c of family A and B
        //     shares the same ggml_backend_buffer_t with signed 32-bit byte offset delta[c]
        //     carried in op_params[4..4+K-1] (zero wire-ABI impact, unlocks K=8 chunk_paging).
        if (prev.inputs.size() != cur.inputs.size() || prev.inputs.size() < 4) return false;
        const size_t K = prev.inputs.size() - 2;
        if (K < 2 || K > 8 || K + 2 > HTP_OP_MAX_INPUTS) return false;
        const bool use_colocated = (2 * K + 2 > HTP_OP_MAX_INPUTS);
        if (prev.params[15] != HTP_MM_VARIANT_NONE || cur.params[15] != HTP_MM_VARIANT_NONE) return false;

        const ggml_tensor * w0_a = prev.inputs[0];
        const ggml_tensor * x    = prev.inputs[1];
        const ggml_tensor * ids  = prev.inputs[2];
        const ggml_tensor * w0_b = cur.inputs[0];
        if (!w0_a || !w0_b || !x || !ids) return false;
        const ggml_tensor * n_a = prev.node;
        const ggml_tensor * n_b = cur.node;
        if (!n_a || !n_b) return false;
        if (n_a->src[1] != n_b->src[1] || n_a->src[2] != n_b->src[2]) return false;
        if (w0_a->ne[0] != w0_b->ne[0] || w0_a->ne[1] != w0_b->ne[1] ||
            w0_a->ne[2] != w0_b->ne[2] || w0_a->type != w0_b->type ||
            ggml_hexagon_tensor_is_tiled(w0_a) != ggml_hexagon_tensor_is_tiled(w0_b) ||
            ggml_hexagon_tensor_is_q3k_compact(w0_a) != ggml_hexagon_tensor_is_q3k_compact(w0_b)) return false;

        ggml_hexagon_slab_meta ma;
        ggml_hexagon_slab_meta mb;
        if (!ggml_hexagon_slab_meta_get(w0_a, &ma) || !ggml_hexagon_slab_meta_get(w0_b, &mb)) return false;
        if (ma.group.size() != K || mb.group.size() != K || ma.n_slots != mb.n_slots) return false;

        uint32_t inactive_a = 0;
        uint32_t inactive_b = 0;
        for (size_t i = 1; i < K; ++i) {
            if (!prev.inputs[2 + i] || !cur.inputs[2 + i]) return false;
            if (!ma.group[i]) inactive_a |= 1u << i;
            if (!mb.group[i]) inactive_b |= 1u << i;
        }

        const ggml_tensor * dst_0 = prev.dst();
        const ggml_tensor * dst_1 = n_b;
        if (!dst_0 || !dst_1) return false;

        int32_t coloc_deltas[8] = {0};
        if (use_colocated) {
            if (inactive_a != inactive_b) return false;
            if (ma.group[0] != w0_a || mb.group[0] != w0_b) return false;
            if (htp_tensors_overlap(dst_0, dst_1) ||
                htp_tensors_overlap(dst_0, x) || htp_tensors_overlap(dst_0, ids) ||
                htp_tensors_overlap(dst_1, x) || htp_tensors_overlap(dst_1, ids)) return false;
            const bool is_tiled   = ggml_hexagon_tensor_is_tiled(w0_a);
            const bool is_compact = ggml_hexagon_tensor_is_q3k_compact(w0_a);
            size_t tiled_slot_bytes = 0u;
            if (is_tiled) {
                const int wt = (w0_a->type == GGML_TYPE_F32 || w0_a->type == GGML_TYPE_BF16)
                               ? (int) GGML_TYPE_F16 : (int) w0_a->type;
                size_t slab_bytes = 0u;
                if (is_compact) {
                    slab_bytes = htp_q3k_compact_slab_size((uint32_t) w0_a->ne[0]);
                } else {
                    const uint32_t tk = htp_tensor_get_tile_k(wt);
                    const uint32_t ts = htp_tensor_get_tile_size(wt);
                    if (tk > 0u && ts > 0u) {
                        const size_t k_tiles = ((size_t) hex_round_up(w0_a->ne[0], 32) + tk - 1u) / tk;
                        slab_bytes = k_tiles * (size_t) ts;
                    }
                }
                const size_t n_row_tiles = (size_t) hex_round_up(w0_a->ne[1], 32) / 32u;
                tiled_slot_bytes = slab_bytes * n_row_tiles;
                if (slab_bytes == 0u || tiled_slot_bytes == 0u) return false;
            }

            for (size_t i = 0; i < K; ++i) {
                const ggml_tensor * ta = ma.group[i];
                const ggml_tensor * tb = mb.group[i];
                if (!ta && !tb) {
                    if (i == 0) return false;
                    coloc_deltas[i] = 0;
                    continue;
                }
                if (!ta || !tb) return false;
                if (i > 0 && (prev.inputs[2 + i] != ta || cur.inputs[2 + i] != tb)) return false;
                if (!ta->buffer || ta->buffer != tb->buffer) return false;
                if (!ta->buffer->iface.get_base || ta->buffer->size == 0) return false;
                if (!ta->data || !tb->data) return false;
                if (ta->type != w0_a->type || tb->type != w0_b->type ||
                    ta->ne[0] != w0_a->ne[0] || ta->ne[1] != w0_a->ne[1] ||
                    ta->ne[2] <= 0 || ta->ne[2] != tb->ne[2] ||
                    ta->ne[3] != 1 || tb->ne[3] != 1 ||
                    ggml_hexagon_tensor_is_tiled(ta) != is_tiled ||
                    ggml_hexagon_tensor_is_tiled(tb) != is_tiled ||
                    ggml_hexagon_tensor_is_q3k_compact(ta) != is_compact ||
                    ggml_hexagon_tensor_is_q3k_compact(tb) != is_compact) {
                    return false;
                }
                if (!is_tiled && (ta->nb[0] != w0_a->nb[0] || ta->nb[1] != w0_a->nb[1] || ta->nb[2] != w0_a->nb[2] ||
                                  tb->nb[0] != ta->nb[0]   || tb->nb[1] != ta->nb[1]   || tb->nb[2] != ta->nb[2])) {
                    return false;
                }
                if (htp_tensors_overlap(dst_0, ta) || htp_tensors_overlap(dst_0, tb) ||
                    htp_tensors_overlap(dst_1, ta) || htp_tensors_overlap(dst_1, tb)) {
                    return false;
                }
                const size_t span_bytes = is_tiled
                    ? tiled_slot_bytes * (size_t) ta->ne[2]
                    : (size_t) ta->nb[2] * (size_t) ta->ne[2];
                if (span_bytes == 0) return false;
                const uintptr_t buf_base = (uintptr_t) ta->buffer->iface.get_base(ta->buffer);
                const size_t    buf_size = ta->buffer->size;
                const uintptr_t pa       = (uintptr_t) ta->data;
                const uintptr_t pb       = (uintptr_t) tb->data;
                if (buf_base == 0 || pa < buf_base || pb < buf_base) return false;
                const size_t off_a = (size_t) (pa - buf_base);
                const size_t off_b = (size_t) (pb - buf_base);
                if (off_a > buf_size || span_bytes > buf_size - off_a) return false;
                if (off_b > buf_size || span_bytes > buf_size - off_b) return false;
                const int64_t diff = (int64_t) off_b - (int64_t) off_a;
                if (diff < (int64_t) INT32_MIN || diff > (int64_t) INT32_MAX) return false;
                coloc_deltas[i] = (int32_t) diff;
            }
        }

        struct htp_mm_kernel_params kparams {};
        if (!htp_kparams_solve_mmidnx(sess, w0_a, x, n_b, 2, &kparams)) return false;
        kparams.slab_n_slots    = ma.n_slots;
        kparams.slab_n_weights  = (uint32_t) K;
        kparams.slab_n_local0   = inactive_a;
        kparams.slab_n_local0_1 = inactive_b;
        if (!is_supported_mul_mat_id_nx_kernel(w0_a, &kparams)) return false;
        if ((size_t) kparams.vtcm_size > htp_session_vtcm_size(sess)) {
            HEX_VERBOSE("ggml-hex: %s skip slab-N ID NX fusion: VTCM needed (%d) > budget (%zu)\n",
                        htp_session_name(sess), kparams.vtcm_size, htp_session_vtcm_size(sess));
            return false;
        }

        const ggml_tensor * extra_a[8] = {};
        for (size_t i = 1; i < K; ++i) extra_a[i] = prev.inputs[2 + i];
        prev.inputs.clear();
        if (use_colocated) {
            prev.inputs.push_back(w0_a);
            prev.inputs.push_back(x);
            prev.inputs.push_back(ids);
            for (size_t i = 1; i < K; ++i) prev.inputs.push_back(extra_a[i]);
            for (size_t i = 0; i < 8; ++i) prev.params[4 + i] = (i < K) ? coloc_deltas[i] : 0;
            prev.params[15] = HTP_MM_VARIANT_SLAB_NX_COLOCATED;
        } else {
            prev.inputs.push_back(w0_a);
            prev.inputs.push_back(w0_b);
            prev.inputs.push_back(x);
            prev.inputs.push_back(ids);
            for (size_t i = 1; i < K; ++i) prev.inputs.push_back(extra_a[i]);
            for (size_t i = 1; i < K; ++i) prev.inputs.push_back(cur.inputs[2 + i]);
        }
        prev.outputs.clear();
        prev.outputs.push_back(dst_0);
        prev.outputs.push_back(dst_1);
        prev.fused.push_back(n_b);
        prev.opcode = HTP_OP_MUL_MAT_ID_SLAB_NX;
        prev.set_kparams(kparams);

        ggml_hexagon_slab_note_nx_fusion(true);
        HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_ID_SLAB_NX (N=2, K=%zu%s) : n_slots %u inact 0x%x/0x%x\n",
                    htp_session_name(sess), K, use_colocated ? ", colocated" : "",
                    ma.n_slots, inactive_a, inactive_b);
        return true;
    }
    if (prev.inputs.size() != 4 || cur.inputs.size() != 4) return false;

    const ggml_tensor * w0_a = prev.inputs[0];
    const ggml_tensor * x    = prev.inputs[1];
    const ggml_tensor * ids  = prev.inputs[2];
    const ggml_tensor * w1_a = prev.inputs[3];
    const ggml_tensor * w0_b = cur.inputs[0];
    const ggml_tensor * w1_b = cur.inputs[3];
    if (!w0_a || !w0_b || !x || !ids || !w1_a || !w1_b) return false;

    const ggml_tensor * n_a = prev.node;
    const ggml_tensor * n_b = cur.node;
    if (!n_a || !n_b) return false;
    if (n_a->src[1] != n_b->src[1] || n_a->src[2] != n_b->src[2]) return false;
    if (w0_a->ne[0] != w0_b->ne[0] || w0_a->ne[2] != w0_b->ne[2] || w0_a->type != w0_b->type ||
        ggml_hexagon_tensor_is_q3k_compact(w0_a) != ggml_hexagon_tensor_is_q3k_compact(w0_b)) return false;
    if (w1_a->type != w1_b->type || w1_a->ne[0] != w1_b->ne[0] ||
        w1_a->ne[1] != w1_b->ne[1] || w1_a->ne[2] != w1_b->ne[2]) return false;

    ggml_hexagon_slab_meta ma;
    ggml_hexagon_slab_meta mb;
    if (!ggml_hexagon_slab_meta_get(w0_a, &ma) || !ggml_hexagon_slab_meta_get(w0_b, &mb)) return false;
    if (chunks ? (!ma.chunk_routes || !mb.chunk_routes || ma.n_local0 != mb.n_local0) : (!ma.peer || !mb.peer)) return false;
    if (ma.n_slots != mb.n_slots) return false;

    struct htp_mm_kernel_params kparams {};
    if (!htp_kparams_solve_mmidnx(sess, w0_a, x, n_b, 2, &kparams)) return false;
    kparams.slab_n_slots    = ma.n_slots;
    kparams.slab_n_local0   = ma.n_local0;
    kparams.slab_n_local0_1 = mb.n_local0;
    if (!is_supported_mul_mat_id_nx_kernel(w0_a, &kparams)) return false;
    if ((size_t) kparams.vtcm_size > htp_session_vtcm_size(sess)) {
        HEX_VERBOSE("ggml-hex: %s skip slab ID NX fusion: VTCM needed (%d) > budget (%zu)\n",
                    htp_session_name(sess), kparams.vtcm_size, htp_session_vtcm_size(sess));
        return false;
    }

    const ggml_tensor * dst_0 = prev.dst();
    const ggml_tensor * dst_1 = n_b;

    prev.inputs.clear();
    prev.inputs.push_back(w0_a);   // weight0 (gate) slab0
    prev.inputs.push_back(w0_b);   // weight1 (up) slab0
    prev.inputs.push_back(x);
    prev.inputs.push_back(ids);
    prev.inputs.push_back(w1_a);   // weight0 (gate) slab1 / routes
    prev.inputs.push_back(w1_b);   // weight1 (up) slab1 / routes
    prev.outputs.clear();
    prev.outputs.push_back(dst_0);
    prev.outputs.push_back(dst_1);
    prev.fused.push_back(n_b);
    prev.opcode = chunks ? HTP_OP_MUL_MAT_ID_CHUNKS_NX : HTP_OP_MUL_MAT_ID_SLAB_NX;
    prev.set_kparams(kparams);

    ggml_hexagon_slab_note_nx_fusion(true);
    HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_ID_%s_NX (N=2) : n_slots %u l0 %u/%u\n",
                htp_session_name(sess), chunks ? "CHUNKS" : "SLAB", ma.n_slots, ma.n_local0, mb.n_local0);
    return true;
}

// Fused Lookahead TOP_K_MULTI_CONCAT followed by identity CONT/DUP: retarget dst directly.
bool fuse_topk_multi_copy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!opt_fuse_router) return false;
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_MULTI_CONCAT) return false;
    if (prev.outputs.size() != 1) return false;
    if (cur.opcode != HTP_OP_CPY || !cur.node) return false;
    if (cur.node->op != GGML_OP_CONT && cur.node->op != GGML_OP_DUP) return false;

    const ggml_tensor * cat      = prev.dst();
    const ggml_tensor * copy_src = cur.src0();
    const ggml_tensor * copy_dst = cur.dst();
    if (!cat || !copy_src || !copy_dst) return false;
    if (copy_src != cat) return false;
    if (!ggml_hexagon_tensor_is_fuseable(cat)) return false;
    if (!ggml_are_same_layout(cat, copy_dst)) return false;
    if (!ggml_is_contiguous(cat) || !ggml_is_contiguous(copy_dst)) return false;
    if (htp_session_tensor_is_extended(sess, copy_dst)) return false;
    for (const auto * in : prev.inputs) {
        if (htp_tensors_overlap(copy_dst, in)) return false;
    }

    prev.outputs[0] = copy_dst;
    prev.fused.push_back(cur.node);
    return true;
}

// Fused MoE Router followed by optional expert_weights_scale (SCALE with bias == 0).
bool fuse_moe_router_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!opt_fuse_router) return false;
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_MOE_ROUTER) return false;
    const bool has_bias = (prev.params[3] & (int32_t) HTP_ROUTER_FLAG_BIAS) != 0;
    if (prev.outputs.size() != 2 || prev.inputs.size() != (has_bias ? 2u : 1u)) return false;
    if ((prev.params[3] & (int32_t) HTP_ROUTER_FLAG_SCALE) != 0) return false;
    if (cur.opcode != HTP_OP_SCALE || !cur.node) return false;

    const ggml_tensor * prev_w    = prev.outputs[1];
    const ggml_tensor * scale_src = cur.node->src[0];
    const ggml_tensor * scale_dst = cur.node;
    if (!prev_w || !scale_src || !scale_dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(prev_w)) return false;
    if (scale_src != prev_w &&
        !(scale_src->view_src == prev_w && scale_src->view_offs == 0 &&
          ggml_hexagon_tensor_is_fuseable(scale_src))) {
        return false;
    }
    if (scale_src->type != GGML_TYPE_F32 || scale_dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(scale_src) || !ggml_is_contiguous(scale_dst)) return false;
    if (scale_src->data != prev_w->data || scale_src->buffer != prev_w->buffer) return false;
    if (ggml_nelements(scale_src) != ggml_nelements(prev_w) ||
        ggml_nelements(scale_dst) != ggml_nelements(prev_w)) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, scale_dst)) return false;
    if (htp_tensors_overlap(scale_dst, prev.outputs[0])) {
        return false;
    }
    if (has_bias && htp_tensors_overlap(scale_dst, prev.inputs[1])) {
        return false;
    }
    const int64_t router_m = prev.inputs[0]->ne[1];
    if (router_m > (int64_t) HTP_ROUTER_CHUNK_MAX_ROWS &&
        htp_tensors_overlap(scale_dst, prev.inputs[0])) {
        return false;
    }

    float scale = 0.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) cur.params + 0, sizeof(float));
    memcpy(&bias,  (const float *) cur.params + 1, sizeof(float));
    if (bias != 0.0f || std::isnan(scale) || std::isinf(scale)) return false;

    memcpy(&prev.params[2], &scale, sizeof(float));
    prev.params[3] |= (int32_t) HTP_ROUTER_FLAG_SCALE;
    prev.outputs[1] = scale_dst;
    prev.fused.push_back(cur.node);
    return true;
}

// MoE weight normalisation, step 1: SUM_ROWS followed by CLAMP of that sum.
// ggml_clamp() returns a *view* of its input, so the two ops write the same memory: fusing them means
// letting SUM_ROWS write the clamped value directly. The clamp bounds come from the CLAMP node's own
// op_params (never hardcoded) and are carried to the device in this op's op_params[0]/[1].
bool fuse_sum_rows_clamp(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!htp_session_has_capability(sess, HTP_CAP_ROWNORM)) return false;
    if (prev.opcode != HTP_OP_SUM_ROWS || prev.outputs.size() != 1) return false;
    if (cur.opcode != HTP_OP_CLAMP) return false;
    // A second CLAMP would overwrite the first clamp's bounds in params[0]/[1].
    if (prev.params[15] & HTP_SUM_ROWS_FLAG_CLAMP) return false;

    const ggml_tensor * sums    = prev.dst();
    // NOTE: use the original graph tensor. htp_opnode_collapse() may have replaced the opnode's
    // output with a shape-collapsed dummy (e.g. (1,n) -> (n,1)) for elementwise unary ops, and the
    // fusion has to keep the graph-visible tensor, not that internal view.
    const ggml_tensor * clamped = cur.node;
    if (!sums || !clamped) return false;
    if (!ggml_hexagon_tensor_is_fuseable(sums) || !ggml_hexagon_tensor_is_fuseable(clamped)) return false;
    if (sums->type != GGML_TYPE_F32 || clamped->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(sums, clamped)) return false;
    if (sums->ne[2] != 1 || sums->ne[3] != 1) return false;
    if (sums->nb[1] != clamped->nb[1] || sums->nb[2] != clamped->nb[2] || sums->nb[3] != clamped->nb[3]) return false;
    if (cur.node->src[0] != sums) return false;

    float cmin = 0.0f;
    float cmax = 0.0f;
    memcpy(&cmin, (const float *) cur.params + 0, sizeof(float));
    memcpy(&cmax, (const float *) cur.params + 1, sizeof(float));
    if (std::isnan(cmin) || std::isnan(cmax)) return false;

    memcpy(&prev.params[0], &cmin, sizeof(float));
    memcpy(&prev.params[1], &cmax, sizeof(float));
    prev.params[15] = HTP_SUM_ROWS_FLAG_CLAMP;

    prev.outputs[0] = clamped;
    prev.fused.push_back(cur.node);
    return true;
}

// MoE weight normalisation, step 2: (clamped) SUM_ROWS followed by DIV of the row values by that sum.
// Collapses SUM_ROWS+CLAMP+DIV into a single op that recomputes the column sum itself, so the
// intermediate (1, n_tokens) tensor disappears. Numerically identical: same reduce, same IEEE divide.
bool fuse_rows_norm_div(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!htp_session_has_capability(sess, HTP_CAP_ROWNORM)) return false;
    if (prev.opcode != HTP_OP_SUM_ROWS || prev.params[15] != HTP_SUM_ROWS_FLAG_CLAMP) return false;
    if (prev.outputs.size() != 1 || prev.inputs.empty()) return false;
    if (cur.opcode != HTP_OP_DIV || !cur.node) return false;

    const ggml_tensor * divisor = prev.dst();          // clamped (1, n_tokens) sum, original graph tensor
    const ggml_tensor * numer   = cur.node->src[0];    // (k, n_tokens) weights
    const ggml_tensor * dst     = cur.node;
    if (!divisor || !numer || !dst) return false;
    if (cur.node->src[1] != divisor) return false;
    if (!ggml_hexagon_tensor_is_fuseable(divisor)) return false;
    // SUM_ROWS must have summed exactly the tensor that DIV divides. Equal data pointers are not
    // enough: a shorter view at the same address would pass that check but denormalise a different
    // number of columns.
    if (!prev.node || prev.node->op != GGML_OP_SUM_ROWS || prev.node->src[0] != numer) return false;

    if (numer->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (numer->ne[2] != 1 || numer->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (numer->ne[0] <= 0 || numer->ne[0] > 64 || numer->ne[0] != dst->ne[0]) return false;
    if (numer->ne[1] != dst->ne[1] || divisor->ne[0] != 1 || divisor->ne[1] != numer->ne[1]) return false;
    if (!ggml_is_contiguous(numer) || !ggml_is_contiguous(dst)) return false;
    if (htp_tensors_overlap(dst, numer) || htp_tensors_overlap(dst, divisor)) return false;
    // The fused kernel walks both tensors directly (no DMA staging) and rejects extended (DMA64)
    // buffers. If this op is the last one in the batch, the host only notices that at sync time as
    // a DSP error. Keep the ordinary DIV/SUM_ROWS chain instead; the chain's own kernels stage
    // extended buffers through DMA and are supported.
    if (htp_session_tensor_is_extended(sess, numer) || htp_session_tensor_is_extended(sess, dst)) return false;

    prev.opcode = HTP_OP_DIV;
    prev.inputs = { numer };
    prev.outputs[0] = dst;
    prev.params[15] = HTP_BINARY_VARIANT_ROWNORM;
    prev.fused.push_back(cur.node);
    return true;
}

bool htp_fusion_try_fuse_weighted_sum(const struct ggml_hexagon_session * sess, struct htp_opnode & mul_op, const struct htp_opnode & add_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_MOE_WEIGHTED_SUM)) return false;
    if ((mul_op.node && strstr(mul_op.node->name, "/q4_nf") != nullptr) ||
        (add_op.node && strstr(add_op.node->name, "/q4_nf") != nullptr)) return false;

    if (mul_op.opcode != HTP_OP_MUL || add_op.opcode != HTP_OP_ADD) return false;
    if (mul_op.params[15] != HTP_BINARY_VARIANT_NONE || add_op.params[15] != HTP_BINARY_VARIANT_NONE) return false;
    if (mul_op.inputs.size() != 2 || mul_op.outputs.size() != 1 || add_op.outputs.size() != 1) return false;

    const ggml_tensor * scaled  = mul_op.dst();
    const ggml_tensor * moe_out = add_op.dst();
    if (!scaled || !moe_out || !ggml_hexagon_tensor_is_fuseable(scaled)) return false;

    const ggml_tensor * experts = mul_op.inputs[0];
    const ggml_tensor * weights = mul_op.inputs[1];
    if (!experts || !weights) return false;
    if (experts->ne[0] == 1 && weights->ne[0] > 1) {
        std::swap(experts, weights);
    }

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        scaled->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t T = experts->ne[2];
    if (D <= 0 || (D & 31) != 0 || K < 2 || K > 16 || T <= 0 || experts->ne[3] != 1) return false;
    if (weights->ne[0] != 1 || weights->ne[1] != K || weights->ne[2] != T || weights->ne[3] != 1) return false;
    if (scaled->ne[0] != D || scaled->ne[1] != K || scaled->ne[2] != T || scaled->ne[3] != 1) return false;
    if (moe_out->ne[0] != D || moe_out->ne[1] != T || moe_out->ne[2] != 1 || moe_out->ne[3] != 1) return false;

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) ||
        !ggml_is_contiguous(scaled)  || !ggml_is_contiguous(moe_out)) {
        return false;
    }

    if (add_op.inputs.size() != (size_t) K) return false;

    uint32_t seen_mask = 0;
    const uint8_t * scaled_base = (const uint8_t *) scaled->data;
    const size_t exp_stride = scaled->nb[1];
    const size_t tok_stride = scaled->nb[2];
    for (int64_t idx = 0; idx < K; ++idx) {
        const ggml_tensor * in = add_op.inputs[idx];
        if (!in || in->type != GGML_TYPE_F32) return false;
        if (in->ne[0] != D || in->ne[1] != T || in->ne[2] != 1 || in->ne[3] != 1) return false;
        if (in->nb[0] != sizeof(float) || (T > 1 && in->nb[1] != tok_stride)) return false;
        const uint8_t * in_ptr = (const uint8_t *) in->data;
        if (in_ptr < scaled_base) return false;
        const size_t off = (size_t) (in_ptr - scaled_base);
        if (exp_stride == 0 || (off % exp_stride) != 0) return false;
        const size_t e = off / exp_stride;
        if (e >= (size_t) K || (seen_mask & (1u << e)) != 0) return false;
        seen_mask |= (1u << e);
    }
    if (seen_mask != ((1u << K) - 1u)) return false;

    const bool ov_weights = htp_tensors_overlap(moe_out, weights);
    const bool ov_experts = htp_tensors_overlap(moe_out, experts);
    if ((ov_weights || ov_experts) && htp_session_mdev_count(sess) > 1) return false;

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_vtcm    = ((size_t) K * (size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t in_slot   = ((size_t) K * (size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t out_slot  = ((size_t) D * sizeof(float) + 255u) & ~255u;
    size_t saved_vtcm = 0;
    if (ov_experts) {
        const size_t n_ov_max = (size_t) ((T + K - 1) / K) + 2u;
        saved_vtcm = (n_ov_max * (size_t) D * sizeof(float) + 255u) & ~255u;
    }
    const size_t min_vtcm  = w_vtcm + saved_vtcm + (size_t) n_hvx * 2 * (in_slot + out_slot);
    if (min_vtcm > htp_session_vtcm_size(sess)) return false;

    mul_op.opcode  = HTP_OP_ADD;
    mul_op.inputs  = { experts, weights };
    mul_op.outputs = { moe_out };
    memset(mul_op.params, 0, sizeof(mul_op.params));
    mul_op.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM;
    if (add_op.node) {
        mul_op.fused.push_back(add_op.node);
    }
    for (const auto * f : add_op.fused) {
        mul_op.fused.push_back(f);
    }
    return true;
}

bool htp_fusion_try_fuse_wsum_shexp(const struct ggml_hexagon_session * sess, struct htp_opnode & wsum_op, const struct htp_opnode & shexp_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_WSUM_SHEXP)) return false;
    if ((wsum_op.node && strstr(wsum_op.node->name, "/q4_nf") != nullptr) ||
        (shexp_op.node && strstr(shexp_op.node->name, "/q4_nf") != nullptr)) return false;

    if (wsum_op.opcode != HTP_OP_ADD || wsum_op.params[15] != HTP_BINARY_VARIANT_WEIGHTED_SUM) return false;
    if (shexp_op.opcode != HTP_OP_ADD || shexp_op.params[15] != HTP_BINARY_VARIANT_MUL_SCALAR_ADD) return false;
    if (wsum_op.inputs.size() != 2 || wsum_op.outputs.size() != 1) return false;
    if (shexp_op.inputs.size() != 3 || shexp_op.outputs.size() != 1) return false;

    const ggml_tensor * experts = wsum_op.inputs[0];
    const ggml_tensor * weights = wsum_op.inputs[1];
    const ggml_tensor * moe_out = wsum_op.outputs[0];

    const ggml_tensor * add_src = shexp_op.inputs[0];
    const ggml_tensor * shexp   = shexp_op.inputs[1];
    const ggml_tensor * s_gate  = shexp_op.inputs[2];
    const ggml_tensor * dst     = shexp_op.outputs[0];

    if (!experts || !weights || !moe_out || !add_src || !shexp || !s_gate || !dst) return false;
    if (!ggml_hexagon_tensor_is_fuseable(moe_out)) return false;
    if (!htp_same_tensor_data(add_src, moe_out)) return false;

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t T = experts->ne[2];
    if (D <= 0 || (D & 31) != 0 || K < 2 || K > 16 || T <= 0 || experts->ne[3] != 1) return false;
    if (shexp->ne[0] != D || shexp->ne[1] != T || shexp->ne[2] != 1 || shexp->ne[3] != 1) return false;
    if (s_gate->ne[0] != 1 || s_gate->ne[1] != T || s_gate->ne[2] != 1 || s_gate->ne[3] != 1) return false;
    if (dst->ne[0] != D || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1) return false;

    // Exact in-place dst==shexp is safe (row-by-row); partial overlap with shexp is rejected.
    if (htp_inplace_overlap_unsafe(dst, shexp)) return false;

    const bool ov_experts = htp_tensors_overlap(dst, experts);
    const bool ov_weights = htp_tensors_overlap(dst, weights);
    const bool ov_sgate   = htp_tensors_overlap(dst, s_gate);
    if ((ov_experts || ov_weights || ov_sgate) && htp_session_mdev_count(sess) > 1) return false;

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_vtcm    = ((size_t) K * (size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t sg_vtcm   = ((size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t in_slot   = ((size_t) K * (size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t sh_slot   = ((size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t out_slot  = ((size_t) D * sizeof(float) + 255u) & ~255u;
    size_t saved_vtcm = 0;
    if (ov_experts) {
        const size_t n_ov_max = (size_t) ((T + K - 1) / K) + 2u;
        saved_vtcm = (n_ov_max * (size_t) D * sizeof(float) + 255u) & ~255u;
    }
    const size_t min_vtcm = w_vtcm + sg_vtcm + saved_vtcm + (size_t) n_hvx * 2u * (in_slot + sh_slot + out_slot);
    if (min_vtcm > htp_session_vtcm_size(sess) || min_vtcm > UINT32_MAX) return false;

    htp_binary_kernel_params kp {};
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) min_vtcm;

    wsum_op.opcode  = HTP_OP_ADD;
    wsum_op.inputs  = { experts, weights, shexp, s_gate };
    wsum_op.outputs = { dst };
    memset(wsum_op.params, 0, sizeof(wsum_op.params));
    wsum_op.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
    wsum_op.set_kparams(kp);
    if (shexp_op.node) {
        wsum_op.fused.push_back(shexp_op.node);
    }
    for (const auto * f : shexp_op.fused) {
        wsum_op.fused.push_back(f);
    }
    return true;
}

// Fold trailing residual ADD(ffn_out, res_in) into WEIGHTED_SUM_SHEXP as optional src[4]:
//   dst[D, T] = sum_k(experts[D, k, t] * weights[k, t]) + shexp[D, t] * s_gate[t] + res_in[D, t]
// Eliminates 40 residual ADD ops/step on Qwen3.5-MoE with 0 wire ABI change and 0 ULP drift.
bool fuse_wsum_shexp_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_ADD || prev.params[15] != HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP) return false;
    if (cur.opcode  != HTP_OP_ADD || cur.params[15]  != HTP_BINARY_VARIANT_NONE) return false;
    if (!cur.fused.empty()) return false;
    if (prev.inputs.size() != 4 || prev.outputs.size() != 1) return false;
    if (cur.inputs.size()  != 2 || cur.outputs.size()  != 1) return false;

    const ggml_tensor * res_in = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &res_in)) return false;

    const ggml_tensor * wsum_dst = prev.outputs[0];
    const ggml_tensor * prev_in  = (res_in == cur.src1()) ? cur.src0() : cur.src1();
    const ggml_tensor * dst      = cur.outputs[0];
    if (!wsum_dst || !prev_in || !res_in || !dst) return false;

    const ggml_tensor * experts = prev.inputs[0];
    const ggml_tensor * weights = prev.inputs[1];
    const ggml_tensor * shexp   = prev.inputs[2];
    const ggml_tensor * s_gate  = prev.inputs[3];
    if (!experts || !weights || !shexp || !s_gate) return false;

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t T = experts->ne[2];
    if (D <= 0 || (D & 31) != 0 || K < 2 || K > 16 || T <= 0 || experts->ne[3] != 1) return false;

    if (res_in->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (!ggml_are_same_shape(prev_in, wsum_dst) || !ggml_are_same_stride(prev_in, wsum_dst)) return false;
    if (res_in->ne[0] != D || res_in->ne[1] != T || res_in->ne[2] != 1 || res_in->ne[3] != 1) return false;
    if (dst->ne[0]    != D || dst->ne[1]    != T || dst->ne[2]    != 1 || dst->ne[3]    != 1) return false;
    if (!ggml_is_contiguous(res_in) || !ggml_is_contiguous(dst)) return false;
    if (htp_session_tensor_is_extended(sess, res_in) || htp_session_tensor_is_extended(sess, dst)) return false;

    // Exact in-place dst==shexp or dst==res_in is safe token-by-token; partial overlap is rejected.
    if (htp_inplace_overlap_unsafe(dst, shexp) || htp_inplace_overlap_unsafe(dst, res_in)) return false;

    const bool ov_experts = htp_tensors_overlap(dst, experts);
    const bool ov_weights = htp_tensors_overlap(dst, weights);
    const bool ov_sgate   = htp_tensors_overlap(dst, s_gate);
    if ((ov_experts || ov_weights || ov_sgate) && htp_session_mdev_count(sess) > 1) return false;

    const uint32_t max_hvx = htp_session_n_hvx(sess);
    const uint32_t n_hvx   = (uint32_t) std::min<int64_t>(max_hvx > 0 ? max_hvx : 1, T);
    const size_t w_vtcm    = ((size_t) K * (size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t sg_vtcm   = ((size_t) T * sizeof(float) + 255u) & ~255u;
    const size_t in_slot   = ((size_t) K * (size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t sh_slot   = ((size_t) D * sizeof(float) + 255u) & ~255u;
    const size_t res_slot  = sh_slot;
    const size_t out_slot  = ((size_t) D * sizeof(float) + 255u) & ~255u;
    size_t saved_vtcm = 0;
    if (ov_experts) {
        const size_t n_ov_max = (size_t) ((T + K - 1) / K) + 2u;
        saved_vtcm = (n_ov_max * (size_t) D * sizeof(float) + 255u) & ~255u;
    }
    const size_t min_vtcm = w_vtcm + sg_vtcm + saved_vtcm + (size_t) n_hvx * 2u * (in_slot + sh_slot + res_slot + out_slot);
    if (min_vtcm > htp_session_vtcm_size(sess) || min_vtcm > UINT32_MAX) return false;

    htp_binary_kernel_params kp {};
    kp.n_hvx     = n_hvx;
    kp.vtcm_size = (uint32_t) min_vtcm;

    prev.inputs.push_back(res_in);
    prev.outputs = { dst };
    prev.set_kparams(kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

bool fuse_swiglu_mul_mat_id(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GLU_SWIGLU || prev.params[15] != HTP_GLU_VARIANT_NONE || prev.outputs.size() != 1) {
        return false;
    }
    const bool slab   = cur.opcode == HTP_OP_MUL_MAT_ID_SLAB;
    const bool slab_n = cur.opcode == HTP_OP_MUL_MAT_ID_SLAB_N;
    const bool chunks = cur.opcode == HTP_OP_MUL_MAT_ID_CHUNKS;
    if ((!slab && !slab_n && !chunks && (cur.opcode != HTP_OP_MUL_MAT_ID || cur.inputs.size() != 3)) ||
        (slab   && (cur.inputs.size() != 4 || cur.inputs.size() + 1 > HTP_OP_MAX_INPUTS)) ||
        (slab_n && (cur.inputs.size() < 4  || cur.inputs.size() > HTP_OP_MAX_INPUTS)) ||
        (chunks && (cur.inputs.size() != 4 || cur.inputs.size() + 1 > HTP_OP_MAX_INPUTS)) ||
        cur.params[15] != HTP_MM_VARIANT_NONE || cur.outputs.size() != 1) {
        return false;
    }
    const bool use_colocated_up = slab_n && (cur.inputs.size() + 1 > HTP_OP_MAX_INPUTS);

    // Recover the uncollapsed graph tensors for gate, up, and swiglu_out:
    // htp_opnode_collapse() may have 2D-collapsed prev.inputs/prev.outputs.
    const ggml_tensor * swiglu_out = nullptr;
    const ggml_tensor * gate       = nullptr;
    const ggml_tensor * up         = nullptr;
    const ggml_tensor * paired_src = nullptr;
    ggml_tensor gate_dummy {};
    ggml_tensor up_dummy {};

    if (prev.node && prev.node->op == GGML_OP_GLU) {
        swiglu_out = prev.node;
        if (prev.node->src[1] != nullptr) {
            gate = prev.node->src[0];
            up   = prev.node->src[1];
        } else if (prev.node->src[0] != nullptr) {
            paired_src = prev.node->src[0];
            if (paired_src->type != GGML_TYPE_F32 ||
                paired_src->ne[0] != 2 * swiglu_out->ne[0] ||
                paired_src->nb[0] != sizeof(float)) {
                return false;
            }
            const bool   swapped    = (prev.params[1] != 0);
            const size_t half_bytes = (size_t) swiglu_out->ne[0] * sizeof(float);
            gate_dummy = *paired_src;
            up_dummy   = *paired_src;
            gate_dummy.ne[0] = swiglu_out->ne[0];
            up_dummy.ne[0]   = swiglu_out->ne[0];
            if (swapped) {
                gate_dummy.data = (uint8_t *) paired_src->data + half_bytes;
            } else {
                up_dummy.data = (uint8_t *) paired_src->data + half_bytes;
            }
            gate = &gate_dummy;
            up   = &up_dummy;
        } else {
            return false;
        }
    } else if (prev.node && prev.node->op == GGML_OP_UNARY &&
               prev.fused.size() == 1 && prev.fused[0] && prev.fused[0]->op == GGML_OP_MUL) {
        swiglu_out = prev.fused[0];
        gate       = prev.node->src[0];
        if (swiglu_out->src[0] == prev.node) {
            up = swiglu_out->src[1];
        } else if (swiglu_out->src[1] == prev.node) {
            up = swiglu_out->src[0];
        } else {
            return false;
        }
    } else {
        return false;
    }

    const ggml_tensor * down_exps = cur.src0();
    const ggml_tensor * act       = cur.src1();
    const ggml_tensor * ids       = cur.inputs[2];
    const ggml_tensor * dst       = cur.dst();
    if (!down_exps || !act || !ids || !dst || !gate || !up || !swiglu_out) {
        return false;
    }

    if (!ggml_hexagon_tensor_is_fuseable(swiglu_out)) {
        return false;
    }
    if ((cur.node && cur.node->src[1] != swiglu_out) ||
        !htp_same_tensor_data(act, swiglu_out) ||
        !ggml_are_same_shape(act, swiglu_out) ||
        !ggml_are_same_stride(act, swiglu_out)) {
        return false;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        act->type != GGML_TYPE_F32  || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_are_same_shape(gate, act) || !ggml_are_same_shape(up, act)) {
        return false;
    }
    if (gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) || gate->ne[3] != 1) {
        return false;
    }

    const bool gate_ext = paired_src ? htp_session_tensor_is_extended(sess, paired_src)
                                     : (htp_session_tensor_is_extended(sess, gate) ||
                                        htp_session_tensor_is_extended(sess, up));
    if (gate_ext) {
        return false;
    }

    if (htp_tensors_overlap(dst, ids) || htp_tensors_overlap(dst, down_exps)) {
        return false;
    }
    if (slab_n) {
        for (size_t i = 3; i < cur.inputs.size(); ++i) {
            if (!cur.inputs[i] || htp_tensors_overlap(dst, cur.inputs[i])) {
                return false;
            }
        }
    }
    int64_t coloc_up_delta = 0;
    if (use_colocated_up) {
        // K=8 MUL_MAT_ID_SLAB_N already fills all HTP_OP_MAX_INPUTS (10) input slots
        // ({w0, gate, ids, w1..w7}). Encode `up` as a signed 64-bit byte offset from `gate`
        // in op_params[4..5] when both tensors live inside the same ggml_backend_buffer_t
        // with identical shape/type/strides and verified bounds (zero wire-ABI change).
        if (!ggml_are_same_stride(gate, up)) {
            return false;
        }
        const ggml_backend_buffer_t buf = gate->buffer;
        if (!buf || buf != up->buffer || !buf->iface.get_base || buf->size == 0) {
            return false;
        }
        if (!gate->data || !up->data) {
            return false;
        }
        const size_t span_bytes = ggml_nbytes(gate);
        if (span_bytes == 0 || span_bytes != ggml_nbytes(up)) {
            return false;
        }
        const uintptr_t buf_base = (uintptr_t) buf->iface.get_base(buf);
        const size_t    buf_size = buf->size;
        const uintptr_t pg       = (uintptr_t) gate->data;
        const uintptr_t pu       = (uintptr_t) up->data;
        if (buf_base == 0 || pg < buf_base || pu < buf_base) {
            return false;
        }
        const size_t off_g = (size_t) (pg - buf_base);
        const size_t off_u = (size_t) (pu - buf_base);
        if (off_g > buf_size || span_bytes > buf_size - off_g) {
            return false;
        }
        if (off_u > buf_size || span_bytes > buf_size - off_u) {
            return false;
        }
        coloc_up_delta = (int64_t) off_u - (int64_t) off_g;
    }
    const bool ov_gate_up = paired_src ? htp_tensors_overlap(dst, paired_src)
                                       : (htp_tensors_overlap(dst, gate) || htp_tensors_overlap(dst, up));

    htp_mm_kernel_params kparams = *cur.kparams<htp_mm_kernel_params>();
    if (kparams.n_hmx > 0) {
        // On HMX prefill (large T, e.g. u1024), fusing SWIGLU into scattered HMX activation
        // gather doubles cold scattered DDR reads (gate+up vs swiglu_out), adds HVX transcendental
        // compute on the HMX pipeline critical path, and requires +78 MiB peak compute RAM to keep
        // gate/up alive across down. Unfused sequential DMA SWIGLU + HMX MUL_MAT_ID is ~500 ms
        // faster on SM8850 v81 3.3K prefill. Default to HVX-only (decode/verify); opt-in for A/B
        // via GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1.
        if (!ggml_hexagon_cfg_resolve_fuse_swiglu_mmid_hmx()) {
            return false;
        }
        if (kparams.kernel_type != HTP_MM_KERNEL_HMX_2D) {
            return false;
        }
        // Avoid read amplification when a single activation row is broadcast across >1 experts.
        if (act->ne[1] != ids->ne[0]) {
            return false;
        }
        if ((((uintptr_t) gate->data | (uintptr_t) up->data) & 127u) != 0) {
            return false;
        }
        if ((gate->ne[1] > 1 && (gate->nb[1] & 127u) != 0) ||
            (gate->ne[2] > 1 && (gate->nb[2] & 127u) != 0) ||
            (up->ne[1]   > 1 && (up->nb[1]   & 127u) != 0) ||
            (up->ne[2]   > 1 && (up->nb[2]   & 127u) != 0)) {
            return false;
        }
        if (ov_gate_up) {
            HEX_VERBOSE("ggml-hex: %s skip SWIGLU+MUL_MAT_ID HMX fusion: dst overlaps gate/up\n",
                        htp_session_name(sess));
            return false;
        }
    } else {
        if (!ggml_hexagon_tensor_is_tiled(down_exps) ||
            (kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_ROW &&
             kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_BLOCK)) {
            return false;
        }
        // On single-device HVX, all gate/up rows are staged & quantized into VTCM before any
        // byte of dst is written (including deferred zero_skipped_dst_rows), so dst overlapping
        // gate/up is safe. On multi-device, another device may still be reading gate/up.
        if (ov_gate_up && htp_session_mdev_count(sess) > 1) {
            HEX_VERBOSE("ggml-hex: %s skip SWIGLU+MUL_MAT_ID HVX fusion: mdev dst overlaps gate/up\n",
                        htp_session_name(sess));
            return false;
        }
        const int      wtype     = (down_exps->type == GGML_TYPE_F32 || down_exps->type == GGML_TYPE_BF16)
                                   ? GGML_TYPE_F16 : down_exps->type;
        const uint32_t ne10      = (uint32_t) act->ne[0];
        const uint32_t act_nrows = (uint32_t) (act->ne[1] * act->ne[2] * act->ne[3]);
        const uint32_t n_hvx     = kparams.n_hvx;
        if (n_hvx == 0 || act_nrows == 0) {
            return false;
        }
        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(&L, kparams.kernel_type, wtype, ne10, act_nrows, n_hvx,
                                     0, down_exps->nb[1], kparams.act_row_size, 0, kparams.n_prefetch, true, false);
        const size_t stage_bytes = htp_mm_hvx_swiglu_stage_bytes(ne10, act_nrows, n_hvx);
        const size_t fused_vtcm  = L.off_act + L.act_bytes + std::max(L.src0_bytes, stage_bytes);
        if (fused_vtcm > htp_session_vtcm_size(sess)) {
            HEX_VERBOSE("ggml-hex: %s skip SWIGLU+MUL_MAT_ID HVX fusion: VTCM needed (%zu) > budget (%zu)\n",
                        htp_session_name(sess), fused_vtcm, htp_session_vtcm_size(sess));
            return false;
        }
        kparams.vtcm_size = (int32_t) fused_vtcm;
    }

    if (paired_src) {
        gate = prev.add_dummy(gate_dummy);
        if (!use_colocated_up) {
            up = prev.add_dummy(up_dummy);
        }
    }

    prev.opcode  = slab   ? HTP_OP_MUL_MAT_ID_SLAB
                 : slab_n ? HTP_OP_MUL_MAT_ID_SLAB_N
                 : chunks ? HTP_OP_MUL_MAT_ID_CHUNKS
                          : HTP_OP_MUL_MAT_ID;
    if (use_colocated_up) {
        prev.inputs = { down_exps, gate, ids };
        for (size_t i = 3; i < cur.inputs.size(); ++i) {
            prev.inputs.push_back(cur.inputs[i]);
        }
    } else {
        prev.inputs = { down_exps, gate, ids, up };
        if (slab || slab_n || chunks) {
            for (size_t i = 3; i < cur.inputs.size(); ++i) {
                prev.inputs.push_back(cur.inputs[i]);
            }
        }
    }
    prev.outputs = { dst };
    memcpy(prev.params, cur.params, sizeof(prev.params));
    if (use_colocated_up) {
        htp_mm_pack_i64_params(prev.params, 4u, coloc_up_delta);
        prev.params[6]  = 0;
        prev.params[15] = HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED;
    } else {
        prev.params[15] = HTP_MM_VARIANT_SWIGLU_MMID;
    }
    prev.set_kparams(kparams);
    prev.fused.push_back(cur.node);
    return true;
}

// Helper: extract (gate, up, swiglu_out) from an HTP_OP_GLU_SWIGLU opnode.
static bool htp_extract_swiglu_tensors(
        const htp_opnode & sw,
        const ggml_tensor *& gate_out,
        const ggml_tensor *& up_out,
        const ggml_tensor *& dst_out,
        const ggml_tensor *& paired_out,
        ggml_tensor & gate_dummy,
        ggml_tensor & up_dummy) {
    gate_out = up_out = dst_out = paired_out = nullptr;
    if (sw.opcode != HTP_OP_GLU_SWIGLU || sw.params[15] != HTP_GLU_VARIANT_NONE || sw.outputs.size() != 1) {
        return false;
    }
    if (sw.node && sw.node->op == GGML_OP_GLU) {
        dst_out = sw.node;
        if (sw.node->src[1] != nullptr) {
            gate_out = sw.node->src[0];
            up_out   = sw.node->src[1];
            return true;
        }
        if (sw.node->src[0] != nullptr) {
            paired_out = sw.node->src[0];
            if (paired_out->type != GGML_TYPE_F32 ||
                paired_out->ne[0] != 2 * dst_out->ne[0] ||
                paired_out->nb[0] != sizeof(float)) {
                return false;
            }
            const bool swapped = (sw.params[1] != 0);
            const size_t half_bytes = (size_t) dst_out->ne[0] * sizeof(float);
            gate_dummy = *paired_out;
            up_dummy   = *paired_out;
            gate_dummy.ne[0] = dst_out->ne[0];
            up_dummy.ne[0]   = dst_out->ne[0];
            if (swapped) {
                gate_dummy.data = (uint8_t *) paired_out->data + half_bytes;
            } else {
                up_dummy.data   = (uint8_t *) paired_out->data + half_bytes;
            }
            gate_out = &gate_dummy;
            up_out   = &up_dummy;
            return true;
        }
        return false;
    }
    if (sw.node && sw.node->op == GGML_OP_UNARY &&
        sw.fused.size() == 1 && sw.fused[0] && sw.fused[0]->op == GGML_OP_MUL) {
        dst_out  = sw.fused[0];
        gate_out = sw.node->src[0];
        if (dst_out->src[0] == sw.node) {
            up_out = dst_out->src[1];
            return true;
        }
        if (dst_out->src[1] == sw.node) {
            up_out = dst_out->src[0];
            return true;
        }
    }
    return false;
}

// Fuse a gate/up NX pair with SwiGLU. Routed projections keep their IDs
// in src[3] and one private intermediate in dst[1] for activation staging.
bool htp_fusion_try_fuse_nx_swiglu(const struct ggml_hexagon_session * sess, struct htp_opnode & nx_op, const struct htp_opnode & swiglu_op) {
    const bool routed = nx_op.opcode == HTP_OP_MUL_MAT_ID_NX;
    if (!htp_fusion_enabled(routed ? HTP_FUSE_MUL_MAT_ID_NX : HTP_FUSE_MUL_MAT_NX) ||
        !htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID)) {
        return false;
    }
    if ((nx_op.node && strstr(nx_op.node->name, "/q4_nf") != nullptr) ||
        (swiglu_op.node && strstr(swiglu_op.node->name, "/q4_nf") != nullptr)) {
        return false;
    }
    if ((!routed && nx_op.opcode != HTP_OP_MUL_MAT_NX) || nx_op.params[15] != HTP_MM_VARIANT_NONE ||
        nx_op.inputs.size() != (routed ? 4 : 3) || nx_op.outputs.size() != 2) {
        return false;
    }

    const auto * kp = nx_op.kparams<htp_mm_kernel_params>();
    if (kp->n_hmx == 0 || (!routed && kp->pipeline == 0) || kp->n_weights != 2) {
        return false;
    }

    const ggml_tensor * gate = nullptr, * up = nullptr, * sw_dst = nullptr, * paired = nullptr;
    ggml_tensor gd {}, ud {};
    if (!htp_extract_swiglu_tensors(swiglu_op, gate, up, sw_dst, paired, gd, ud) || paired != nullptr) {
        return false;
    }

    const ggml_tensor * w0   = nx_op.inputs[0];
    const ggml_tensor * w1   = nx_op.inputs[1];
    const ggml_tensor * act  = nx_op.inputs[2];
    const ggml_tensor * out0 = nx_op.outputs[0];
    const ggml_tensor * out1 = nx_op.outputs[1];
    if (!w0 || !w1 || !act || !out0 || !out1 || !gate || !up || !sw_dst) {
        return false;
    }
    if (kp->n_chunk <= 0 || kp->m_chunk <= 0) {
        return false;
    }

    if (w0->ne[0] != w1->ne[0] || w0->ne[1] != w1->ne[1] || w0->type != w1->type || (w0->ne[0] & 31) != 0 ||
        (w0->ne[1] & 31) != 0 || w0->ne[3] != 1 || w1->ne[3] != 1 || act->ne[3] != 1 ||
        (!routed && (w0->ne[2] != 1 || w1->ne[2] != 1 || act->ne[2] != 1))) {
        return false;
    }

    if (!ggml_hexagon_tensor_is_fuseable(out0) || !ggml_hexagon_tensor_is_fuseable(out1)) {
        return false;
    }
    if (out0->type != GGML_TYPE_F32 || out1->type != GGML_TYPE_F32 || sw_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(out0, sw_dst) || !ggml_are_same_shape(out1, sw_dst) || (!routed && sw_dst->ne[2] != 1) ||
        sw_dst->ne[3] != 1 || sw_dst->nb[0] != sizeof(float)) {
        return false;
    }

    const ggml_tensor * gate_w = nullptr;
    const ggml_tensor * up_w   = nullptr;
    // Both projection results disappear. A same-address view could have other
    // readers even when the projection itself has just one direct consumer.
    if (out0 == gate && out1 == up) {
        gate_w = w0;
        up_w   = w1;
    } else if (out0 == up && out1 == gate) {
        gate_w = w1;
        up_w   = w0;
    } else {
        return false;
    }

    if ((!routed && htp_tensors_overlap(sw_dst, act)) || htp_tensors_overlap(sw_dst, gate_w) ||
        htp_tensors_overlap(sw_dst, up_w)) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, sw_dst)) {
        return false;
    }

    if (routed) {
        const ggml_tensor * ids = nx_op.inputs[3];
        // One of the two allocations becomes A8 scratch. Use the graph's
        // private-buffer proof even when VTCM pinning itself is disabled.
        if (!(ggml_hexagon_tensor_get_flags(out0) & HTP_TENSOR_HOST_PINNABLE) ||
            !(ggml_hexagon_tensor_get_flags(out1) & HTP_TENSOR_HOST_PINNABLE)) {
            return false;
        }
        // A 64-row IQ3 pair with one K group, eight workers and cached
        // activation scales fits in 4 MiB. Larger routes run in chunks.
        if (!ids || opt_arch < 79 || htp_session_mdev_count(sess) > 1 ||
            htp_session_vtcm_size(sess) < 4 * 1024 * 1024 || !kp->n_hvx || kp->n_hvx > 8 || nx_op.params[0] ||
            kp->slab_n_slots || kp->w8a8_fwht > 1 ||
            !htp_mm_w8_expert_swiglu(w0->type, w0->ne[0], w0->ne[1], act->ne[2], ids->ne[0], kp->w8a8_group_tiles)) {
            return false;
        }
        const size_t tiles     = size_t(w0->ne[0]) / htp_tensor_get_tile_k(w0->type);
        const size_t row_bytes = tiles * htp_tensor_get_tile_size(w0->type) / 32;
        if (!ggml_hexagon_tensor_is_tiled(w0) || !ggml_hexagon_tensor_is_tiled(w1) || !ggml_are_same_shape(w0, w1) ||
            w0->nb[1] != row_bytes || w1->nb[1] != row_bytes || act->ne[0] != w0->ne[0] || act->ne[1] != 1 ||
            ids->ne[1] != act->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1 || act->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || sw_dst != swiglu_op.node ||
            sw_dst->ne[0] != w0->ne[1] || sw_dst->ne[1] != ids->ne[0] || sw_dst->ne[2] != act->ne[2]) {
            return false;
        }
        // ggml_is_contiguous ignores singleton strides. The DSP checks both even for ne[1] == 1.
        const auto aligned = [](const ggml_tensor * t) {
            return t->data && ((uintptr_t(t->data) | t->nb[1] | t->nb[2]) & 127) == 0;
        };
        if (!ggml_is_contiguous(act) || !ggml_is_contiguous(sw_dst) || !ggml_is_contiguous(out0) ||
            !ggml_is_contiguous(out1) || !aligned(act) || !aligned(sw_dst) || htp_session_tensor_is_extended(sess, act) ||
            htp_session_tensor_is_extended(sess, ids) || htp_tensors_overlap(sw_dst, ids)) {
            return false;
        }
        // The allocator may put the SwiGLU result over the activation.
        // Retain one private gate/up buffer for the complete A8 input, so the
        // DSP can finish reading the activation before the first store.
        const auto can_stage = [&](const ggml_tensor * t) {
            return t->data && !(uintptr_t(t->data) & 127) && !htp_session_tensor_is_extended(sess, t) &&
                   !htp_tensors_overlap(t, sw_dst) && !htp_tensors_overlap(t, act) && !htp_tensors_overlap(t, ids) &&
                   !htp_tensors_overlap(t, gate_w) && !htp_tensors_overlap(t, up_w);
        };
        const ggml_tensor * scratch = can_stage(out0) ? out0 : can_stage(out1) ? out1 : nullptr;
        if (!scratch) {
            return false;
        }
        nx_op.inputs     = { gate_w, up_w, act, ids };
        nx_op.outputs    = { sw_dst, scratch };
        nx_op.params[15] = HTP_MM_VARIANT_NX_SWIGLU;
        nx_op.fused.push_back(sw_dst);
        return true;
    }

    // For multi-chunk wide dense FFNs (n_ff > n_chunk), prefer reserving 4 HMX output tile
    // buffers (two {gate, up} pairs) in VTCM so hmx_mm_nx_swiglu_2d_f32 runs the 4-slot
    // zero-bubble pipeline (overlapping HVX SwiGLU+store of chunk i-1 with BOTH G_i and U_i
    // HMX computes back-to-back). Preserve m_chunk unchanged and trim n_chunk by at most a few
    // 32-col tiles if needed; fall back to 3-slot pipeline if 4 slots would over-trim n_chunk.
    htp_mm_kernel_params new_kp = *kp;
    if (w0->ne[1] > new_kp.n_chunk) {
        const size_t vtcm_budget = htp_session_vtcm_size(sess);
        const bool is_tiled      = (new_kp.tile_size > 0);
        const uint32_t k_dim     = is_tiled
            ? (uint32_t) hex_round_up((size_t) gate_w->ne[0], HTP_MM_HMX_TILE_N_COLS)
            : (uint32_t) act->ne[0];
        if ((k_dim & 31u) != 0u || htp_tensor_get_row_size((int) gate_w->type, k_dim) == 0u) {
            return false;
        }
        const int32_t orig_nc    = (new_kp.n_chunk & ~31);
        const int32_t min_nc_p4  = std::max<int32_t>((int32_t) HTP_MM_HMX_TILE_N_COLS, (orig_nc / 2) & ~31);
        bool fitted = false;
        for (int32_t nc = orig_nc; nc >= min_nc_p4; nc -= (int32_t) HTP_MM_HMX_TILE_N_COLS) {
            struct htp_mm_hmx_vtcm_layout L;
            htp_mm_hmx_vtcm_layout_build(
                &L, HTP_MM_KERNEL_HMX_2D, (int) gate_w->type, k_dim,
                (size_t) new_kp.m_chunk, (size_t) nc, 1u, true,
                (uint32_t) new_kp.n_act_hvx, (uint32_t) new_kp.aligned_tile_size, 0u);
            const size_t off_dst2   = hex_align_up(L.total_bytes, HTP_MM_HMX_TILE_SIZE);
            const size_t off_dst3   = hex_align_up(off_dst2 + L.output_area_bytes, HTP_MM_HMX_TILE_SIZE);
            const size_t total_need = off_dst3 + L.output_area_bytes;
            if (total_need <= vtcm_budget) {
                new_kp.n_chunk   = nc;
                new_kp.vtcm_size = (int32_t) total_need;
                fitted = true;
                break;
            }
        }
        if (!fitted) {
            for (int32_t nc = orig_nc; nc >= (int32_t) HTP_MM_HMX_TILE_N_COLS; nc -= (int32_t) HTP_MM_HMX_TILE_N_COLS) {
                struct htp_mm_hmx_vtcm_layout L;
                htp_mm_hmx_vtcm_layout_build(
                    &L, HTP_MM_KERNEL_HMX_2D, (int) gate_w->type, k_dim,
                    (size_t) new_kp.m_chunk, (size_t) nc, 1u, true,
                    (uint32_t) new_kp.n_act_hvx, (uint32_t) new_kp.aligned_tile_size, 0u);
                const size_t off_dst2   = hex_align_up(L.total_bytes, HTP_MM_HMX_TILE_SIZE);
                const size_t total_need = off_dst2 + L.output_area_bytes;
                if (total_need <= vtcm_budget) {
                    new_kp.n_chunk   = nc;
                    new_kp.vtcm_size = (int32_t) total_need;
                    fitted = true;
                    break;
                }
            }
        }
        if (!fitted) {
            return false;
        }
    }

    nx_op.inputs  = { gate_w, up_w, act };
    nx_op.outputs = { sw_dst };
    nx_op.params[15] = HTP_MM_VARIANT_NX_SWIGLU;
    nx_op.set_kparams(new_kp);
    if (swiglu_op.node) {
        nx_op.fused.push_back(swiglu_op.node);
    }
    for (const auto * f : swiglu_op.fused) {
        nx_op.fused.push_back(f);
    }
    return true;
}

// Helper: find largest (n_chunk_up, n_chunk_dn) fitting VTCM for HTP_MM_VARIANT_FFN_SWIGLU(_SGATE).
static bool htp_solve_ffn_swiglu_vtcm(
        const ggml_hexagon_session * sess,
        const ggml_tensor * gate_w,
        const ggml_tensor * down_w,
        uint32_t m_rows,
        bool has_sgate,
        htp_mm_kernel_params & kp) {
    const size_t vtcm_budget = htp_session_vtcm_size(sess);
    const int wtype_up = (gate_w->type == GGML_TYPE_F32 || gate_w->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : gate_w->type;
    const int wtype_dn = (down_w->type == GGML_TYPE_F32 || down_w->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : down_w->type;

    const uint32_t k_up  = (uint32_t) gate_w->ne[0];
    const uint32_t n_ff  = (uint32_t) gate_w->ne[1];
    const uint32_t d_out = (uint32_t) down_w->ne[1];

    uint32_t nc_up = (uint32_t) std::min<int64_t>(kp.n_chunk > 0 ? kp.n_chunk : n_ff, n_ff);
    uint32_t nc_dn = (uint32_t) std::min<int64_t>(kp.down_n_chunk > 0 ? kp.down_n_chunk : d_out, d_out);
    nc_up = (nc_up & ~31u);
    nc_dn = (nc_dn & ~31u);
    if (nc_up < 32u) nc_up = 32u;
    if (nc_dn < 32u) nc_dn = 32u;

    struct htp_mm_hmx_ffn_vtcm_layout F;
    while (true) {
        htp_mm_hmx_ffn_vtcm_layout_build(
            &F, wtype_up, k_up, n_ff, nc_up, true, (uint32_t) kp.n_act_hvx, (uint32_t) kp.aligned_tile_size,
            wtype_dn, nc_dn, true, (uint32_t) kp.down_aligned_tile_size, m_rows, has_sgate);
        if (F.total_bytes <= vtcm_budget) {
            kp.n_chunk      = (int32_t) nc_up;
            kp.down_n_chunk = (int32_t) nc_dn;
            kp.vtcm_size    = (int32_t) F.total_bytes;
            return true;
        }
        // Shrink whichever phase dominates workspace bytes first.
        if (F.L_up.total_bytes >= F.L_dn.total_bytes && nc_up > 32u) {
            nc_up = std::max<uint32_t>(32u, (nc_up / 2u) & ~31u);
        } else if (nc_dn > 32u) {
            nc_dn = std::max<uint32_t>(32u, (nc_dn / 2u) & ~31u);
        } else if (nc_up > 32u) {
            nc_up = std::max<uint32_t>(32u, (nc_up / 2u) & ~31u);
        } else {
            return false;
        }
    }
}

// Fuse HTP_OP_MUL_MAT_NX[NX_SWIGLU] + HTP_OP_MUL_MAT(down_w) -> HTP_OP_MUL_MAT_NX[FFN_SWIGLU].
bool fuse_ffn_swiglu_down(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT_NX || prev.params[15] != HTP_MM_VARIANT_NX_SWIGLU ||
        prev.inputs.size() != 3 || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_MUL_MAT || cur.params[15] != HTP_MM_VARIANT_NONE ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }

    const ggml_tensor * gate_w = prev.inputs[0];
    const ggml_tensor * up_w   = prev.inputs[1];
    const ggml_tensor * act    = prev.inputs[2];
    const ggml_tensor * sw_out = prev.outputs[0];

    const ggml_tensor * down_w = cur.inputs[0];
    const ggml_tensor * sw_in  = cur.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!gate_w || !up_w || !act || !sw_out || !down_w || !sw_in || !dst) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(sw_out)) {
        return false;
    }
    if (!htp_same_tensor_data(sw_in, sw_out) ||
        !ggml_are_same_shape(sw_in, sw_out) ||
        !ggml_are_same_stride(sw_in, sw_out)) {
        return false;
    }

    htp_mm_kernel_params prev_kp = *prev.kparams<htp_mm_kernel_params>();
    const htp_mm_kernel_params * cur_kp = cur.kparams<htp_mm_kernel_params>();
    if (prev_kp.n_hmx == 0 || cur_kp->n_hmx == 0 ||
        prev_kp.pipeline == 0 || cur_kp->pipeline == 0 ||
        prev_kp.tile_size <= 0 || cur_kp->tile_size <= 0 ||
        cur_kp->kernel_type != HTP_MM_KERNEL_HMX_2D) {
        return false;
    }

    const int64_t k_up  = gate_w->ne[0];
    const int64_t n_ff  = gate_w->ne[1];
    const int64_t d_out = down_w->ne[1];
    const int64_t m     = act->ne[1] * act->ne[2] * act->ne[3];
    if (m <= 0 || m > HTP_MM_HMX_TILE_N_ROWS) {
        return false;
    }
    if (gate_w->type == GGML_TYPE_F32 || gate_w->type == GGML_TYPE_BF16 ||
        down_w->type == GGML_TYPE_F32 || down_w->type == GGML_TYPE_BF16) {
        return false;
    }
    const int tile_k_up = htp_tensor_get_tile_k(gate_w->type);
    const int tile_k_dn = htp_tensor_get_tile_k(down_w->type);
    if (tile_k_up <= 0 || tile_k_dn <= 0 || (k_up % tile_k_up) != 0 || (n_ff % tile_k_dn) != 0) {
        return false;
    }
    if (down_w->ne[0] != n_ff || down_w->ne[2] != 1 || down_w->ne[3] != 1 ||
        (k_up & 31) != 0 || (n_ff & 31) != 0 || (d_out & 31) != 0 ||
        act->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        dst->ne[0] != d_out || dst->ne[1] != m || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, dst) || htp_session_tensor_is_extended(sess, act)) {
        return false;
    }
    if (htp_tensors_overlap(dst, act) || htp_tensors_overlap(dst, gate_w) ||
        htp_tensors_overlap(dst, up_w) || htp_tensors_overlap(dst, down_w)) {
        return false;
    }

    prev_kp.down_n_chunk           = cur_kp->n_chunk;
    prev_kp.down_tile_size         = cur_kp->tile_size;
    prev_kp.down_aligned_tile_size = cur_kp->aligned_tile_size;
    if (!htp_solve_ffn_swiglu_vtcm(sess, gate_w, down_w, (uint32_t) m, /*has_sgate=*/ false, prev_kp)) {
        return false;
    }
    // Keep FFN_SWIGLU single-chunk on phase-1 (up/gate) so VTCM shrinking cannot re-introduce
    // multi-chunk non-pipelined HMX stalls.
    if (prev_kp.n_chunk < n_ff) {
        return false;
    }

    prev.inputs  = { gate_w, up_w, down_w, act };
    prev.outputs = { dst };
    prev.params[15] = HTP_MM_VARIANT_FFN_SWIGLU;
    prev.set_kparams(prev_kp);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    for (const auto * f : cur.fused) {
        prev.fused.push_back(f);
    }
    return true;
}

// Fuse standalone HTP_OP_GLU_SWIGLU + HTP_OP_MUL_MAT -> HTP_OP_MUL_MAT[HTP_MM_VARIANT_SWIGLU_MM].
// Covers HVX decode (m=1..3), dense FFNs, and any fallback when up/gate were not NX-fused.
bool fuse_swiglu_mul_mat(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_GLU_SWIGLU || prev.params[15] != HTP_GLU_VARIANT_NONE || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_MUL_MAT || cur.params[15] != HTP_MM_VARIANT_NONE ||
        cur.inputs.size() != 2 || cur.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * gate = nullptr, * up = nullptr, * swiglu_out = nullptr, * paired_src = nullptr;
    ggml_tensor gate_dummy {}, up_dummy {};
    if (!htp_extract_swiglu_tensors(prev, gate, up, swiglu_out, paired_src, gate_dummy, up_dummy)) {
        return false;
    }

    const ggml_tensor * down_w = cur.inputs[0];
    const ggml_tensor * act    = cur.inputs[1];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!down_w || !act || !dst || !gate || !up || !swiglu_out) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(swiglu_out)) {
        return false;
    }
    if ((cur.node && cur.node->src[1] != swiglu_out) ||
        !htp_same_tensor_data(act, swiglu_out) ||
        !ggml_are_same_shape(act, swiglu_out) ||
        !ggml_are_same_stride(act, swiglu_out)) {
        return false;
    }
    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        act->type != GGML_TYPE_F32  || dst->type != GGML_TYPE_F32 ||
        gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        gate->ne[2] != 1 || gate->ne[3] != 1 || up->ne[2] != 1 || up->ne[3] != 1 ||
        down_w->ne[2] != 1 || down_w->ne[3] != 1 ||
        !ggml_are_same_shape(gate, act) || !ggml_are_same_shape(up, act)) {
        return false;
    }

    const bool gate_ext = paired_src ? htp_session_tensor_is_extended(sess, paired_src)
                                     : (htp_session_tensor_is_extended(sess, gate) ||
                                        htp_session_tensor_is_extended(sess, up));
    if (gate_ext || htp_tensors_overlap(dst, down_w)) {
        return false;
    }
    const bool ov_gate_up = paired_src ? htp_tensors_overlap(dst, paired_src)
                                       : (htp_tensors_overlap(dst, gate) || htp_tensors_overlap(dst, up));

    htp_mm_kernel_params kparams = *cur.kparams<htp_mm_kernel_params>();
    if (kparams.n_hmx > 0) {
        if (kparams.kernel_type != HTP_MM_KERNEL_HMX_2D || ov_gate_up) {
            return false;
        }
    } else {
        if (!ggml_hexagon_tensor_is_tiled(down_w) ||
            (kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_ROW &&
             kparams.kernel_type != HTP_MM_KERNEL_HVX_QUANT_BLOCK)) {
            return false;
        }
        if (ov_gate_up && htp_session_mdev_count(sess) > 1) {
            return false;
        }
        const uint32_t act_nrows = (uint32_t) (act->ne[1] * act->ne[2] * act->ne[3]);
        if (kparams.m_chunk > 0 && (uint32_t) kparams.m_chunk < act_nrows) {
            return false;
        }
        const uint32_t n_hvx = kparams.n_hvx;
        if (n_hvx == 0 || act_nrows == 0) {
            return false;
        }
        const int wtype = (down_w->type == GGML_TYPE_F32 || down_w->type == GGML_TYPE_BF16)
                          ? GGML_TYPE_F16 : down_w->type;
        struct htp_mm_hvx_vtcm_layout L;
        htp_mm_hvx_vtcm_layout_build(&L, kparams.kernel_type, wtype, (uint32_t) act->ne[0], act_nrows, n_hvx,
                                     dst->nb[1], down_w->nb[1], kparams.act_row_size, 0, kparams.n_prefetch, false, false);
        const size_t stage_bytes = htp_mm_hvx_swiglu_stage_bytes((uint32_t) act->ne[0], act_nrows, n_hvx);
        const size_t fused_vtcm  = L.off_act + L.act_bytes + std::max(L.src0_bytes, stage_bytes);
        if (fused_vtcm > htp_session_vtcm_size(sess)) {
            return false;
        }
        kparams.vtcm_size = (int32_t) fused_vtcm;
    }

    if (paired_src) {
        gate = prev.add_dummy(gate_dummy);
        up   = prev.add_dummy(up_dummy);
    }

    prev.opcode  = HTP_OP_MUL_MAT;
    prev.inputs  = { down_w, gate, nullptr, up };
    prev.outputs = { dst };
    memcpy(prev.params, cur.params, sizeof(prev.params));
    prev.params[15] = HTP_MM_VARIANT_SWIGLU_MM;
    prev.set_kparams(kparams);
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

// Fuse HTP_OP_MUL_MAT(w, act) + HTP_OP_UNARY_SIGMOID -> HTP_OP_MUL_MAT[HTP_MM_VARIANT_SIGMOID].
// Eliminates 40x tiny [1, m] sigmoid dispatches (shared_expert_gate_sigmoid) across all batch sizes.
bool fuse_mul_mat_sigmoid(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT || prev.params[15] != HTP_MM_VARIANT_NONE ||
        prev.inputs.size() != 2 || prev.outputs.size() != 1) {
        return false;
    }
    if (cur.opcode != HTP_OP_UNARY_SIGMOID || cur.params[15] != HTP_UNARY_VARIANT_NONE ||
        cur.inputs.size() != 1 || cur.outputs.size() != 1) {
        return false;
    }

    const auto * kp = prev.kparams<htp_mm_kernel_params>();
    if (kp->n_hmx != 0) {
        return false;
    }

    const ggml_tensor * w      = prev.inputs[0];
    const ggml_tensor * act    = prev.inputs[1];
    const ggml_tensor * mm_out = prev.outputs[0];
    const ggml_tensor * sg_in  = cur.inputs[0];
    const ggml_tensor * dst    = cur.outputs[0];
    if (!w || !act || !mm_out || !sg_in || !dst) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(mm_out)) {
        return false;
    }
    if (mm_out->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || w->ne[3] != 1 || act->ne[2] != 1 || act->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (!htp_same_tensor_data(sg_in, mm_out) ||
        !ggml_are_same_shape(sg_in, mm_out) || !ggml_are_same_stride(sg_in, mm_out) ||
        !ggml_are_same_shape(dst, mm_out)   || !ggml_are_same_stride(dst, mm_out)) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, dst)) {
        return false;
    }
    if (htp_tensors_overlap(dst, w) || htp_tensors_overlap(dst, act)) {
        return false;
    }

    prev.outputs    = { dst };
    prev.params[15] = HTP_MM_VARIANT_SIGMOID;
    if (cur.node) {
        prev.fused.push_back(cur.node);
    }
    return true;
}

// Second-stage pair fusion:
//   HTP_OP_MUL_MAT_NX[FFN_SWIGLU](gate_w, up_w, down_w, cur -> ffn_sh)
// + HTP_OP_MUL_MAT[SIGMOID](gate_inp_w [K,1], cur -> shared_gate [1,M])
// -> HTP_OP_MUL_MAT_NX[FFN_SWIGLU_SGATE](gate_w, up_w, down_w, cur, gate_inp_w -> ffn_sh, shared_gate).
bool htp_fusion_try_fuse_ffn_sgate(const struct ggml_hexagon_session * sess, struct htp_opnode & ffn_op, const struct htp_opnode & sg_op) {
    if (!opt_opfusion || !htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) || !htp_fusion_enabled(HTP_FUSE_SWIGLU_MUL_MAT_ID)) {
        return false;
    }
    if ((ffn_op.node && strstr(ffn_op.node->name, "/q4_nf") != nullptr) ||
        (sg_op.node && strstr(sg_op.node->name, "/q4_nf") != nullptr)) {
        return false;
    }
    if (ffn_op.opcode != HTP_OP_MUL_MAT_NX || ffn_op.params[15] != HTP_MM_VARIANT_FFN_SWIGLU ||
        ffn_op.inputs.size() != 4 || ffn_op.outputs.size() != 1) {
        return false;
    }
    if (sg_op.opcode != HTP_OP_MUL_MAT || sg_op.params[15] != HTP_MM_VARIANT_SIGMOID ||
        sg_op.inputs.size() != 2 || sg_op.outputs.size() != 1) {
        return false;
    }
    if (htp_session_mdev_count(sess) > 1) {
        return false;
    }

    const ggml_tensor * gate_w  = ffn_op.inputs[0];
    const ggml_tensor * up_w    = ffn_op.inputs[1];
    const ggml_tensor * down_w  = ffn_op.inputs[2];
    const ggml_tensor * act     = ffn_op.inputs[3];
    const ggml_tensor * ffn_dst = ffn_op.outputs[0];

    const ggml_tensor * sgate_w = sg_op.inputs[0];
    const ggml_tensor * sg_act  = sg_op.inputs[1];
    const ggml_tensor * sg_dst  = sg_op.outputs[0];
    if (!gate_w || !up_w || !down_w || !act || !ffn_dst || !sgate_w || !sg_act || !sg_dst) {
        return false;
    }
    if (sgate_w->type != GGML_TYPE_F32 || sgate_w->ne[0] != gate_w->ne[0] ||
        sgate_w->ne[1] != 1 || sgate_w->ne[2] != 1 || sgate_w->ne[3] != 1 ||
        sgate_w->nb[0] != sizeof(float)) {
        return false;
    }
    if (!htp_same_tensor_data(sg_act, act) ||
        !ggml_are_same_shape(sg_act, act) || !ggml_are_same_stride(sg_act, act)) {
        return false;
    }
    const int64_t m = act->ne[1] * act->ne[2] * act->ne[3];
    if (m <= 0 || m > HTP_MM_HMX_TILE_N_ROWS ||
        sg_dst->type != GGML_TYPE_F32 || sg_dst->ne[0] != 1 || sg_dst->ne[1] != m ||
        sg_dst->ne[2] != 1 || sg_dst->ne[3] != 1) {
        return false;
    }
    // sgate_w is loaded solely via 64-bit DMA64 (dma_queue_push in hmx_mm_ffn_swiglu_2d_f32),
    // so DMA64-extended weight buffers are safe. sg_dst is written directly by HVX and must
    // remain within the 32-bit DSP VA window.
    if (htp_session_tensor_is_extended(sess, sg_dst)) {
        return false;
    }
    if (htp_tensors_overlap(sg_dst, ffn_dst) || htp_tensors_overlap(sg_dst, act) ||
        htp_tensors_overlap(sg_dst, sgate_w) || htp_tensors_overlap(ffn_dst, sgate_w)) {
        return false;
    }

    htp_mm_kernel_params kp = *ffn_op.kparams<htp_mm_kernel_params>();
    if (!htp_solve_ffn_swiglu_vtcm(sess, gate_w, down_w, (uint32_t) m, /*has_sgate=*/ true, kp)) {
        return false;
    }
    if (kp.n_chunk < gate_w->ne[1]) {
        return false;
    }

    ffn_op.inputs.push_back(sgate_w);
    ffn_op.outputs.push_back(sg_dst);
    ffn_op.params[15] = HTP_MM_VARIANT_FFN_SWIGLU_SGATE;
    ffn_op.set_kparams(kp);
    if (sg_op.node) {
        ffn_op.fused.push_back(sg_op.node);
    }
    for (const auto * f : sg_op.fused) {
        ffn_op.fused.push_back(f);
    }
    return true;
}

// Fused MoE Router 4->1 (or 3..7->1 with SIGMOID / ADD(exp_probs_b) / ARGSORT / unfused ROWNORM):
//   [SOFT_MAX | SIGMOID](logits [E, M]) -> [ADD(probs, bias [E])] -> (TOP_K | ARGSORT->VIEW)(scores, k)
//     -> GET_ROWS(probs_3d, idx) -> ROWNORM(cmin, cmax)
// Also supports pre-sigmoided probs (e.g., from MUL_MAT[SIGMOID]) starting at ADD or ARGSORT/TOP_K.
// Collapses into 1 HTP_OP_TOP_K (HTP_SORT_VARIANT_MOE_ROUTER) producing BOTH dsts[0]=idx and dsts[1]=weights.
bool htp_fusion_try_fuse_moe_router(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !opt_fuse_router) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 3) return false;

    const htp_opnode & last_op = ops[n_ops - 1];
    if (last_op.opcode != HTP_OP_DIV || last_op.outputs.size() != 1) {
        return false;
    }

    unsigned int tail_start = 0;
    const ggml_tensor * numer = nullptr;
    const ggml_tensor * dst_w = nullptr;
    float cmin = 0.0f;
    float cmax = INFINITY;

    if (last_op.params[15] == HTP_BINARY_VARIANT_ROWNORM) {
        if (last_op.inputs.size() != 1) return false;
        tail_start = n_ops - 1u;
        numer      = last_op.inputs[0];
        dst_w      = last_op.outputs[0];
        memcpy(&cmin, &last_op.params[0], sizeof(float));
        memcpy(&cmax, &last_op.params[1], sizeof(float));
    } else if (last_op.params[15] == HTP_BINARY_VARIANT_NONE) {
        if (last_op.inputs.size() != 2 || !last_op.node) return false;
        numer = last_op.node->src[0];
        dst_w = last_op.node;
        const ggml_tensor * divisor = last_op.node->src[1];
        if (!divisor || !ggml_hexagon_tensor_is_fuseable(divisor)) return false;

        if (n_ops >= 4 && ops[n_ops - 2].opcode == HTP_OP_SUM_ROWS &&
            ops[n_ops - 2].params[15] == HTP_SUM_ROWS_FLAG_CLAMP &&
            ops[n_ops - 2].outputs.size() == 1 && ops[n_ops - 2].dst() == divisor &&
            ops[n_ops - 2].node && ops[n_ops - 2].node->src[0] == numer) {
            tail_start = n_ops - 2u;
            memcpy(&cmin, &ops[n_ops - 2].params[0], sizeof(float));
            memcpy(&cmax, &ops[n_ops - 2].params[1], sizeof(float));
        } else if (n_ops >= 5 &&
                   ops[n_ops - 3].opcode == HTP_OP_SUM_ROWS &&
                   (ops[n_ops - 3].params[15] & HTP_SUM_ROWS_FLAG_CLAMP) == 0 &&
                   ops[n_ops - 2].opcode == HTP_OP_CLAMP &&
                   ops[n_ops - 3].outputs.size() == 1 && ops[n_ops - 2].outputs.size() == 1 &&
                   ops[n_ops - 2].node == divisor &&
                   ops[n_ops - 2].node && ops[n_ops - 2].node->src[0] == ops[n_ops - 3].dst() &&
                   ggml_hexagon_tensor_is_fuseable(ops[n_ops - 3].dst()) &&
                   ops[n_ops - 3].node && ops[n_ops - 3].node->src[0] == numer) {
            tail_start = n_ops - 3u;
            memcpy(&cmin, &ops[n_ops - 2].params[0], sizeof(float));
            memcpy(&cmax, &ops[n_ops - 2].params[1], sizeof(float));
        } else {
            return false;
        }
    } else {
        return false;
    }

    if (std::isnan(cmin) || std::isnan(cmax) || cmin > cmax) {
        return false;
    }
    if (tail_start < 2u) {
        return false;
    }

    const unsigned int tk_pos = tail_start - 2u;
    const unsigned int gr_pos = tail_start - 1u;

    const htp_opnode & op_tk = ops[tk_pos];
    const htp_opnode & op_gr = ops[gr_pos];

    if (op_gr.opcode != HTP_OP_GET_ROWS || op_gr.inputs.size() != 2 || op_gr.outputs.size() != 1) {
        return false;
    }

    const ggml_tensor * gr_src0 = op_gr.inputs[0];
    const ggml_tensor * gr_idx  = op_gr.inputs[1];
    const ggml_tensor * w_raw   = op_gr.outputs[0];
    if (!gr_src0 || !gr_idx || !w_raw || !numer || !dst_w) {
        return false;
    }
    if (!ggml_hexagon_tensor_is_fuseable(w_raw)) {
        return false;
    }

    const ggml_tensor * sel_scores = nullptr;
    const ggml_tensor * dst_idx    = nullptr;
    bool                idx_strided = false;

    if (op_tk.opcode == HTP_OP_TOP_K && op_tk.params[15] == HTP_SORT_VARIANT_NONE &&
        op_tk.inputs.size() == 1 && op_tk.outputs.size() == 1) {
        sel_scores = op_tk.inputs[0];
        dst_idx    = op_tk.outputs[0];
        if (!sel_scores || !dst_idx) return false;
        if (gr_idx != dst_idx && (!htp_same_tensor_data(gr_idx, dst_idx) || !ggml_are_same_layout(gr_idx, dst_idx))) {
            return false;
        }
        if (!ggml_is_contiguous(dst_idx)) {
            return false;
        }
    } else if (op_tk.opcode == HTP_OP_ARGSORT && op_tk.params[0] == GGML_SORT_ORDER_DESC &&
               op_tk.inputs.size() == 1 && op_tk.outputs.size() == 1) {
        sel_scores = op_tk.inputs[0];
        const ggml_tensor * argsort_out = op_tk.outputs[0];
        if (!sel_scores || !argsort_out || !ggml_hexagon_tensor_is_fuseable(argsort_out) ||
            !ggml_is_contiguous(argsort_out)) {
            return false;
        }
        if (gr_idx->op != GGML_OP_VIEW || gr_idx->view_src != argsort_out || gr_idx->view_offs != 0) {
            return false;
        }
        if (gr_idx->ne[1] != argsort_out->ne[1] || gr_idx->ne[2] != 1 || gr_idx->ne[3] != 1 ||
            (argsort_out->ne[1] > 1 && gr_idx->nb[1] != argsort_out->nb[1])) {
            return false;
        }
        dst_idx     = gr_idx;
        idx_strided = !ggml_is_contiguous(dst_idx);
    } else {
        return false;
    }

    // Match optional prefix before op_tk:
    //   1. SIGMOID -> ADD(probs, bias)
    //   2. SOFT_MAX (unmasked unit-scale)
    //   3. SIGMOID
    //   4. ADD(probs, bias) where probs is pre-sigmoided (MUL_MAT[SIGMOID])
    //   5. pre-sigmoided probs directly (MUL_MAT[SIGMOID] without bias)
    unsigned int        base         = tk_pos;
    const ggml_tensor * src0         = nullptr;
    const ggml_tensor * probs        = nullptr;
    const ggml_tensor * bias         = nullptr;
    uint32_t            router_flags = HTP_ROUTER_FLAG_NORM;
    bool                matched      = false;

    auto match_bias_add = [&](const htp_opnode & op_add, const ggml_tensor * expected_probs,
                              const ggml_tensor * & out_probs, const ggml_tensor * & out_bias) -> bool {
        if (op_add.opcode != HTP_OP_ADD || op_add.params[15] != HTP_BINARY_VARIANT_NONE ||
            op_add.inputs.size() != 2 || op_add.outputs.size() != 1) {
            return false;
        }
        if (op_add.outputs[0] != sel_scores || !ggml_hexagon_tensor_is_fuseable(sel_scores)) {
            return false;
        }
        const ggml_tensor * a = op_add.inputs[0];
        const ggml_tensor * b = op_add.inputs[1];
        if (!a || !b) return false;
        auto is_1d_bias = [](const ggml_tensor * t, const ggml_tensor * p) -> bool {
            return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                   t->ne[0] == p->ne[0] && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
                   !htp_same_tensor_data(t, p);
        };
        if (expected_probs != nullptr) {
            if (a == expected_probs && is_1d_bias(b, a)) {
                out_probs = a; out_bias = b; return true;
            }
            if (b == expected_probs && is_1d_bias(a, b)) {
                out_probs = b; out_bias = a; return true;
            }
            return false;
        }
        if (gr_src0->view_src == a && gr_src0->view_offs == 0 && is_1d_bias(b, a)) {
            out_probs = a; out_bias = b; return true;
        }
        if (gr_src0->view_src == b && gr_src0->view_offs == 0 && is_1d_bias(a, b)) {
            out_probs = b; out_bias = a; return true;
        }
        return false;
    };

    // 1. SIGMOID + ADD(bias)
    if (!matched && tk_pos >= 2u) {
        const htp_opnode & op_sig = ops[tk_pos - 2u];
        const htp_opnode & op_add = ops[tk_pos - 1u];
        if (op_sig.opcode == HTP_OP_UNARY_SIGMOID && op_sig.params[15] == HTP_UNARY_VARIANT_NONE &&
            op_sig.inputs.size() == 1 && op_sig.outputs.size() == 1 &&
            op_sig.node && op_sig.node->op == GGML_OP_UNARY &&
            ggml_get_unary_op(op_sig.node) == GGML_UNARY_OP_SIGMOID) {
            const ggml_tensor * sig_in  = op_sig.node->src[0];
            const ggml_tensor * sig_out = op_sig.node;
            if (sig_in && sig_out &&
                op_sig.inputs[0]->data == sig_in->data && op_sig.outputs[0]->data == sig_out->data &&
                ggml_hexagon_tensor_is_fuseable(sig_out)) {
                const ggml_tensor * p_cand = nullptr;
                const ggml_tensor * b_cand = nullptr;
                if (match_bias_add(op_add, sig_out, p_cand, b_cand)) {
                    base         = tk_pos - 2u;
                    src0         = sig_in;
                    probs        = p_cand;
                    bias         = b_cand;
                    router_flags = HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_BIAS | HTP_ROUTER_FLAG_NORM;
                    matched      = true;
                }
            }
        }
    }

    // 2. SOFT_MAX
    if (!matched && tk_pos >= 1u) {
        const htp_opnode & op_sm = ops[tk_pos - 1u];
        if (op_sm.opcode == HTP_OP_SOFTMAX && op_sm.inputs.size() == 1 && op_sm.outputs.size() == 1 &&
            op_sm.outputs[0] == sel_scores && ggml_hexagon_tensor_is_fuseable(sel_scores)) {
            float sm_scale    = 1.0f;
            float sm_max_bias = 0.0f;
            memcpy(&sm_scale,    &op_sm.params[0], sizeof(float));
            memcpy(&sm_max_bias, &op_sm.params[1], sizeof(float));
            if (sm_scale == 1.0f && sm_max_bias == 0.0f) {
                base         = tk_pos - 1u;
                src0         = op_sm.inputs[0];
                probs        = sel_scores;
                bias         = nullptr;
                router_flags = HTP_ROUTER_FLAG_NORM;
                matched      = true;
            }
        }
    }

    // 3. SIGMOID (without bias)
    if (!matched && tk_pos >= 1u) {
        const htp_opnode & op_sig = ops[tk_pos - 1u];
        if (op_sig.opcode == HTP_OP_UNARY_SIGMOID && op_sig.params[15] == HTP_UNARY_VARIANT_NONE &&
            op_sig.inputs.size() == 1 && op_sig.outputs.size() == 1 &&
            op_sig.node && op_sig.node->op == GGML_OP_UNARY &&
            ggml_get_unary_op(op_sig.node) == GGML_UNARY_OP_SIGMOID) {
            const ggml_tensor * sig_in  = op_sig.node->src[0];
            const ggml_tensor * sig_out = op_sig.node;
            if (sig_in && sig_out &&
                op_sig.inputs[0]->data == sig_in->data && op_sig.outputs[0]->data == sig_out->data &&
                sig_out == sel_scores && ggml_hexagon_tensor_is_fuseable(sig_out)) {
                base         = tk_pos - 1u;
                src0         = sig_in;
                probs        = sig_out;
                bias         = nullptr;
                router_flags = HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_NORM;
                matched      = true;
            }
        }
    }

    // 4. ADD(probs, bias) where probs was pre-sigmoided (e.g. MUL_MAT[SIGMOID])
    if (!matched && tk_pos >= 1u) {
        const htp_opnode & op_add = ops[tk_pos - 1u];
        const ggml_tensor * p_cand = nullptr;
        const ggml_tensor * b_cand = nullptr;
        if (match_bias_add(op_add, nullptr, p_cand, b_cand) &&
            p_cand->op == GGML_OP_UNARY && ggml_get_unary_op(p_cand) == GGML_UNARY_OP_SIGMOID &&
            ggml_hexagon_tensor_is_fuseable(p_cand)) {
            base         = tk_pos - 1u;
            src0         = p_cand;
            probs        = p_cand;
            bias         = b_cand;
            router_flags = HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_BIAS | HTP_ROUTER_FLAG_NORM;
            matched      = true;
        }
    }

    // 5. Pre-sigmoided probs directly (e.g. MUL_MAT[SIGMOID] without bias)
    if (!matched) {
        if (sel_scores->op == GGML_OP_UNARY && ggml_get_unary_op(sel_scores) == GGML_UNARY_OP_SIGMOID &&
            ggml_hexagon_tensor_is_fuseable(sel_scores)) {
            base         = tk_pos;
            src0         = sel_scores;
            probs        = sel_scores;
            bias         = nullptr;
            router_flags = HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_NORM;
            matched      = true;
        }
    }

    if (!matched || !src0 || !probs || probs->view_src != nullptr) {
        return false;
    }

    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    if (src0->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        dst_idx->type != GGML_TYPE_I32 || gr_src0->type != GGML_TYPE_F32 ||
        w_raw->type != GGML_TYPE_F32 || numer->type != GGML_TYPE_F32 || dst_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(probs) ||
        !ggml_is_contiguous(gr_src0) || !ggml_is_contiguous(w_raw) ||
        !ggml_is_contiguous(numer) || !ggml_is_contiguous(dst_w)) {
        return false;
    }
    if (!ggml_are_same_shape(src0, probs) || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }

    const int64_t E = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t k = dst_idx->ne[0];
    if (E <= 0 || E > (int64_t) HTP_ROUTER_MAX_E || M <= 0 ||
        k <= 0 || k > (int64_t) HTP_ROUTER_MAX_K || k > E) {
        return false;
    }
    if (dst_idx->ne[1] != M || dst_idx->ne[2] != 1 || dst_idx->ne[3] != 1 ||
        dst_idx->nb[0] != (int64_t) sizeof(int32_t)) {
        return false;
    }
    if (op_tk.opcode == HTP_OP_ARGSORT && M > 1 && dst_idx->nb[1] != op_tk.outputs[0]->nb[1]) {
        return false;
    }
    if (idx_strided && M > 1 && dst_idx->nb[1] < (size_t) k * sizeof(int32_t)) {
        return false;
    }
    if (gr_src0->data != probs->data || gr_src0->buffer != probs->buffer ||
        !(gr_src0->view_src == probs && gr_src0->view_offs == 0) ||
        gr_src0->ne[0] != 1 || gr_src0->ne[1] != E || gr_src0->ne[2] != M || gr_src0->ne[3] != 1) {
        return false;
    }
    if (w_raw->ne[0] != 1 || w_raw->ne[1] != k || w_raw->ne[2] != M || w_raw->ne[3] != 1) {
        return false;
    }
    if (numer->data != w_raw->data || numer->buffer != w_raw->buffer ||
        numer->ne[0] != k || numer->ne[1] != M || numer->ne[2] != 1 || numer->ne[3] != 1) {
        return false;
    }
    if (dst_w->ne[0] != k || dst_w->ne[1] != M || dst_w->ne[2] != 1 || dst_w->ne[3] != 1) {
        return false;
    }

    if (htp_tensors_overlap(dst_idx, dst_w)) {
        return false;
    }
    if (bias && (htp_tensors_overlap(dst_idx, bias) || htp_tensors_overlap(dst_w, bias))) {
        return false;
    }
    // Single-chunk execution (M <= HTP_ROUTER_CHUNK_MAX_ROWS) DMA-reads all M rows of src0 into
    // VTCM before writing dst_idx and dst_w, so aliasing dst_idx or dst_w with src0 (as ggml's
    // buffer allocator does for warm-decode router weights on several layers) is safe. Multi-chunk
    // runs (M > HTP_ROUTER_CHUNK_MAX_ROWS) must keep outputs disjoint from src0.
    if (M > (int64_t) HTP_ROUTER_CHUNK_MAX_ROWS &&
        (htp_tensors_overlap(dst_idx, src0) || htp_tensors_overlap(dst_w, src0))) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, src0) ||
        htp_session_tensor_is_extended(sess, dst_idx) ||
        htp_session_tensor_is_extended(sess, dst_w) ||
        (bias && htp_session_tensor_is_extended(sess, bias))) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4u;
    // M=1 decode runs single-threaded on the main DSP thread (zero work_queue wakeup overhead);
    // M>=2 (including M=6 verify and M>=64 prefill) fans out across hot HVX workers (matching op_top_k).
    const uint32_t n_hvx = (M <= 1) ? 1u : (uint32_t) std::min<int64_t>(M, (int64_t) max_hvx);

    struct htp_router_vtcm_layout layout;
    htp_router_vtcm_layout_build_ex(&layout, (uint32_t) E, (uint32_t) M, n_hvx, bias != nullptr);
    const size_t vtcm_budget = htp_session_vtcm_size(sess) > 0 ? htp_session_vtcm_size(sess) : (4u * 1024u * 1024u);
    if (layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
        return false;
    }

    struct htp_sort_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx       = n_hvx;
    kp.order       = (uint32_t) GGML_SORT_ORDER_DESC;
    kp.is_top_k    = 1u;
    kp.chunk_elems = layout.row_stride_elems;
    kp.n_chunks    = 1u;
    kp.vtcm_size   = (uint32_t) layout.total_bytes;
    kp.n_slots     = layout.chunk_rows;

    htp_opnode & out = ops[base];
    out.opcode  = HTP_OP_TOP_K;
    out.inputs  = { src0 };
    if (bias) {
        out.inputs.push_back(bias);
    }
    out.outputs = { dst_idx, dst_w };
    memset(out.params, 0, sizeof(out.params));
    memcpy(&out.params[0], &cmin, sizeof(float));
    memcpy(&out.params[1], &cmax, sizeof(float));
    const float one = 1.0f;
    memcpy(&out.params[2], &one, sizeof(float));
    out.params[3]  = (int32_t) router_flags;
    out.params[15] = HTP_SORT_VARIANT_MOE_ROUTER;
    out.set_kparams(kp);

    for (unsigned int i = base + 1u; i < n_ops; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
        for (const auto * f : ops[i].fused) {
            if (out.fused.size() < HTP_OP_MAX_FUSED) {
                out.fused.push_back(f);
            }
        }
    }

    n_ops = base + 1u;
    return true;
}

// Fused Lookahead Prefetch Multi-Source TOP_K + CONCAT(dim=0):
//   TOP_K(logits_0, k) + TOP_K(logits_1, k) + CONCAT(p0, p1, dim=0) -> 1 HTP_OP_TOP_K (MULTI_CONCAT)
// Also inductively extends MULTI_CONCAT(p0..p_{n-1}) + TOP_K(logits_n, k) + CONCAT(..., dim=0).
bool htp_fusion_try_fuse_topk_concat(
        const struct ggml_hexagon_session * sess,
        struct htp_opnode * ops,
        unsigned int & n_ops,
        const uint32_t * op_flags) {
    if (!opt_opfusion || !opt_fuse_router) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (n_ops < 3) return false;

    const unsigned int base = n_ops - 3u;
    for (unsigned int i = base; i < n_ops; ++i) {
        if (op_flags[i] != 0) return false;
        if (ops[i].node && strstr(ops[i].node->name, "/q4_nf") != nullptr) return false;
    }

    const htp_opnode & op_a   = ops[base + 0];
    const htp_opnode & op_b   = ops[base + 1];
    const htp_opnode & op_cat = ops[base + 2];

    if (op_cat.opcode != HTP_OP_CONCAT || op_cat.params[0] != 0 ||
        op_cat.inputs.size() != 2 || op_cat.outputs.size() != 1) {
        return false;
    }
    if (op_a.opcode != HTP_OP_TOP_K || op_a.outputs.size() != 1) {
        return false;
    }
    if (op_b.opcode != HTP_OP_TOP_K || op_b.params[15] != HTP_SORT_VARIANT_NONE ||
        op_b.inputs.size() != 1 || op_b.outputs.size() != 1) {
        return false;
    }

    const bool a_is_multi = (op_a.params[15] == HTP_SORT_VARIANT_MULTI_CONCAT);
    if (!a_is_multi && (op_a.params[15] != HTP_SORT_VARIANT_NONE || op_a.inputs.size() != 1)) {
        return false;
    }

    const uint32_t prev_srcs = a_is_multi ? (uint32_t) op_a.params[0] : 1u;
    const uint32_t new_srcs  = prev_srcs + 1u;
    if (prev_srcs == 0u || op_a.inputs.size() != prev_srcs || new_srcs > HTP_TOP_K_MULTI_MAX_SRCS) {
        return false;
    }

    const ggml_tensor * in0     = op_cat.inputs[0];
    const ggml_tensor * in1     = op_cat.inputs[1];
    const ggml_tensor * cat_dst = op_cat.outputs[0];
    if (!in0 || !in1 || !cat_dst) return false;
    if (in0 != op_a.outputs[0] || in1 != op_b.outputs[0]) return false;
    if (!ggml_hexagon_tensor_is_fuseable(in0) || !ggml_hexagon_tensor_is_fuseable(in1)) return false;

    if (in0->type != GGML_TYPE_I32 || in1->type != GGML_TYPE_I32 || cat_dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(in0) || !ggml_is_contiguous(in1) || !ggml_is_contiguous(cat_dst)) {
        return false;
    }
    if (in0->ne[2] != 1 || in0->ne[3] != 1 || in1->ne[2] != 1 || in1->ne[3] != 1 ||
        cat_dst->ne[2] != 1 || cat_dst->ne[3] != 1) {
        return false;
    }

    const int64_t k = in1->ne[0];
    const int64_t M = in1->ne[1];
    if (k <= 0 || k > (int64_t) HTP_ROUTER_MAX_K || M <= 0) {
        return false;
    }
    if (a_is_multi && (int64_t) op_a.params[1] != k) {
        return false;
    }
    if (in0->ne[0] != (int64_t) prev_srcs * k || in0->ne[1] != M) {
        return false;
    }
    if (cat_dst->ne[0] != (int64_t) new_srcs * k || cat_dst->ne[1] != M) {
        return false;
    }
    if (htp_session_tensor_is_extended(sess, cat_dst)) {
        return false;
    }

    const ggml_tensor * src_ref = op_a.inputs[0];
    if (!src_ref || src_ref->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_ref) ||
        src_ref->ne[2] != 1 || src_ref->ne[3] != 1) {
        return false;
    }
    const int64_t E = src_ref->ne[0];
    if (E <= 0 || E > (int64_t) HTP_ROUTER_MAX_E || k > E || src_ref->ne[1] != M) {
        return false;
    }

    for (uint32_t s = 0; s < prev_srcs; ++s) {
        const ggml_tensor * src = op_a.inputs[s];
        if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
            src->ne[0] != E || src->ne[1] != M || src->ne[2] != 1 || src->ne[3] != 1 ||
            htp_session_tensor_is_extended(sess, src) || htp_tensors_overlap(cat_dst, src)) {
            return false;
        }
    }
    const ggml_tensor * src_b = op_b.inputs[0];
    if (!src_b || src_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_b) ||
        src_b->ne[0] != E || src_b->ne[1] != M || src_b->ne[2] != 1 || src_b->ne[3] != 1 ||
        htp_session_tensor_is_extended(sess, src_b) || htp_tensors_overlap(cat_dst, src_b)) {
        return false;
    }

    const uint32_t max_hvx = htp_session_n_hvx(sess) > 0 ? htp_session_n_hvx(sess) : 4u;
    const uint32_t n_hvx   = (M <= 1) ? 1u : (uint32_t) std::min<int64_t>(M, (int64_t) max_hvx);

    struct htp_topk_multi_vtcm_layout layout;
    htp_topk_multi_vtcm_layout_build(&layout, (uint32_t) E, (uint32_t) k, new_srcs, (uint32_t) M, n_hvx);
    const size_t vtcm_budget = htp_session_vtcm_size(sess) > 0 ? htp_session_vtcm_size(sess) : (4u * 1024u * 1024u);
    if (layout.total_bytes == 0 || layout.total_bytes > vtcm_budget) {
        return false;
    }

    struct htp_sort_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx       = n_hvx;
    kp.order       = (uint32_t) GGML_SORT_ORDER_DESC;
    kp.is_top_k    = 1u;
    kp.chunk_elems = layout.row_stride_elems;
    kp.n_chunks    = 1u;
    kp.vtcm_size   = (uint32_t) layout.total_bytes;
    kp.n_slots     = layout.chunk_rows;

    htp_opnode & out = ops[base];
    out.opcode = HTP_OP_TOP_K;
    out.inputs.push_back(src_b);
    out.outputs = { cat_dst };
    memset(out.params, 0, sizeof(out.params));
    out.params[0]  = (int32_t) new_srcs;
    out.params[1]  = (int32_t) k;
    out.params[15] = HTP_SORT_VARIANT_MULTI_CONCAT;
    out.set_kparams(kp);

    for (unsigned int i = base + 1u; i < n_ops; ++i) {
        if (ops[i].node && out.fused.size() < HTP_OP_MAX_FUSED) {
            out.fused.push_back(ops[i].node);
        }
        for (const auto * f : ops[i].fused) {
            if (out.fused.size() < HTP_OP_MAX_FUSED) {
                out.fused.push_back(f);
            }
        }
    }

    n_ops = base + 1u;
    return true;
}

// Fused TOP_K + GET_ROWS(reshape(src0, [1, V, B]), topk_idx) -> HTP_OP_TOP_K (HTP_SORT_VARIANT_TOP_K_VALUES).
// Emits both dsts[0]=topk_idx [k, B] I32 and dsts[1]=topk_vals [1, k, B] F32 directly from VTCM.
bool fuse_top_k_get_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_TOP_K || prev.params[15] != HTP_SORT_VARIANT_NONE) return false;
    if (cur.opcode != HTP_OP_GET_ROWS) return false;
    if (htp_session_mdev_count(sess) > 1) return false;
    if (!cur.fused.empty() || prev.inputs.size() != 1u || prev.outputs.size() != 1u ||
        cur.inputs.size() != 2u || cur.outputs.size() != 1u) {
        return false;
    }

    const ggml_tensor * logits   = prev.inputs[0];
    const ggml_tensor * idx_out  = prev.outputs[0];
    const ggml_tensor * rows_in  = cur.inputs[0];
    const ggml_tensor * idx_in   = cur.inputs[1];
    const ggml_tensor * vals_out = cur.outputs[0];
    if (!logits || !idx_out || !rows_in || !idx_in || !vals_out) return false;

    if (!htp_same_tensor_data(idx_in, idx_out) || !htp_same_tensor_data(rows_in, logits)) return false;
    if (logits->type != GGML_TYPE_F32 || rows_in->type != GGML_TYPE_F32 ||
        idx_out->type != GGML_TYPE_I32 || vals_out->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(rows_in) ||
        !ggml_is_contiguous(idx_out) || !ggml_is_contiguous(vals_out)) {
        return false;
    }
    if (logits->ne[2] != 1 || logits->ne[3] != 1 || logits->ne[1] <= 1) return false;
    const int64_t V = logits->ne[0];
    const int64_t B = logits->ne[1];
    const int64_t K = idx_out->ne[0];
    if (idx_out->ne[1] != B || idx_out->ne[2] != 1 || idx_out->ne[3] != 1) return false;
    if (rows_in->ne[0] != 1 || rows_in->ne[1] != V || rows_in->ne[2] != B || rows_in->ne[3] != 1) return false;
    if (vals_out->ne[0] != 1 || vals_out->ne[1] != K || vals_out->ne[2] != B || vals_out->ne[3] != 1) return false;

    // Must take the stream_scan path in htp_sort_multi_row_job.
    const auto * sk = prev.kparams<htp_sort_kernel_params>();
    if (!sk || sk->tiled_mode != 0 || sk->is_top_k == 0) return false;
    if (!htp_sort_is_small_top_k_scan(true, (uint32_t) V, (uint32_t) K)) return false;
    if ((uint32_t) V < 16384u || (uint32_t) sk->chunk_elems < 16384u) return false;

    if (htp_tensors_overlap(vals_out, logits) || htp_tensors_overlap(vals_out, idx_out)) return false;

    prev.params[15] = HTP_SORT_VARIANT_TOP_K_VALUES;
    prev.outputs.push_back(vals_out);
    prev.fused.push_back(cur.node);
    return true;
}
