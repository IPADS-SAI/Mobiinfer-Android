// Hexagon opbatch wire packing/fusion driver, graph compute, repack, and memory-range optimizer.

#include "ggml-hexagon-internal.h"
#include "htp-fusion-dspark.h"
#include "htp/sum-rows-ops.h"

#include <inttypes.h>

#include <algorithm>
#include <cstring>
#include <thread>
#include <vector>

static bool try_fuse_dspark_winner(
        ggml_hexagon_session * sess, const ggml_cgraph * graph, int i, htp_opnode & fused) {
    if (!htp_fusion_enabled(HTP_FUSE_ADD_ARGMAX) || htp_session_mdev_count(sess) > 1 ||
        !htp_match_dspark_winner(graph, i) ||
        !htp_session_has_capability(sess, HTP_CAP_DSPARK_ADD_ARGMAX)) {
        return false;
    }

    const auto * sum   = graph->nodes[i];
    const auto * base  = sum->src[0];
    const auto * bias  = sum->src[1];
    const auto * index = graph->nodes[i + 2];
    const auto * logit = graph->nodes[i + 4];

    for (const auto * t : { base, bias, sum, index, logit }) {
        if (!t->data || !ggml_backend_buffer_is_hexagon(t->buffer) ||
            !t->buffer->context || strstr(t->name, "/q4_nf") != nullptr ||
            (ggml_hexagon_tensor_get_flags(t) & (HTP_TENSOR_TILED | HTP_TENSOR_FENCE))) {
            return false;
        }
        const auto * buffer = static_cast<const ggml_hexagon_shared_buffer *>(t->buffer->context);
        if (buffer->sess != sess || htp_session_tensor_is_extended(sess, t)) {
            return false;
        }
    }
    // The sum's alignment selects the original ARGMAX path. Require aligned
    // inputs too, so the fused load never accesses bytes outside a row.
    if (((uintptr_t) base->data | (uintptr_t) bias->data | (uintptr_t) sum->data) % 128 != 0 ||
        htp_tensors_overlap(index, logit)) {
        return false;
    }
    // For a single row the outputs are written after all input slices finish.
    if (sum->ne[1] > 1 &&
        (htp_tensors_overlap(index, base) || htp_tensors_overlap(index, bias) ||
         htp_tensors_overlap(logit, base) || htp_tensors_overlap(logit, bias))) {
        return false;
    }

    htp_opnode node(HTP_OP_ARGMAX, index);
    // Solve the unfused ARGMAX to retain its slice boundaries and worker count.
    if (!htp_kparams_solve(sess, node)) {
        return false;
    }
    node.params[15] = HTP_ARGMAX_FLAG_ADD_LOGIT;
    node.inputs = { base, bias };
    node.outputs = { index, logit };
    node.fused = { sum, logit };
    if (!sess->op_batch->fit_tensors_empty(node)) {
        return false;
    }
    fused = std::move(node);
    return true;
}

ggml_hexagon_opbatch::ggml_hexagon_opbatch(ggml_hexagon_session *sess, size_t batch_size, size_t max_vmem) {
    this->sess = sess;

    n_bufs_max = HTP_OP_MAX_BUFS;
    n_ops_max  = batch_size;
    n_tens_max = std::min<size_t>(n_ops_max * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

    b_vmem_max = max_vmem;

    ops.resize(n_ops_max);

    h_bufs.resize(n_bufs_max);
    h_tens.resize(n_tens_max);
    h_ops.resize(n_ops_max);

    t_map.reserve(n_tens_max);

    GGML_LOG_INFO("ggml-hex: %s op batching: n-bufs %u n-tensors %u n-ops %u vmem %zu\n",
            sess->c_name(), n_bufs_max, n_tens_max, n_ops_max, b_vmem_max);

    reset();
}


int ggml_hexagon_opbatch::find_buffer(int fd) const {
    for (unsigned int i = 0; i < n_bufs; i++) {
        if ((int) h_bufs[i].fd == fd) {
            return (int) i;
        }
    }
    return -1;
}

// add buffer and return its index
int ggml_hexagon_opbatch::add_buffer(ggml_hexagon_shared_buffer * sbuf) {
    // Lookup by fd
    int bi = find_buffer(sbuf->fd());
    if (bi >= 0) { return bi; }

    // Add new buffer to the batch
    GGML_ASSERT(n_bufs < HTP_OP_MAX_BUFS);
    bi = n_bufs++;

    htp_buf_desc &b = h_bufs[bi];
    b.base     = (uint64_t) sbuf->base();
    b.fd       = sbuf->fd();
    b.size     = sbuf->size();
    b.flags    = sbuf->extended ? HTP_BUF_EXTENDED : 0;
    b.fixed_va = sbuf->fixed_va;
    if (b.fixed_va) {
        GGML_LOG_INFO("ggml-hex: %s add-buffer #%u FIXED fd %d base %p size %zu fixed_va 0x%llx\n",
                sess->c_name(), bi, b.fd, (void *) sbuf->base(), (size_t) b.size,
                (unsigned long long) b.fixed_va);
    }

    if (!sbuf->extended) {
        b_vmem += b.size;
    }

    HEX_VERBOSE("ggml-hex: %s add-buffer #%u : fd %d base %p size %zu : vmem %zu\n", sess->c_name(), bi, b.fd, (void*) sbuf->base(), (size_t) b.size, b_vmem);

    return bi;
}

void ggml_hexagon_opbatch::init_tensor_shape(htp_tensor & h, const ggml_tensor * t, bool allow_vtcm_pin) {
    const uint32_t flags = ggml_hexagon_tensor_get_flags(t);

    h.type  = t->type;
    h.ne[0] = t->ne[0];
    h.ne[1] = t->ne[1];
    h.ne[2] = t->ne[2];
    h.ne[3] = t->ne[3];

    if (flags & HTP_TENSOR_TILED) {
        if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16) {
            h.type  = GGML_TYPE_F16;
            h.nb[0] = sizeof(ggml_fp16_t);
        } else {
            h.nb[0] = t->nb[0];
        }
        const int64_t ne1_padded = hex_round_up(t->ne[1], 32);
        h.nb[1] = ggml_hexagon_tiled_row_size(t->type, t->ne[0], flags & HTP_TENSOR_Q3K_COMPACT);
        h.nb[2] = h.nb[1] * ne1_padded;
        h.nb[3] = h.nb[2] * h.ne[2];
        h.size  = h.nb[3] * h.ne[3];
    } else {
        h.nb[0] = t->nb[0];
        h.nb[1] = t->nb[1];
        h.nb[2] = t->nb[2];
        h.nb[3] = t->nb[3];
        h.size  = ggml_nbytes(t);
    }

    h.flags = flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE | HTP_TENSOR_Q3K_COMPACT);
    if (allow_vtcm_pin && (flags & HTP_TENSOR_HOST_PINNABLE) != 0 &&
        (flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE)) == 0) {
        h.flags |= HTP_TENSOR_FUSEABLE;
    }
}

uint64_t ggml_hexagon_opbatch::hash_tensor(const ggml_tensor * t, const htp_tensor & shape) {
    uint64_t hash = 1469598103934665603ull;
    auto hash_value = [&hash](uint64_t value) {
        hash ^= value;
        hash *= 1099511628211ull;
    };

    hash_value((uintptr_t) t->data);
    hash_value(shape.type);
    hash_value(shape.size);
    hash_value(shape.flags);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        hash_value(shape.ne[i]);
        hash_value(shape.nb[i]);
    }

    // avalanche high bits down to low bits for power-of-two table indexing
    hash ^= hash >> 33;
    hash *= 0xff51afd7ed558ccdull;
    hash ^= hash >> 33;

    return hash;
}

// add tensor and return its index
int ggml_hexagon_opbatch::add_tensor(const ggml_tensor * t) {
    htp_tensor shape {};
    const bool allow_vtcm_pin = (opt_vtcm_pin != 0) &&
                                (htp_session_mdev_count(sess) <= 1) &&
                                !htp_session_tensor_is_extended(sess, t);
    init_tensor_shape(shape, t, allow_vtcm_pin);

    const uint64_t hash = hash_tensor(t, shape);
    auto it = t_map.find(hash);
    if (it != t_map.end()) {
        return it->second;
    }

    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);

    // Add new tensor to the batch
    int ti = n_tens++;
    GGML_ASSERT(n_tens <= n_tens_max);

    t_map[hash] = ti;

    uint64_t t_offset = (uint8_t *) t->data - sbuf->base();

    htp_tensor & h = h_tens[ti];
    h      = shape;
    h.bi   = add_buffer(sbuf);
    h.ti   = ti;
    h.data = t_offset;

    HEX_VERBOSE("ggml-hex: %s add-tensor #%u %s : bi %d data %p offset %zu size %zu flags 0x%x : %zu:%zu:%zu:%zu\n", sess->c_name(),
            ti, t->name, h.bi, (void*) t->data, (size_t) t_offset, (size_t) h.size, h.flags,
            (size_t) h.ne[0], (size_t) h.ne[1], (size_t) h.ne[2], (size_t) h.ne[3]);

    return ti;
}

bool ggml_hexagon_opbatch::fit_tensors(const htp_opnode & node, const char ** why) const {
    if (why) *why = "ok";
    // check how much extras we will need
    size_t extra_bufs = 0;
    size_t extra_vmem = 0;
    size_t extra_tens = 0;

    const bool check_tens = (n_tens + node.inputs.size() + node.outputs.size()) > n_tens_max;

    int seen_bufs[HTP_OP_MAX_BUFS];
    int n_seen_bufs = 0;

    auto fit_tensor = [&](const ggml_tensor * t) {
        if (!t) return;

        if (check_tens) {
            htp_tensor shape {};
            const bool allow_vtcm_pin = (opt_vtcm_pin != 0) &&
                                        (htp_session_mdev_count(sess) <= 1) &&
                                        !htp_session_tensor_is_extended(sess, t);
            init_tensor_shape(shape, t, allow_vtcm_pin);
            if (t_map.count(hash_tensor(t, shape))) return;
            extra_tens++;
        }

        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
        int fd = sbuf->fd();
        if (find_buffer(fd) < 0) {
            for (int i = 0; i < n_seen_bufs; i++) {
                if (seen_bufs[i] == fd) return;
            }
            if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                seen_bufs[n_seen_bufs++] = fd;
            }
            if (!sbuf->extended) {
                extra_vmem += sbuf->size();
            }
            extra_bufs += 1;
        }
    };

    for (const auto * src : node.get_inputs()) {
        fit_tensor(src);
    }
    for (const auto * output : node.get_outputs()) {
        fit_tensor(output);
    }

    if ((extra_bufs + n_bufs) > n_bufs_max) { if (why) *why = "bufs"; return false; }
    if (check_tens && (extra_tens + n_tens) > n_tens_max) { if (why) *why = "tens"; return false; }
    if ((extra_vmem + b_vmem) > b_vmem_max) { if (why) *why = "vmem"; return false; }

    return true;
}

bool ggml_hexagon_opbatch::fit_tensors_empty(const htp_opnode & node) const {
    int seen_bufs[HTP_OP_MAX_BUFS];
    int n_seen_bufs = 0;
    size_t total_bufs = 0;
    size_t need_vmem = 0;
    size_t need_tens = 0;

    auto account = [&](const ggml_tensor * t) {
        if (!t) return;
        need_tens++;
        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
        int fd = sbuf->fd();
        for (int i = 0; i < n_seen_bufs; ++i) {
            if (seen_bufs[i] == fd) return;
        }
        total_bufs++;
        if (n_seen_bufs < HTP_OP_MAX_BUFS) {
            seen_bufs[n_seen_bufs++] = fd;
        }
        if (!sbuf->extended) {
            need_vmem += sbuf->size();
        }
    };

    for (const auto * src : node.get_inputs()) {
        account(src);
    }
    for (const auto * output : node.get_outputs()) {
        account(output);
    }

    return total_bufs <= n_bufs_max &&
           need_tens <= n_tens_max &&
           need_vmem <= b_vmem_max;
}

// Preserve 2-op fusion (e.g., SWIGLU+MUL_MAT_ID or MUL_MAT_ID_NX) across a forced
// !fit_tensors batch flush by popping the trailing op from the outgoing batch and
// fusing it with `node` so the fused op opens the fresh batch.
bool ggml_hexagon_opbatch::try_pop_and_fuse_across_flush(const htp_opnode & node, htp_opnode & fused_out) {
    const unsigned int min_ops = (n_ops > 0 && ops[0].opcode == HTP_OP_MDEV_GROUP) ? 3u : 2u;
    if (n_ops < min_ops || h_ops[n_ops - 1].flags != 0) {
        return false;
    }
    if (opt_q4_dsp_boundary && node.node && strstr(node.node->name, "/q4_nf")) {
        return false;
    }
    htp_opnode cand = ops[n_ops - 1];
    if (!htp_fusion_try_fuse(sess, cand, node)) {
        return false;
    }
    if (!fit_tensors_empty(cand)) {
        return false;
    }
    n_ops--;
    fused_out = std::move(cand);
    HEX_VERBOSE("ggml-hex: %s carry-fused %s across batch flush (N=%zu)\n",
                sess->c_name(), fused_out.name().c_str(), fused_out.fused.size() + 1);
    return true;
}

void ggml_hexagon_opbatch::sync_op_desc(unsigned int n) {
    const htp_opnode & node = ops[n];
    htp_op_desc & o = h_ops[n];

    memcpy(o.params,        node.params,        sizeof(o.params));
    memcpy(o.kernel_params, node.kernel_params, sizeof(o.kernel_params));
    o.opcode = node.opcode;

    const auto & inputs = node.get_inputs();
    for (unsigned int i = 0; i < HTP_OP_MAX_INPUTS; i++) {
        o.src[i] = (i < inputs.size() && inputs[i]) ? add_tensor(inputs[i]) : 0xffff;
    }

    const auto & outputs = node.get_outputs();
    for (unsigned int i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
        o.dst[i] = (i < outputs.size() && outputs[i]) ? add_tensor(outputs[i]) : 0xffff;
    }
}

// caller must ensure the op fits
void ggml_hexagon_opbatch::add_op(const htp_opnode & node) {
    unsigned int n = n_ops++;
    GGML_ASSERT(n_ops <= n_ops_max);

    ops[n] = node;
    const bool movement = node.node && (node.node->op == GGML_OP_CONT || node.node->op == GGML_OP_CPY ||
        node.node->op == GGML_OP_CONCAT || node.node->op == GGML_OP_SET_ROWS ||
        node.node->op == GGML_OP_PAD || node.node->op == GGML_OP_FILL);
    h_ops[n].flags = opt_q4_dsp_boundary && node.node && strstr(node.node->name, "/q4_nf") &&
        (opt_q4_dsp_boundary == 1 || (opt_q4_dsp_boundary == 2 && movement) ||
         (opt_q4_dsp_boundary == 3 && node.node->op == GGML_OP_SET_ROWS) ||
         (opt_q4_dsp_boundary >= 4 && movement && node.node->op != GGML_OP_SET_ROWS))
        ? HTP_OPFLAGS_Q4_DSP_BOUNDARY : 0;
    if (opt_q4_boundary_op_mask && (h_ops[n].flags & HTP_OPFLAGS_Q4_DSP_BOUNDARY)) {
        const unsigned q4_move_bit = node.node ?
            (node.node->op == GGML_OP_CONT ? 1u : node.node->op == GGML_OP_FILL ? 2u :
             node.node->op == GGML_OP_CONCAT ? 4u : node.node->op == GGML_OP_CPY ? 8u :
             node.node->op == GGML_OP_PAD ? 16u : node.node->op == GGML_OP_SET_ROWS ? 32u : 0u) : 0u;
        if (!(q4_move_bit & (unsigned) opt_q4_boundary_op_mask)) h_ops[n].flags = 0;
    }
    if (h_ops[n].flags & HTP_OPFLAGS_Q4_DSP_BOUNDARY) {
        if (opt_q4_dsp_boundary == 5) h_ops[n].flags |= HTP_OPFLAGS_Q4_SKIP_CACHE;
        if (opt_q4_dsp_boundary == 6) h_ops[n].flags |= HTP_OPFLAGS_Q4_SKIP_HMX;
        if (opt_q4_dsp_boundary == 7) h_ops[n].flags |= HTP_OPFLAGS_Q4_RANGE_CACHE;
    }

    ggml_hexagon_dump_op_exec(sess->c_name(), ops[n], h_ops[n].flags);
    sync_op_desc(n);
}

void ggml_hexagon_opbatch::sort_buffers() {
    if (n_bufs <= 1) return;
    GGML_ASSERT(n_bufs <= HTP_OP_MAX_BUFS);

    int order[HTP_OP_MAX_BUFS];
    for (unsigned int i = 0; i < n_bufs; i++) { order[i] = (int) i; }

    std::stable_sort(order, order + n_bufs, [&](int a, int b) {
        return h_bufs[a].size > h_bufs[b].size;
    });

    bool already_sorted = true;
    for (unsigned int i = 0; i < n_bufs; i++) {
        if (order[i] != (int) i) {
            already_sorted = false;
            break;
        }
    }
    if (already_sorted) return;

    uint16_t remap[HTP_OP_MAX_BUFS];
    htp_buf_desc sorted_bufs[HTP_OP_MAX_BUFS];
    for (unsigned int new_bi = 0; new_bi < n_bufs; new_bi++) {
        int old_bi = order[new_bi];
        remap[old_bi] = (uint16_t) new_bi;
        sorted_bufs[new_bi] = h_bufs[old_bi];
    }

    memcpy(h_bufs.data(), sorted_bufs, sizeof(htp_buf_desc) * n_bufs);

    for (unsigned int i = 0; i < n_tens; i++) {
        h_tens[i].bi = remap[h_tens[i].bi];
    }
}

void ggml_hexagon_opbatch::update_mdev_group(uint32_t mdev_idx) {
    if (n_ops > 0 && h_ops[0].opcode == HTP_OP_MDEV_GROUP) {
        h_ops[0].params[0] = (int32_t) mdev_idx;
    }
}

bool ggml_hexagon_opbatch::try_fuse(const htp_opnode & node) {
    if (n_ops == 0) {
        return false;
    }

    htp_opnode & last_node = ops[n_ops - 1];
    if (!htp_fusion_try_fuse(sess, last_node, node)) {
        return false;
    }

    if (n_ops >= 2 && h_ops[n_ops - 2].flags == 0 && h_ops[n_ops - 1].flags == 0 &&
        (htp_fusion_try_fuse_weighted_sum(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
         htp_fusion_try_fuse_rms_norm_sigmoid(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
         htp_fusion_try_fuse_wsum_shexp(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
         htp_fusion_try_fuse_nx_swiglu(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
         htp_fusion_try_fuse_ffn_sgate(sess, ops[n_ops - 2], ops[n_ops - 1]))) {
        n_ops--;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    if (last_node.opcode == HTP_OP_MUL_MAT_ADD && try_fuse_residual_proj()) {
        return true;
    }
    if (last_node.opcode == HTP_OP_ADD && try_fuse_dflash2_conv()) {
        return true;
    }
    if (last_node.opcode == HTP_OP_SSM_CONV && try_fuse_concat_cpy_ssm_conv()) {
        return true;
    }
    if (last_node.opcode == HTP_OP_DIV && try_fuse_moe_router()) {
        return true;
    }
    if (last_node.opcode == HTP_OP_GLU_SIGMOID) {
        bool fused_any = try_fuse_cont_glu_sigmoid();
        fused_any |= try_fuse_hadamard_glu_sigmoid();
        if (fused_any) {
            return true;
        }
    }

    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused %s (N=%zu, #%u)\n",
                sess->c_name(), last_node.name().c_str(), last_node.fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_l2_gdn() {
    if (n_ops < 2 || n_tens + 2u > n_tens_max) return false;
    uint32_t flags_buf[16];
    const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int rm0 = 0, rm1 = 0;
    if (!htp_fusion_try_fuse_l2_gdn(sess, &ops[start], count, flags_buf, rm0, rm1)) {
        return false;
    }
    const unsigned int abs0 = start + rm0;
    const unsigned int abs1 = start + rm1;
    unsigned int dst_i = abs0;
    for (unsigned int src_i = abs0; src_i < n_ops; ++src_i) {
        if (src_i == abs0 || src_i == abs1) continue;
        if (dst_i != src_i) {
            ops[dst_i]   = std::move(ops[src_i]);
            h_ops[dst_i] = h_ops[src_i];
        }
        ++dst_i;
    }
    n_ops = dst_i;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused l2-gdn %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_concat_cpy_ssm_conv() {
    if (n_ops < 3 || n_tens + 3u > n_tens_max) return false;
    uint32_t flags_buf[16];
    const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int rm0 = 0, rm1 = 0;
    if (!htp_fusion_try_fuse_concat_cpy_ssm_conv(sess, &ops[start], count, flags_buf, rm0, rm1)) {
        return false;
    }
    const unsigned int abs0 = start + rm0;
    const unsigned int abs1 = start + rm1;
    unsigned int dst_i = abs0;
    for (unsigned int src_i = abs0; src_i < n_ops; ++src_i) {
        if (src_i == abs0 || src_i == abs1) continue;
        if (dst_i != src_i) {
            ops[dst_i]   = std::move(ops[src_i]);
            h_ops[dst_i] = h_ops[src_i];
        }
        ++dst_i;
    }
    n_ops = dst_i;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused concat-cpy-ssm-conv %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_conv_snap() {
    if (n_ops < 6) return false;
    uint32_t flags_buf[64];
    const unsigned int start = n_ops > 64 ? (n_ops - 64) : 0;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_conv_snap(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused conv-snap %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_dflash2_conv() {
    if (n_ops < 7 || n_tens + 4u > n_tens_max) return false;
    uint32_t flags_buf[16];
    const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_dflash2_conv(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused dflash2-conv %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_top_k_mask() {
    if (n_ops < 4 || n_tens + 2u > n_tens_max) return false;
    const unsigned int max_win = (n_tens + 6u <= n_tens_max) ? 12u : 4u;
    uint32_t flags_buf[12];
    const unsigned int start = n_ops > max_win ? (n_ops - max_win) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_top_k_mask(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused top-k-mask %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_qsa_mean_pool() {
    if (n_ops < 5 || n_tens + 3u > n_tens_max) return false;
    uint32_t flags_buf[40];
    const unsigned int start = n_ops > 40u ? (n_ops - 40u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_qsa_mean_pool(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused qsa-mean-pool %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_qsa_lightning_indexer() {
    if (n_ops < 4 || n_tens + 3u > n_tens_max) return false;
    uint32_t flags_buf[5];
    const unsigned int start = n_ops > 5u ? (n_ops - 5u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_qsa_lightning_indexer(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused qsa-lightning-indexer %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_qsa_expand_add() {
    if (!opt_fuse_qsa_expand_add || n_ops < 4 || n_tens + 4u > n_tens_max) return false;
    uint32_t flags_buf[5];
    const unsigned int start = n_ops > 5u ? (n_ops - 5u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_qsa_expand_add(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused qsa-expand-add %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_moe_router() {
    if (n_ops < 3 || n_tens + 2u > n_tens_max) return false;
    uint32_t flags_buf[8];
    const unsigned int start = n_ops > 8u ? (n_ops - 8u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_moe_router(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused moe-router %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_topk_concat() {
    if (n_ops < 3) return false;
    uint32_t flags_buf[3];
    const unsigned int start = n_ops - 3u;
    for (unsigned int i = 0; i < 3u; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = 3u;
    if (!htp_fusion_try_fuse_topk_concat(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused topk-concat %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_fa_qsa_stats() {
    if (n_ops < 18u || n_tens + 2u > n_tens_max) return false;
    uint32_t flags_buf[18];
    const unsigned int start = n_ops - 18u;
    for (unsigned int i = 0; i < 18u; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = 18u;
    if (!htp_fusion_try_fuse_fa_qsa_stats(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused fa-qsa-stats %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_fa_qsa_gather(bool after_qsa_stats) {
    if (n_ops < 3u || n_tens + 5u > n_tens_max) return false;
    uint32_t flags_buf[3];
    const unsigned int start = n_ops - 3u;
    for (unsigned int i = 0; i < 3u; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = 3u;
    if (!htp_fusion_try_fuse_fa_qsa_gather(sess, &ops[start], sub_n, flags_buf, after_qsa_stats)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused fa-qsa-gather %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_clsm_gate() {
    if (n_ops < 5u || n_tens + 2u > n_tens_max) return false;
    uint32_t flags_buf[5];
    const unsigned int start = n_ops - 5u;
    for (unsigned int i = 0; i < 5u; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = 5u;
    if (!htp_fusion_try_fuse_clsm_gate(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused clsm-gate %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_residual_proj() {
    if (n_ops < 3 || n_tens + 2u > n_tens_max) return false;
    uint32_t flags_buf[4];
    const unsigned int start = n_ops > 4u ? (n_ops - 4u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int sub_n = count;
    if (!htp_fusion_try_fuse_residual_proj(sess, &ops[start], sub_n, flags_buf)) {
        return false;
    }
    n_ops = start + sub_n;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused residual-proj %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_cont_glu_sigmoid() {
    if (n_ops < 2 || n_tens + 3u > n_tens_max) return false;
    uint32_t flags_buf[16];
    const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int rm_idx = 0;
    if (!htp_fusion_try_fuse_cont_glu_sigmoid(sess, &ops[start], count, flags_buf, rm_idx)) {
        return false;
    }
    const unsigned int abs_rm = start + rm_idx;
    for (unsigned int i = abs_rm; i + 1u < n_ops; ++i) {
        ops[i]   = std::move(ops[i + 1u]);
        h_ops[i] = h_ops[i + 1u];
    }
    n_ops--;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused cont-glu-sigmoid %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

bool ggml_hexagon_opbatch::try_fuse_hadamard_glu_sigmoid() {
    if (n_ops < 2 || n_tens + 1u > n_tens_max) return false;
    uint32_t flags_buf[16];
    const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
    const unsigned int count = n_ops - start;
    for (unsigned int i = 0; i < count; ++i) {
        flags_buf[i] = h_ops[start + i].flags;
    }
    unsigned int rm_idx = 0;
    if (!htp_fusion_try_fuse_hadamard_glu_sigmoid(sess, &ops[start], count, flags_buf, rm_idx)) {
        return false;
    }
    const unsigned int abs_rm = start + rm_idx;
    for (unsigned int i = abs_rm; i + 1u < n_ops; ++i) {
        ops[i]   = std::move(ops[i + 1u]);
        h_ops[i] = h_ops[i + 1u];
    }
    n_ops--;
    sync_op_desc(n_ops - 1);
    HEX_VERBOSE("ggml-hex: %s fused hadamard-glu-sigmoid %s (N=%zu, #%u)\n",
                sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
    return true;
}

static void ggml_hexagon_tensor_repack_with_buf(ggml_tensor * tensor, ggml_hexagon_session * sess,
                                                std::vector<uint8_t> & raw, bool single_thread) {
    if (tensor->data == nullptr || ggml_hexagon_tensor_is_tiled(tensor) || !ggml_hexagon_tensor_can_tile(tensor)) {
        return;
    }
    const size_t nbytes = ggml_nbytes(tensor);
    HEX_VERBOSE("ggml-hex: %s rt-repack %s|size %zu\n", sess->c_name(), htp_format_tensor(tensor, HTP_OPFMT_TENSOR).c_str(), nbytes);
    if (ggml_hexagon_tensor_is_q3k_compact(tensor)) {
        const size_t raw_slice     = ggml_row_size(tensor->type, tensor->ne[0]) * (size_t) tensor->ne[1];
        const size_t compact_slice = ggml_hexagon_expert_slot_size(tensor);
        const int64_t n_slices     = tensor->ne[2] * tensor->ne[3];
        GGML_ASSERT(compact_slice >= raw_slice);
        if (raw.size() < raw_slice) {
            raw.resize(raw_slice);
        }
        auto * base = static_cast<uint8_t *>(tensor->data);
        // Repack slices back-to-front using a single-slice scratch buffer:
        // because compact_slice >= raw_slice, slice s writes at s * compact_slice >= s * raw_slice
        // and never overwrites any unread lower slice [0 .. s - 1].
        for (int64_t s = n_slices - 1; s >= 0; --s) {
            memcpy(raw.data(), base + (size_t) s * raw_slice, raw_slice);
            htp_repack_q3k_compact(base + (size_t) s * compact_slice, raw.data(), tensor->ne[0], tensor->ne[1]);
        }
    } else {
        if (raw.size() < nbytes) {
            raw.resize(nbytes);
        }
        memcpy(raw.data(), tensor->data, nbytes);
        if (single_thread) {
            htp_repack_tensor_tiled_st(tensor, raw.data(), nbytes);
        } else {
            htp_repack_tensor_tiled(tensor, raw.data(), nbytes);
        }
    }
    ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED);
}

static void ggml_hexagon_graph_repack(const ggml_cgraph * graph, ggml_hexagon_session * sess) {
    std::vector<ggml_tensor *> small_tensors;
    std::vector<ggml_tensor *> large_tensors;
    std::unordered_set<ggml_tensor *> seen;
    size_t small_total_bytes = 0;

    // Bound per-worker scratch memory to <= 32 MiB; larger tensors (e.g., lm_head)
    // repack sequentially using multi-threaded column-tile splitting.
    constexpr size_t kParallelTensorMaxBytes = 32u * 1024u * 1024u;

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        if (!ggml_hexagon_op_is_compute(n)) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) {
            ggml_tensor * w = n->src[0];
            if (!w || w->data == nullptr || ggml_hexagon_tensor_is_tiled(w) || !ggml_hexagon_tensor_can_tile(w)) {
                continue;
            }
            if (!seen.insert(w).second) {
                continue;
            }
            const size_t nbytes = ggml_nbytes(w);
            const size_t scratch_bytes = ggml_hexagon_tensor_is_q3k_compact(w)
                ? ggml_row_size(w->type, w->ne[0]) * (size_t) w->ne[1]
                : nbytes;
            if (scratch_bytes <= kParallelTensorMaxBytes) {
                small_tensors.push_back(w);
                small_total_bytes += nbytes;
            } else {
                large_tensors.push_back(w);
            }
        }
    }

    if (small_tensors.empty() && large_tensors.empty()) {
        return;
    }

    if (!small_tensors.empty()) {
        const size_t n_workers = (small_tensors.size() >= 2 && small_total_bytes >= 512u * 1024u)
            ? std::min<size_t>(4, small_tensors.size())
            : 1;

        if (n_workers <= 1) {
            std::vector<uint8_t> raw;
            for (ggml_tensor * w : small_tensors) {
                ggml_hexagon_tensor_repack_with_buf(w, sess, raw, /*single_thread=*/false);
            }
        } else {
            // Process larger tensors first for better load balance across workers.
            std::sort(small_tensors.begin(), small_tensors.end(),
                [](const ggml_tensor * a, const ggml_tensor * b) {
                    return ggml_nbytes(a) > ggml_nbytes(b);
                });
            std::atomic<size_t> next_idx{0};
            std::mutex exc_mtx;
            std::exception_ptr worker_exc;
            std::atomic<bool> failed{false};
            auto worker_fn = [&]() {
                try {
                    std::vector<uint8_t> raw;
                    while (!failed.load(std::memory_order_relaxed)) {
                        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= small_tensors.size()) {
                            break;
                        }
                        ggml_hexagon_tensor_repack_with_buf(small_tensors[idx], sess, raw, /*single_thread=*/true);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) {
                        worker_exc = std::current_exception();
                    }
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1);
            for (size_t t = 0; t + 1 < n_workers; ++t) {
                workers.emplace_back(worker_fn);
            }
            worker_fn();
            for (auto & th : workers) {
                th.join();
            }
            if (worker_exc) {
                std::rethrow_exception(worker_exc);
            }
        }
    }

    if (!large_tensors.empty()) {
        std::vector<uint8_t> raw;
        for (ggml_tensor * w : large_tensors) {
            ggml_hexagon_tensor_repack_with_buf(w, sess, raw, /*single_thread=*/false);
        }
    }
}

static bool ggml_hexagon_opnode_try_slab(htp_opnode & node) {
    if (!node.node || node.node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * w0 = node.node->src[0];
    if (!w0 || !w0->buffer || !ggml_backend_buffer_is_hexagon(w0->buffer)) {
        return false;
    }
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta)) {
        return false;
    }
    HEX_VERBOSE("ggml-hex: check-slab tensor=%s group=%zu peer=%p slots=%u\n",
                w0->name, meta.group.size(), (void *) meta.peer, meta.n_slots);
    if (meta.chunk_routes) {
        node.inputs.push_back(meta.chunk_routes);
        node.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
        return true;
    }
    if (meta.registry_id != 0 && meta.registry_slots > 0) {
        node.opcode = HTP_OP_MUL_MAT_ID_REGISTRY;
        return true;
    }
    if (meta.group.size() > 1) {
        const size_t n = meta.group.size();
        GGML_ASSERT(n + 2 <= HTP_OP_MAX_INPUTS);
        GGML_ASSERT(node.inputs.size() == 3);
        node.opcode = HTP_OP_MUL_MAT_ID_SLAB_N;
        HEX_VERBOSE("ggml-hex: slab-N-op tensor=%s weights=%zu local0=%lld\n",
                    w0->name, n, (long long) w0->ne[2]);
        for (size_t i = 1; i < n; ++i) {
            node.inputs.push_back(meta.group[i] ? meta.group[i] : w0);
        }
        return true;
    }
    if (!meta.peer || meta.n_slots == 0) {
        return false;
    }
    node.opcode = HTP_OP_MUL_MAT_ID_SLAB;
    GGML_ASSERT(node.inputs.size() == 3);
    node.inputs.push_back(meta.peer);
    return true;
}

static bool ggml_hexagon_opnode_solve_slab_kparams(htp_opnode & node) {
    const ggml_tensor * w0 = node.node ? node.node->src[0] : nullptr;
    if (!w0) {
        GGML_LOG_ERROR("ggml-hex: slab op without weight tensor\n");
        return false;
    }
    if (node.opcode == HTP_OP_MUL_MAT_ID_SLAB_NX || node.opcode == HTP_OP_MUL_MAT_ID_CHUNKS_NX) {
        return true;
    }
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta)) {
        GGML_LOG_ERROR("ggml-hex: slab op %s missing slab metadata\n", w0->name);
        return false;
    }
    auto * mkp = node.kparams<htp_mm_kernel_params>();
    if (node.opcode == HTP_OP_MUL_MAT_ID_CHUNKS) {
        mkp->slab_n_slots  = meta.n_slots;
        mkp->slab_n_local0 = meta.n_local0;
    } else if (node.opcode == HTP_OP_MUL_MAT_ID_REGISTRY) {
        mkp->slab_n_slots    = meta.registry_slots;
        mkp->slab_n_local0   = meta.registry_id;
        mkp->slab_n_local0_1 = meta.registry_family;
        mkp->slab_n_weights  = 0;
    } else if (node.opcode == HTP_OP_MUL_MAT_ID_SLAB_N) {
        uint32_t inactive = 0;
        for (size_t i = 1; i < meta.group.size(); ++i) {
            if (!meta.group[i]) inactive |= 1u << i;
        }
        mkp->slab_n_slots    = meta.n_slots;
        mkp->slab_n_local0   = (uint32_t) w0->ne[2];
        mkp->slab_n_local0_1 = inactive;
        mkp->slab_n_weights  = (uint32_t) meta.group.size();
    } else {
        mkp->slab_n_slots   = meta.n_slots;
        mkp->slab_n_local0  = meta.n_local0;
        mkp->slab_n_weights = 0;
    }
    return true;
}

// GGML_HEXAGON_OPPOLL=2: collect the activation row count of a compute node.
// MUL_MAT keeps src[1] = activations (src[0] = weights) also after op fusion
// (_NX/_ADD only changes the opcode, not node->op).  For MUL_MAT, ne[1..3] are
// the token/batch dims; their product is the number of rows the DSP processes.
//
// MUL_MAT_ID is different: src[1] is the expert activation, e.g. the down
// projection's [n_ff, n_expert_used, n_tokens], so src[1]->ne[1] is the number
// of experts used (top-8 => 8), not the token count.  The token count is the
// ids tensor src[2]->ne[1] ([n_expert_used, n_tokens, 1, 1]).  A missing ids
// tensor is recorded as 0 rows (block); it must not fall back to src[1].
// Any conflicting row count makes the hint conservative (block), see
// ggml-hexagon-oppoll.h.  The batch-level AND in graph_compute() stays as the
// conservative amplification it always was.
static void ggml_hexagon_oppoll_add_htp_node(ggml_hexagon_oppoll_hint & hint, const htp_opnode & node) {
    const ggml_tensor * t = node.node;
    if (t == nullptr || t->src[1] == nullptr) {
        return;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        ggml_hexagon_oppoll_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT_ID,
                                     t->src[1]->ne, ids ? ids->ne : nullptr);
        return;
    }
    if (t->op != GGML_OP_MUL_MAT) {
        return;
    }
    ggml_hexagon_oppoll_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT, t->src[1]->ne, nullptr);
}

static void ggml_hexagon_bw_decode_add_htp_node(ggml_hexagon_bw_decode_hint & hint, const htp_opnode & node) {
    const ggml_tensor * t = node.node;
    if (t == nullptr || t->src[0] == nullptr || t->src[1] == nullptr) {
        return;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        ggml_hexagon_bw_decode_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT_ID,
                                        t->src[0]->ne, t->src[1]->ne, ids ? ids->ne : nullptr);
        return;
    }
    if (t->op != GGML_OP_MUL_MAT) {
        return;
    }
    ggml_hexagon_bw_decode_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT,
                                    t->src[0]->ne, t->src[1]->ne, nullptr);
}

static bool hexagon_session_build_graph_entry(
        ggml_hexagon_session *      sess,
        ggml_cgraph *               graph,
        ggml_hexagon_cached_graph & out_entry) {
    out_entry = ggml_hexagon_cached_graph{};

    ggml_hexagon_graph_repack(graph, sess);

    htp_fusion_tag_graph(graph);

    size_t n_compute = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (ggml_hexagon_op_is_compute(graph->nodes[i])) {
            ++n_compute;
        }
    }
    out_entry.nodes.reserve(n_compute);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        if (!ggml_hexagon_op_is_compute(n)) {
            continue;
        }

        if (n->op == GGML_OP_ADD) {
            htp_opnode winner;
            if (try_fuse_dspark_winner(sess, graph, i, winner)) {
                ggml_hexagon_oppoll_add_htp_node(out_entry.oppoll_hint, winner);
                ggml_hexagon_bw_decode_add_htp_node(out_entry.bw_hint, winner);
                out_entry.nodes.push_back(std::move(winner));
                i += HTP_DSPARK_WINNER_NODES - 1;
                continue;
            }
        }

        const htp_op_code opcode = htp_op_remap(n);
        if (opcode == HTP_OP_INVALID) {
            GGML_LOG_ERROR("ggml-hex: %s graph-compute %s is not supported\n", sess->c_name(), ggml_op_desc(n));
            sess->set_nonfatal_error(HTP_STATUS_NO_SUPPORT);
            return false;
        }

        htp_opnode node(opcode, n);
        if (!htp_kparams_solve(sess, node)) {
            GGML_LOG_ERROR("ggml-hex: %s graph-compute kparams solve failed for %s\n", sess->c_name(), ggml_op_desc(n));
            sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
            return false;
        }

        if (opcode == HTP_OP_MOE_MAP_SLOTS) {
            const auto * desc = ggml_hexagon_get_moe_slot_map_desc(n);
            if (!desc || out_entry.nodes.size() > 0xFFFFu) {
                GGML_LOG_ERROR("ggml-hex: %s invalid Stage-2 MOE_MAP_SLOTS node descriptor\n", sess->c_name());
                sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                return false;
            }
            memset(node.params, 0, sizeof(node.params));
            node.params[0] = desc->layer;
            node.params[1] = (int32_t) out_entry.nodes.size();
            node.params[2] = (int32_t) desc->n_slots;
            node.params[3] = (int32_t) ggml_nelements(n);
            out_entry.has_moe_slot_map = true;
            out_entry.moe_slot_map_nodes.push_back({ (uint32_t) out_entry.nodes.size(), n });
        } else if (opcode == HTP_OP_GATED_DELTA_NET) {
            if ((node.kparams<htp_gdn_kernel_params>()->flags & HTP_GDN_FLAG_TREE_VERIFY) != 0u) {
                out_entry.has_dynamic_tree = true;
            }
        } else if (opcode == HTP_OP_SSM_CONV) {
            if ((node.kparams<htp_ssm_conv_kernel_params>()->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u) {
                out_entry.has_dynamic_tree = true;
            }
        }

        if (ggml_hexagon_opnode_try_slab(node)) {
            if (!ggml_hexagon_opnode_solve_slab_kparams(node)) {
                sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                return false;
            }
        }

        ggml_hexagon_oppoll_add_htp_node(out_entry.oppoll_hint, node);
        ggml_hexagon_bw_decode_add_htp_node(out_entry.bw_hint, node);

        out_entry.nodes.push_back(std::move(node));
    }

    out_entry.node_count = out_entry.nodes.size();
    return true;
}

// C++ graph preparation may allocate. Only the checked backend callback below
// converts the opaque backend handle and translates exceptions to ggml_status.
static ggml_status hexagon_session_compute_graph(ggml_hexagon_session * sess, ggml_cgraph * graph) {
    if (sess->has_error()) {
        return GGML_STATUS_FAILED;
    }

    HEX_VERBOSE("ggml-hex: %s graph-compute n_nodes %d\n", sess->c_name(), graph->n_nodes);

    ggml_hexagon_cached_graph local_entry;

    // Invalidate all cached split graphs whenever slab bindings or buffer mappings change.
    const uint64_t slab_gen = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
    const uint64_t buf_gen  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
    if (slab_gen != sess->cached_slab_gen || buf_gen != sess->cached_buf_gen) {
        sess->graph_cache.clear();
        sess->cached_slab_gen = slab_gen;
        sess->cached_buf_gen  = buf_gen;
    }

    // Look up the split uid before repack/fusion/kparams. The hit flag used by
    // RTT v2 and the nodes actually enqueued come from the same lookup. With
    // capacity 1 this reproduces the legacy `cached_uid == graph->uid` test;
    // uid == 0 is never cached and always returns nullptr.
    ggml_hexagon_cached_graph * entry_ptr = sess->graph_cache.get_mut(graph->uid);
    const bool compiled_replay_allowed =
        opt_compiled_batch_cache != 0 &&
        !htp_prof_mode_is_active(sess->profiler_mode) &&
        !opt_verbose &&
        sess->mdev.count == 1;
    // If a cached entry released its raw htp_opnode vector after compiling wire
    // batches, but compiled replay is unavailable for this call, rebuild cleanly.
    if (entry_ptr != nullptr && entry_ptr->nodes.empty() && entry_ptr->node_count > 0 &&
        !(compiled_replay_allowed && entry_ptr->compiled_valid &&
          !entry_ptr->has_dynamic_tree)) {
        entry_ptr = nullptr;
    }
    const bool cache_hit = (entry_ptr != nullptr);
    if (entry_ptr != nullptr && entry_ptr->has_dynamic_tree &&
        !htp_kparams_refresh_dynamic_tree(entry_ptr->nodes.data(), entry_ptr->nodes.size())) {
        GGML_LOG_ERROR("ggml-hex: %s invalid dynamic tree_parent in cached split uid=%" PRIu64 "\n",
                       sess->c_name(), graph->uid);
        return GGML_STATUS_FAILED;
    }

    // v2 graph attribution.  Only reached with the trace on and V2=1, so the
    // disabled path keeps its single `if (rtt_enabled)` checks and never calls
    // clock_gettime()/allocates/formats a string.
    const bool rtt_graph_v2 = sess->rtt_enabled && opt_rtt_trace_v2;
    if (rtt_graph_v2) {
        sess->cur_graph_uid       = graph->uid;
        sess->cur_graph_cache_hit = cache_hit;
        sess->cur_graph_nodes     = (uint32_t) graph->n_nodes;
        sess->cur_graph_prep_ns   = 0;
        ++sess->rtt_n_graphs;
        if (graph->uid != 0) {
            sess->rtt_unique_uids.insert(graph->uid);
        }
        if (cache_hit) {
            ++sess->rtt_n_cache_hits;
        }
    }

    if (!cache_hit) {
        uint64_t rtt_prep_t0_ns = 0;
        if (rtt_graph_v2) {
            rtt_prep_t0_ns = ggml_hexagon_rtt_now_ns();
        }

        if (!hexagon_session_build_graph_entry(sess, graph, local_entry)) {
            return GGML_STATUS_FAILED;
        }

        if (graph->uid != 0) {
            entry_ptr = sess->graph_cache.put_mut(graph->uid, std::move(local_entry));
        }
        if (entry_ptr == nullptr) {
            entry_ptr = &local_entry;
        }

        if (rtt_graph_v2) {
            const uint64_t rtt_prep_ns = ggml_hexagon_rtt_now_ns() - rtt_prep_t0_ns;
            sess->cur_graph_prep_ns = rtt_prep_ns;
            sess->rtt_prep_ns      += rtt_prep_ns;
        }
    }

    const std::vector<htp_opnode> * nodes_ptr = &entry_ptr->nodes;

    // =2 auto / adaptive DMA pacing: decide before enqueue_op()/flush_batch()
    // can submit the first batch.  The hint is per graph (and snapshot per
    // batch in flush_batch), so a 4-row verify graph is classified as decode
    // while a 128-token prefill is classified as non-decode.  A graph with no
    // compute nodes leaves the open batch state untouched.
    sess->sync_bw_mode();
    const bool bw_active = sess->bw_ctrl.is_active();
    if (entry_ptr->node_count > 0) {
        const ggml_hexagon_bw_decode_hint & bw_hint = entry_ptr->bw_hint;
        bool graph_bw_decode = bw_hint.is_decode();
        if (sess->op_batch->n_ops > 0) {
            graph_bw_decode = graph_bw_decode && sess->open_batch_bw_decode;
        }
        sess->bw_decode            = graph_bw_decode;
        sess->open_batch_bw_decode = graph_bw_decode;

        if (opt_oppoll == 2 || bw_active) {
            const ggml_hexagon_oppoll_hint & hint = entry_ptr->oppoll_hint;
            bool graph_poll = ggml_hexagon_oppoll_decode_from_hints(hint, bw_hint);
            if (sess->op_batch->n_ops > 0) {
                // Ops from an earlier graph are still open in this batch; spin only
                // if both graphs are decode-sized (conservative if either is not).
                graph_poll = graph_poll && sess->open_batch_poll;
            }
            sess->poll_decode     = graph_poll;
            sess->open_batch_poll = graph_poll;
            sess->n_tokens        = bw_hint.have_candidate
                ? (uint32_t) bw_hint.max_rows
                : (hint.have_candidate ? (uint32_t) hint.n_tokens : 0);
            HEX_VERBOSE("ggml-hex: oppoll=%d poll_decode=%d bw_decode=%d n_tokens=%d\n",
                        opt_oppoll, sess->poll_decode ? 1 : 0, sess->bw_decode ? 1 : 0, (int) sess->n_tokens);
        }
    }

    const bool has_moe_slot_map = entry_ptr->has_moe_slot_map;

    if (!has_moe_slot_map) {
        const bool can_use_compiled_entry =
            compiled_replay_allowed &&
            graph->uid != 0 &&
            entry_ptr != &local_entry &&
            entry_ptr->node_count > 0 &&
            !entry_ptr->has_dynamic_tree;

        if (can_use_compiled_entry && entry_ptr->compiled_valid) {
            // Preserve exact FIFO ordering if a previous non-compiled split left
            // ops open in op_batch before replaying this split's compiled batches.
            if (!sess->op_batch->empty()) {
                sess->flush_async();
            } else {
                sess->flush_peers();
            }
            for (const auto & cb : entry_ptr->compiled_batches) {
                sess->flush_compiled_batch(cb);
            }
            if (sess->has_error()) {
                return GGML_STATUS_FAILED;
            }
            return GGML_STATUS_SUCCESS;
        }

        const bool can_capture_compiled = can_use_compiled_entry && sess->op_batch->empty();

        struct compile_sink_guard {
            ggml_hexagon_session * sess;
            ~compile_sink_guard() { sess->compile_sink = nullptr; }
        } sink_guard { sess };

        if (can_capture_compiled) {
            entry_ptr->compiled_batches.clear();
            entry_ptr->compiled_valid = false;
            sess->compile_sink = &entry_ptr->compiled_batches;
        }

        for (const auto & node : *nodes_ptr) {
            sess->enqueue_op(node);
        }

        if (can_capture_compiled) {
            if (!sess->op_batch->empty()) {
                sess->flush_async();
            }
            sess->compile_sink = nullptr;
            if (!sess->has_error() && !entry_ptr->compiled_batches.empty()) {
                entry_ptr->compiled_valid = true;
                // Release redundant ~900 B/node htp_opnode vector once compiled wire
                // batches are sealed, cutting per-graph Hexagon cache RAM by ~90%.
                std::vector<htp_opnode>().swap(entry_ptr->nodes);
            } else {
                entry_ptr->compiled_batches.clear();
            }
        }

        if (sess->has_error()) {
            return GGML_STATUS_FAILED;
        }

        return GGML_STATUS_SUCCESS;
    }

    // Stage-2 HTP_OP_MOE_MAP_SLOTS execution loop:
    // Keep at most one opbatch in flight so an early-break HTP_STATUS_MOE_MISS
    // at layer `il` never races with a pre-queued subsequent batch. On miss,
    // handle ONLY layer `il` on CPU and resume seamlessly at `miss_idx + 1`
    // (layer `il`'s MUL_MAT_ID) with zero recomputation of layers 0..il-1 or
    // layer `il`'s attention/GDN/router.
    if (sess->mdev.count > 1 || !sess->dev_ctx || sess->dev_ctx->dev_id != 0) {
        GGML_LOG_ERROR("ggml-hex: %s Stage-2 MOE_MAP_SLOTS requires single-session HTP0 (mdev=%u dev_id=%d)\n",
                       sess->c_name(), (unsigned) sess->mdev.count,
                       sess->dev_ctx ? sess->dev_ctx->dev_id : -1);
        sess->set_nonfatal_error(HTP_STATUS_NO_SUPPORT);
        return GGML_STATUS_FAILED;
    }

    sess->flush_sync();
    if (sess->moe_miss_pending) {
        sess->moe_miss_pending = false;
        sess->last_error = HTP_STATUS_INTERNAL_ERR;
        return GGML_STATUS_FAILED;
    }
    if (sess->has_error()) {
        return GGML_STATUS_FAILED;
    }

    // Recover cleanly when `on_miss` mutates slab/buffer mappings mid-graph
    // (e.g. paged DMA64 chunk alloc/evict): discard all stale compiled batches,
    // op_batch descriptors, and cached opnodes so zero dangling DMA64 VAs can
    // survive, rebuild fresh opnodes from `graph` against the new slab/buffer
    // generations, validate the exact missed node, and resume at `miss_idx + 1`.
    auto recover_stage2_gen_change = [&](uint32_t miss_node_idx,
                                         const ggml_tensor * miss_tensor,
                                         uint64_t slab_after,
                                         uint64_t buf_after,
                                         size_t & out_cursor) -> bool {
        sess->op_batch->reset();
        sess->compile_sink = nullptr;
        sess->graph_cache.clear();
        sess->cached_slab_gen = slab_after;
        sess->cached_buf_gen  = buf_after;

        ggml_hexagon_cached_graph rebuilt;
        if (!hexagon_session_build_graph_entry(sess, graph, rebuilt)) {
            return false;
        }
        size_t resume_cursor = 0;
        if (!ggml_hexagon_stage2_validate_rebuild_resume(
                miss_node_idx,
                miss_tensor,
                rebuilt.nodes.size(),
                [&](uint32_t idx) { return (uint32_t) rebuilt.nodes[idx].opcode; },
                [&](uint32_t idx) { return rebuilt.nodes[idx].node; },
                (uint32_t) HTP_OP_MOE_MAP_SLOTS,
                resume_cursor)) {
            GGML_LOG_ERROR("ggml-hex: %s Stage-2 mid-graph rebuild mismatch at node_idx=%u/%zu; failing closed\n",
                           sess->c_name(), (unsigned) miss_node_idx, rebuilt.nodes.size());
            sess->last_error = HTP_STATUS_INTERNAL_ERR;
            return false;
        }
        local_entry = std::move(rebuilt);
        entry_ptr   = &local_entry;
        nodes_ptr   = &local_entry.nodes;
        out_cursor  = resume_cursor;
        HEX_VERBOSE("ggml-hex: %s Stage-2 mid-graph slab/buf gen change at node_idx=%u; rebuilt %zu nodes, resuming at cursor=%zu\n",
                    sess->c_name(), (unsigned) miss_node_idx, nodes_ptr->size(), out_cursor);
        return true;
    };

    const bool can_use_compiled_stage2 =
        compiled_replay_allowed &&
        graph->uid != 0 &&
        entry_ptr != &local_entry &&
        entry_ptr->node_count > 0 &&
        !entry_ptr->has_dynamic_tree;

    size_t cursor = 0;
    bool recovered_from_compiled = false;

    if (can_use_compiled_stage2 && entry_ptr->compiled_valid) {
        ggml_hexagon_stage2_replay_diag diag{};
        const auto replay_status = ggml_hexagon_stage2_replay_batches(
                entry_ptr->compiled_batches,
                entry_ptr->node_count,
                entry_ptr->moe_slot_map_nodes,
                (uint32_t) HTP_OP_MOE_MAP_SLOTS,
                [sess]() { sess->flush_peers(); },
                [sess](const ggml_hexagon_compiled_batch & cb, uint32_t slice_start,
                       bool & miss_pending, uint32_t & miss_packed, bool & backend_error) {
                    sess->flush_compiled_batch(cb, slice_start);
                    sess->flush_pending(true);
                    if (sess->moe_miss_pending) {
                        sess->moe_miss_pending = false;
                        miss_pending = true;
                        miss_packed  = sess->moe_miss_node_idx;
                        return;
                    }
                    backend_error = sess->has_error();
                },
                [sess](const ggml_tensor * miss_tensor, uint32_t miss_node_idx, bool & gen_changed) -> bool {
                    const auto * desc = ggml_hexagon_get_moe_slot_map_desc(miss_tensor);
                    if (!desc || !desc->on_miss || !miss_tensor->src[1]) {
                        GGML_LOG_ERROR("ggml-hex: %s missing Stage-2 miss callback at node_idx=%u\n",
                                       sess->c_name(), (unsigned) miss_node_idx);
                        return false;
                    }
                    const uint64_t slab_before = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                    const uint64_t buf_before  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                    // sess->op_batch->n_ops is already 0 and batch_rsp_seq == batch_req_seq,
                    // so sess->is_idle() is true while on_miss() calls ggml_backend_tensor_get/set.
                    const bool ok = desc->on_miss(
                            desc->runtime_ctx,
                            desc->layer,
                            miss_tensor->src[1],
                            const_cast<ggml_tensor *>(miss_tensor));
                    if (!ok) {
                        GGML_LOG_ERROR("ggml-hex: %s Stage-2 miss handler failed at layer=%d node_idx=%u\n",
                                       sess->c_name(), (int) desc->layer, (unsigned) miss_node_idx);
                        return false;
                    }
                    const uint64_t slab_after = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                    const uint64_t buf_after  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                    gen_changed = (slab_after != slab_before || buf_after != buf_before);
                    return true;
                },
                &diag);

        if (replay_status == ggml_hexagon_stage2_replay_status::OK) {
            return GGML_STATUS_SUCCESS;
        }
        if (replay_status == ggml_hexagon_stage2_replay_status::GEN_CHANGED_MID_GRAPH) {
            // Capture miss_tensor BEFORE graph_cache.clear() frees entry_ptr.
            const ggml_tensor * miss_tensor = ggml_hexagon_find_moe_slot_map_ref(
                    entry_ptr->moe_slot_map_nodes, diag.miss_node_idx);
            const uint64_t slab_after = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
            const uint64_t buf_after  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
            if (!recover_stage2_gen_change(diag.miss_node_idx, miss_tensor, slab_after, buf_after, cursor)) {
                return GGML_STATUS_FAILED;
            }
            recovered_from_compiled = true;
        } else {
            if (replay_status == ggml_hexagon_stage2_replay_status::INVALID_MISS_PAYLOAD ||
                replay_status == ggml_hexagon_stage2_replay_status::MISSING_SLOT_MAP_REF) {
                GGML_LOG_ERROR("ggml-hex: %s invalid Stage-2 compiled HTP_STATUS_MOE_MISS batch=%zu rel_op=%u abs_op=%u/%u node_idx=%u/%zu\n",
                               sess->c_name(), diag.batch_idx, (unsigned) diag.miss_rel_op,
                               (unsigned) diag.miss_abs_op, (unsigned) diag.batch_n_ops,
                               (unsigned) diag.miss_node_idx, entry_ptr->node_count);
                sess->last_error = HTP_STATUS_INTERNAL_ERR;
            } else if (replay_status == ggml_hexagon_stage2_replay_status::ON_MISS_FAILED) {
                sess->last_error = HTP_STATUS_INTERNAL_ERR;
            }
            return GGML_STATUS_FAILED;
        }
    }

    bool can_capture_compiled_stage2 =
        !recovered_from_compiled && can_use_compiled_stage2 && sess->op_batch->empty();

    struct stage2_compile_sink_guard {
        ggml_hexagon_session * sess;
        ~stage2_compile_sink_guard() { sess->compile_sink = nullptr; }
    } stage2_sink_guard { sess };

    if (can_capture_compiled_stage2) {
        entry_ptr->compiled_batches.clear();
        entry_ptr->compiled_valid = false;
        sess->compile_sink = &entry_ptr->compiled_batches;
    }

    bool has_carried = false;
    htp_opnode carried_node;
    while (true) {
        if (has_carried || cursor < nodes_ptr->size()) {
            const htp_opnode & node = has_carried ? carried_node : (*nodes_ptr)[cursor];
            if (!has_carried) {
                sess->prepare_node_buffers(node);
            }

            const bool fits_tensors = sess->op_batch->fit_tensors(node);
            if (opt_opfusion && fits_tensors && sess->op_batch->try_fuse(node)) {
                if (has_carried) { has_carried = false; } else { ++cursor; }
                continue;
            }
            if (!sess->op_batch->full() && fits_tensors) {
                if (sess->op_batch->empty()) {
                    sess->snapshot_rtt_graph_v2();
                    sess->start_batch();
                    if (!sess->op_batch->fit_tensors(node)) {
                        g_p1a_fit_empty_fail.fetch_add(1, std::memory_order_relaxed);
                        GGML_LOG_ERROR("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", sess->c_name());
                        sess->op_batch->reset();
                        if (can_capture_compiled_stage2) {
                            entry_ptr->compiled_batches.clear();
                        }
                        sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                        return GGML_STATUS_FAILED;
                    }
                }
                sess->op_batch->add_op(node);
                if (opt_opfusion && node.opcode == HTP_OP_GATED_DELTA_NET) {
                    sess->op_batch->try_fuse_l2_gdn();
                } else if (opt_opfusion && node.opcode == HTP_OP_CPY && node.node && node.node->op == GGML_OP_CPY) {
                    sess->op_batch->try_fuse_conv_snap();
                } else if (opt_opfusion && node.opcode == HTP_OP_ADD) {
                    if (!sess->op_batch->try_fuse_clsm_gate() &&
                        !sess->op_batch->try_fuse_residual_proj() &&
                        !sess->op_batch->try_fuse_top_k_mask() &&
                        !sess->op_batch->try_fuse_qsa_expand_add()) {
                        sess->op_batch->try_fuse_dflash2_conv();
                    }
                } else if (opt_opfusion && node.opcode == HTP_OP_SCALE) {
                    sess->op_batch->try_fuse_qsa_mean_pool();
                } else if (opt_opfusion && node.opcode == HTP_OP_SUM_ROWS) {
                    sess->op_batch->try_fuse_qsa_lightning_indexer();
                } else if (opt_opfusion && node.opcode == HTP_OP_DIV) {
                    sess->op_batch->try_fuse_moe_router();
                } else if (opt_opfusion && node.opcode == HTP_OP_FLASH_ATTN_EXT) {
                    sess->op_batch->try_fuse_fa_qsa_gather(/*after_qsa_stats=*/false);
                } else if (opt_opfusion && node.opcode == HTP_OP_CONCAT) {
                    if (!sess->op_batch->try_fuse_topk_concat()) {
                        if (sess->op_batch->try_fuse_fa_qsa_stats()) {
                            sess->op_batch->try_fuse_fa_qsa_gather(/*after_qsa_stats=*/true);
                        }
                    }
                } else if (opt_opfusion && node.opcode == HTP_OP_GLU_SIGMOID) {
                    sess->op_batch->try_fuse_cont_glu_sigmoid();
                    sess->op_batch->try_fuse_hadamard_glu_sigmoid();
                }
                if (has_carried) { has_carried = false; } else { ++cursor; }
                continue;
            }
            if (sess->op_batch->empty()) {
                g_p1a_fit_empty_fail.fetch_add(1, std::memory_order_relaxed);
                GGML_LOG_ERROR("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", sess->c_name());
                sess->op_batch->reset();
                if (can_capture_compiled_stage2) {
                    entry_ptr->compiled_batches.clear();
                }
                sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                return GGML_STATUS_FAILED;
            }
            if (!fits_tensors) {
                const char * why = "ok";
                sess->op_batch->fit_tensors(node, &why);
                g_p1a_fit_flush.fetch_add(1, std::memory_order_relaxed);
                if      (strcmp(why, "bufs") == 0) g_p1a_fit_bufs.fetch_add(1, std::memory_order_relaxed);
                else if (strcmp(why, "tens") == 0) g_p1a_fit_tens.fetch_add(1, std::memory_order_relaxed);
                else if (strcmp(why, "vmem") == 0) g_p1a_fit_vmem.fetch_add(1, std::memory_order_relaxed);
                if (!has_carried && opt_opfusion &&
                    sess->op_batch->try_pop_and_fuse_across_flush(node, carried_node)) {
                    has_carried = true;
                    ++cursor;
                }
            }
        } else if (sess->op_batch->empty()) {
            break;
        }

        // Execute the packed op_batch with zero-repack slice resume on HTP_STATUS_MOE_MISS.
        sess->flush_peers();
        uint32_t slice_start = 0;
        while (slice_start < sess->op_batch->n_ops) {
            sess->flush_batch_slice(slice_start, /*keep_batch=*/true);
            sess->flush_pending(true);
            if (sess->moe_miss_pending) {
                sess->moe_miss_pending = false;
                const uint32_t packed        = sess->moe_miss_node_idx;
                const uint32_t miss_rel_op   = htp_moe_unpack_miss_rel_op(packed);
                const uint32_t miss_node_idx = htp_moe_unpack_miss_node_idx(packed);
                const uint32_t miss_abs_op   = slice_start + miss_rel_op;
                if (miss_abs_op >= sess->op_batch->n_ops ||
                    miss_node_idx >= nodes_ptr->size() ||
                    (*nodes_ptr)[miss_node_idx].opcode != HTP_OP_MOE_MAP_SLOTS ||
                    sess->op_batch->h_ops[miss_abs_op].opcode != HTP_OP_MOE_MAP_SLOTS ||
                    (uint32_t) sess->op_batch->h_ops[miss_abs_op].params[1] != miss_node_idx) {
                    GGML_LOG_ERROR("ggml-hex: %s invalid HTP_STATUS_MOE_MISS rel_op=%u abs_op=%u/%u node_idx=%u/%zu\n",
                                   sess->c_name(), (unsigned) miss_rel_op, (unsigned) miss_abs_op,
                                   (unsigned) sess->op_batch->n_ops, (unsigned) miss_node_idx, nodes_ptr->size());
                    sess->op_batch->reset();
                    if (can_capture_compiled_stage2) {
                        entry_ptr->compiled_batches.clear();
                    }
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                const ggml_tensor * miss_tensor = (*nodes_ptr)[miss_node_idx].node;
                const auto * desc = ggml_hexagon_get_moe_slot_map_desc(miss_tensor);
                if (!desc || !desc->on_miss || !miss_tensor->src[1]) {
                    GGML_LOG_ERROR("ggml-hex: %s missing Stage-2 miss callback at node_idx=%u\n",
                                   sess->c_name(), (unsigned) miss_node_idx);
                    sess->op_batch->reset();
                    if (can_capture_compiled_stage2) {
                        entry_ptr->compiled_batches.clear();
                    }
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                // Temporarily expose n_ops == 0 to is_idle() and detach compile_sink
                // while on_miss() calls ggml_backend_tensor_get/set (which call
                // flush_sync_if_needed()). RAII guard restores state and resets the
                // batch on exception unwind without resurrecting n_ops after an
                // explicit reset() on error return.
                struct stage2_nops_guard {
                    ggml_hexagon_session *       sess;
                    uint32_t                     saved_n_ops;
                    decltype(sess->compile_sink) saved_compile_sink;
                    bool                         completed;
                    ~stage2_nops_guard() {
                        if (!completed) {
                            sess->op_batch->n_ops = saved_n_ops;
                            sess->op_batch->reset();
                            sess->compile_sink = saved_compile_sink;
                        }
                    }
                } nops_guard { sess, sess->op_batch->n_ops, sess->compile_sink, false };
                sess->op_batch->n_ops = 0;
                sess->compile_sink    = nullptr;
                const uint64_t slab_before = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                const uint64_t buf_before  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                const bool ok = desc->on_miss(
                        desc->runtime_ctx,
                        desc->layer,
                        miss_tensor->src[1],
                        const_cast<ggml_tensor *>(miss_tensor));
                nops_guard.completed  = true;
                sess->op_batch->n_ops = nops_guard.saved_n_ops;
                sess->compile_sink    = nops_guard.saved_compile_sink;
                if (!ok) {
                    GGML_LOG_ERROR("ggml-hex: %s Stage-2 miss handler failed at layer=%d node_idx=%u\n",
                                   sess->c_name(), (int) desc->layer, (unsigned) miss_node_idx);
                    sess->op_batch->reset();
                    if (can_capture_compiled_stage2) {
                        entry_ptr->compiled_batches.clear();
                    }
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                const uint64_t slab_after = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                const uint64_t buf_after  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                if (slab_after != slab_before || buf_after != buf_before) {
                    can_capture_compiled_stage2 = false;
                    if (!recover_stage2_gen_change(miss_node_idx, miss_tensor, slab_after, buf_after, cursor)) {
                        return GGML_STATUS_FAILED;
                    }
                    has_carried  = false;
                    carried_node = htp_opnode();
                    break;
                }
                slice_start = miss_abs_op + 1;
                continue;
            }
            if (sess->has_error()) {
                sess->op_batch->reset();
                if (can_capture_compiled_stage2) {
                    entry_ptr->compiled_batches.clear();
                }
                return GGML_STATUS_FAILED;
            }
            break;
        }
        sess->op_batch->reset();
    }

    if (can_capture_compiled_stage2) {
        sess->compile_sink = nullptr;
        if (!sess->has_error() && !entry_ptr->compiled_batches.empty()) {
            entry_ptr->compiled_valid = true;
            // Release redundant ~900 B/node htp_opnode vector once compiled wire
            // batches are sealed; moe_slot_map_nodes preserves all Stage-2 callbacks.
            std::vector<htp_opnode>().swap(entry_ptr->nodes);
        } else {
            entry_ptr->compiled_batches.clear();
        }
    }

    return GGML_STATUS_SUCCESS;
}

ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    if (!backend || !backend->context || !graph) {
        return GGML_STATUS_FAILED;
    }
    auto * sess = static_cast<ggml_hexagon_session *>(backend->context);
    try {
        return hexagon_session_compute_graph(sess, graph);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s graph-compute exception: %s\n", sess->c_name(), exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s graph-compute unknown exception\n", sess->c_name());
    }
    // Both exception paths invalidate the same partial batch and capture state.
    sess->compile_sink     = nullptr;
    sess->moe_miss_pending = false;
    sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    if (sess->op_batch) {
        sess->op_batch->reset();
    }
    return GGML_STATUS_FAILED;
}

// A split wait is the first place an asynchronous DSP rejection may surface.
// Keep the session error sticky so later graph submissions also fail. The

enum ggml_hexagon_mem_range_type {
    HEXAGON_MEM_RANGE_TYPE_SRC,
    HEXAGON_MEM_RANGE_TYPE_DST,
};

struct ggml_hexagon_mem_range {
    uint64_t pb;
    uint64_t p0;
    uint64_t p1;
    ggml_hexagon_mem_range_type pt;
};

struct ggml_hexagon_mem_ranges {
    std::vector<ggml_hexagon_mem_range> ranges;

    void reset() {
        ranges.clear();
    }

    void add(const ggml_hexagon_mem_range & mr) {
        ranges.push_back(mr);
    }

    bool check(const ggml_hexagon_mem_range & mr) const {
        for (const auto & cmp : ranges) {
            if (mr.pb != cmp.pb) {
                continue;
            }
            if (mr.pt == HEXAGON_MEM_RANGE_TYPE_SRC && cmp.pt == HEXAGON_MEM_RANGE_TYPE_SRC) {
                continue;
            }
            if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
                return false;
            }
        }
        return true;
    }
};

static ggml_hexagon_mem_range ggml_hexagon_mem_range_from_tensor(const ggml_tensor * tensor, ggml_hexagon_mem_range_type pt) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    ggml_hexagon_mem_range mr;
    if (tensor->buffer) {
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        mr = {
            /*.pb =*/ (uint64_t) base,
            /*.p0 =*/ 0,
            /*.p1 =*/ 1024,
            /*.pt =*/ pt,
        };
    }
    return mr;
}

struct node_info {
    ggml_tensor * node;
    htp_opvec<ggml_tensor *, HTP_OP_MAX_FUSED> fused;

    const ggml_tensor * dst() const { return fused.empty() ? node : fused.back(); }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }
};

static void ggml_hexagon_mem_ranges_add_node(ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            mrs.add(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                mrs.add(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
            }
        }
    }
    mrs.add(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static bool ggml_hexagon_mem_ranges_check_node(const ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return true;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            if (!mrs.check(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                return false;
            }
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                if (!mrs.check(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                    return false;
                }
            }
        }
    }
    return mrs.check(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static std::vector<int> ggml_hexagon_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    ggml_hexagon_mem_ranges mrs;

    // The main goal here is to stack the MUL_MAT ops with the same src1 input.
    // This allows us to reuse dynamically quantized src1 in VTCM.

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        if (!htp_fusion_can_stack(node0.node)) {
            res.push_back(i0);
            used[i0] = true;
            continue;
        }

        // Look ahead far enough to stack sibling MUL_MATs sharing src1 across
        // speculative-verify GDN snapshot chains (e.g. ssm_beta/alpha/qkv + attn_gate).
        constexpr int N_FORWARD = 192;

        htp_opvec<int, N_FORWARD> stack;
        stack.push_back(i0);

        mrs.reset();

        for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
            if (used[i1]) {
                continue;
            }

            const auto & node1 = nodes[i1];

            if (htp_fusion_can_stack(node0.node, node1.node) && ggml_hexagon_mem_ranges_check_node(mrs, node1)) {
                stack.push_back(i1);
            } else {
                ggml_hexagon_mem_ranges_add_node(mrs, node1);
            }
        }

        for (int idx : stack) {
            res.push_back(idx);
            used[idx] = true;
        }
    }

    return res;
}

void ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params) {
    if (!backend || !backend->context || !gf) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (sess->has_error()) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s graph-optimize n_nodes %d\n", sess->c_name(), gf->n_nodes);

    try {
        ggml_hexagon_graph_repack(gf, sess);

        const int n = gf->n_nodes;

        std::vector<node_info> nodes;
        nodes.reserve(gf->n_nodes);

        // Pack nodes for reordering
        for (int i = 0; i < n; i++) {
            node_info node = { gf->nodes[i], {} };

            const int f = htp_fusion_max(gf, i);
            for (int k = 1; k < f; k++) {
                node.add_fused(gf->nodes[++i]);
            }

            nodes.push_back(std::move(node));
        }

        const auto order = ggml_hexagon_graph_optimize_reorder(nodes);

        // unfuse
        {
            int j = 0;
            for (const auto i : order) {
                const auto & node = nodes[i];

                gf->nodes[j++] = node.node;

                for (auto * fused : node.fused) {
                    gf->nodes[j++] = fused;
                }
            }
        }

        if (params && params->add_alloc_dep && opt_opfusion && htp_session_mdev_count(sess) <= 1) {
            htp_fusion_collect_fa_qsa_gather_alloc_deps(gf, params->add_alloc_dep, params->user_data);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s graph-optimize exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s graph-optimize unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    }
}

