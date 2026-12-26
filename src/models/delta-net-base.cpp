#include "../q4-gdn-state-probe.h"
#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"
#include "llama-model-config.h"
#include "q4-rs-dump.h"
#include "q4-rs-ring.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

// Dynamic graph input carrying I32 index tables for tree-verify Conv1D gather/snapshots.
// Recomputes indices from ubatch->tree_parent on every set_input() so all tree topologies
// with the same n_tree_nodes share a single cached graph and backend split UID.
class llm_graph_input_conv_tree_idx : public llm_graph_input_i {
public:
    llm_graph_input_conv_tree_idx(
            ggml_tensor * t,
            int64_t       kern_,
            int64_t       dilation_,
            int64_t       state_cols_,
            uint8_t       n_nodes_,
            bool          snaps_only_)
        : tensor(t),
          kern(kern_),
          dilation(dilation_),
          state_cols(state_cols_),
          n_tree_nodes(n_nodes_),
          snaps_only(snaps_only_) {
        const size_t n_vals = snaps_only
            ? (size_t) (n_tree_nodes * state_cols)
            : (size_t) (kern * n_tree_nodes + n_tree_nodes * state_cols);
        buf.resize(n_vals);
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (tensor == nullptr || ubatch == nullptr || ubatch->n_tree_nodes != n_tree_nodes || buf.empty()) {
            return;
        }
        const int64_t m = (int64_t) n_tree_nodes;
        auto anc_row = [&](int32_t t, int64_t steps_back) -> int32_t {
            int32_t cur = t;
            int64_t rem = steps_back;
            while (rem > 0 && cur >= 0) {
                cur = ubatch->tree_parent[cur];
                --rem;
            }
            if (cur >= 0) {
                return (int32_t) (state_cols + cur);
            }
            const int64_t hist_idx = state_cols - 1 - rem;
            return (int32_t) std::clamp<int64_t>(hist_idx, 0, std::max<int64_t>(0, state_cols - 1));
        };

        size_t pos = 0;
        if (!snaps_only) {
            // 1) Tap indices: for tap k = 0..kern-1, d_back = (kern - 1 - k) * dilation
            for (int64_t k = 0; k < kern; ++k) {
                const int64_t d_back = (kern - 1 - k) * dilation;
                for (int64_t t = 0; t < m; ++t) {
                    buf[pos++] = anc_row((int32_t) t, d_back);
                }
            }
        }
        // 2) Per-node snapshot tail indices: for node t = 0..m-1, oldest -> newest [anc(t, state_cols-1)..t]
        for (int64_t t = 0; t < m; ++t) {
            for (int64_t c = 0; c < state_cols; ++c) {
                buf[pos++] = anc_row((int32_t) t, state_cols - 1 - c);
            }
        }
        GGML_ASSERT(pos == buf.size());
        ggml_backend_tensor_set(tensor, buf.data(), 0, buf.size() * sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return tensor != nullptr && !buf.empty() && params.ubatch.n_tree_nodes == n_tree_nodes;
    }

    ggml_tensor *        tensor = nullptr;
    int64_t              kern = 0;
    int64_t              dilation = 1;
    int64_t              state_cols = 0;
    uint8_t              n_tree_nodes = 0;
    bool                 snaps_only = false;
    std::vector<int32_t> buf;
};

// Lightweight per-graph input that refreshes tree_parent op_params on all GGML_OP_GATED_DELTA_NET
// and GGML_OP_SSM_CONV nodes in a reused tree graph before backend execution.
class llm_graph_input_tree_op_params : public llm_graph_input_i {
public:
    explicit llm_graph_input_tree_op_params(uint8_t n_nodes_) : n_tree_nodes(n_nodes_) {}

    void add_gdn(ggml_tensor * op) {
        if (op != nullptr) {
            gdn_nodes.push_back(op);
        }
    }

    void add_ssm_conv(ggml_tensor * op) {
        if (op != nullptr) {
            ssm_conv_nodes.push_back(op);
        }
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (ubatch == nullptr || ubatch->n_tree_nodes != n_tree_nodes || n_tree_nodes == 0) {
            return;
        }
        for (ggml_tensor * op : ssm_conv_nodes) {
            ggml_ssm_conv_set_tree_parent(op, ubatch->tree_parent, (int32_t) n_tree_nodes);
        }
        for (ggml_tensor * op : gdn_nodes) {
            ggml_gated_delta_net_set_tree_parent(op, ubatch->tree_parent, (int32_t) n_tree_nodes);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tree_nodes == n_tree_nodes;
    }

    uint8_t                    n_tree_nodes = 0;
    std::vector<ggml_tensor *> gdn_nodes;
    std::vector<ggml_tensor *> ssm_conv_nodes;
};

} // namespace

// utility to get one slice from the third dimension
// input dim:  [x, y, c, b]
// output dim: [x, y, 1, b]
static ggml_tensor * get_slice_2d(ggml_context * ctx0, ggml_tensor * t, int64_t c) {
    return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, t->ne[3],
        t->nb[1], t->nb[2], t->nb[3], t->nb[2] * c);
}

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_chunking(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const bool kda = (g->ne[0] == S_k && g->ne[1] == H_k);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = ggml_scale(ctx0, q, scale);

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]
    g = ggml_permute(ctx0, g, 0, 2, 1, 3); // [g_0, n_tokens, H_v, n_seqs]
    b = ggml_permute(ctx0, b, 0, 2, 1, 3); // [  1, n_tokens, H_v, n_seqs]

    const int CS = kda ? 16 : 64; // chunk size

    const int pad = (CS - n_tokens % CS) % CS;
    const int n_chunks = (n_tokens + pad) / CS;

    q = ggml_pad(ctx0, q, 0, pad, 0, 0);
    k = ggml_pad(ctx0, k, 0, pad, 0, 0);
    v = ggml_pad(ctx0, v, 0, pad, 0, 0);
    g = ggml_pad(ctx0, g, 0, pad, 0, 0);
    b = ggml_pad(ctx0, b, 0, pad, 0, 0);

    ggml_tensor * v_b = ggml_mul(ctx0, v, b);
    ggml_tensor * k_b = ggml_mul(ctx0, k, b);

    cb(v_b, "v_b", il);
    cb(k_b, "k_b", il);

    q   = ggml_reshape_4d(ctx0, q,   S_k, CS, n_chunks, H_k * n_seqs);
    k   = ggml_reshape_4d(ctx0, k,   S_k, CS, n_chunks, H_k * n_seqs);
    k_b = ggml_reshape_4d(ctx0, k_b, S_k, CS, n_chunks, H_v * n_seqs);
    v   = ggml_reshape_4d(ctx0, v,   S_v, CS, n_chunks, H_v * n_seqs);
    v_b = ggml_reshape_4d(ctx0, v_b, S_v, CS, n_chunks, H_v * n_seqs);

    g = ggml_reshape_4d(ctx0, g, g->ne[0], CS, n_chunks, H_v * n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        CS, n_chunks, H_v * n_seqs);

    // [CS, g_0, n_chunks, H_v * n_seqs]
    // TODO: extend ggml_cumsum with axis parameter to avoid transpose
    ggml_tensor * g_cs = ggml_cumsum(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, g)));
    cb(g_cs, "g_cs", il);

    ggml_tensor * kb = nullptr;
    ggml_tensor * kq = nullptr;
    if (kda) {
        const int64_t CHB = n_chunks * H_k * n_seqs;

        ggml_tensor * g_cs_i = ggml_reshape_4d(ctx0, g_cs, CS, 1, S_k, CHB);  // [chunk_size, 1, S_k, CHB]
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB]

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB] -> [chunk_size, chunk_size, S_k, CHB]

        // decay_mask [chunk_size,chunk_size,S_k,CHB]
        ggml_tensor * decay_mask;
        decay_mask = ggml_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG);
        decay_mask = ggml_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // decay_mask [S_k,BT_j,BT_i,CHB] *Note* second and third chunk_sizes are switched
        decay_mask = ggml_cont_4d(ctx0, ggml_permute(ctx0, decay_mask, 2, 1, 0, 3), S_k, CS, CS, CHB);

        ggml_tensor * k_b_i = ggml_reshape_4d(ctx0, k_b, S_k, CS,  1, CHB);
        ggml_tensor * k_j   = ggml_reshape_4d(ctx0, k,   S_k,  1, CS, CHB);
        ggml_tensor * q_i   = ggml_reshape_4d(ctx0, q,   S_k, CS,  1, CHB);

        ggml_tensor * decay_k_b_i = ggml_mul(ctx0, decay_mask, k_b_i);
        ggml_tensor * decay_q_i   = ggml_mul(ctx0, decay_mask, q_i);

        // decay_k_b_i [S,BT,BT,CHB] @ k_j [S,1,BT,CHB] = Akk [BT,1,BT,CHB]
        kb = ggml_mul_mat(ctx0, decay_k_b_i, k_j);
        kq = ggml_mul_mat(ctx0, decay_q_i,   k_j);

        kb = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kb, CS, CS, n_chunks, H_v * n_seqs)));
        kq = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kq, CS, CS, n_chunks, H_v * n_seqs)));
    } else {
        ggml_tensor * g_cs_i = g_cs;
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, n_chunks, H_v * n_seqs);

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, n_chunks, H_v * n_seqs);

        // [CS, CS, n_chunks, H_v * n_seqs]
        ggml_tensor * decay_mask;
        decay_mask = ggml_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG);
        decay_mask = ggml_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kb = ggml_mul_mat(ctx0, k,  k_b);
        kb = ggml_mul    (ctx0, kb, decay_mask);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kq = ggml_mul_mat(ctx0, k, q);
        kq = ggml_mul(ctx0, kq, decay_mask);
    }

    kq = ggml_tri(ctx0, kq, GGML_TRI_TYPE_LOWER_DIAG);
    cb(kq, "kq", il);

    // [CS, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * attn;
    attn = ggml_tri(ctx0, kb, GGML_TRI_TYPE_LOWER);
    cb(attn, "attn", il);

    ggml_tensor * identity;
    identity = ggml_view_1d(ctx0, attn, CS, 0);
    identity = ggml_fill   (ctx0, identity, 1.0f);
    identity = ggml_diag   (ctx0, identity);

    ggml_tensor * lhs = ggml_add(ctx0, attn, identity);
    cb(lhs, "dnet_add_ch_lhs", il);

    attn = ggml_neg(ctx0, attn);
    cb(attn, "attn_pre_solve", il);

    ggml_tensor * lin_solve = ggml_solve_tri(ctx0, lhs, attn, true, true, false);
    attn = ggml_add(ctx0, lin_solve, identity);
    cb(attn, "dnet_add_ch_attn_solved", il); // [CS, CS, n_chunks, H_k * n_seqs]

    // [S_v, CS, n_chunks, H_v * n_seqs]
    v = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, v_b)), attn);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_exp = ggml_exp(ctx0, g_cs);

    k_b = ggml_cont(ctx0, ggml_transpose(ctx0, k_b));

    // [CS, S_k, n_chunks, H_k * n_seqs]
    ggml_tensor * kbg = ggml_mul(ctx0, k_b, g_exp);
    cb(kbg, "k_beta_g_exp", il);

    // [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * k_cd = ggml_mul_mat(ctx0, kbg, attn);
    cb(k_cd, "k_cumdecay", il);

    // [1, CS, n_chunks, H_k * n_seqs] KDA: [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * g_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, g_exp));
    ggml_tensor * q_g_exp = ggml_mul(ctx0, q, g_exp_t);

    // vectorized calculation of key_gdiff
    // improved from the chunked version:
    //   g_last = torch.clamp(g_cum[:, :, -1], max=50.0).exp().unsqueeze(-1).unsqueeze(-1)
    //   g_diff = torch.clamp(g_cum[:, :, -1:] - g_cum, max=50.0).exp()
    //   key_gdiff = key * g_diff.unsqueeze(-1)
    //   kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
    //   last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew

    // get last element in g_cumsum along CS dimension (ne0)
    // example: [[x, y, z, ..., last], ...] -> [[last], ...]
    // [1, 1, n_chunks, H_v * n_seqs] KDA: [1, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last = ggml_view_4d(ctx0, g_cs, 1, g_cs->ne[1], g_cs->ne[2], g_cs->ne[3],
            g_cs->nb[1],
            g_cs->nb[2],
            g_cs->nb[3],
            ggml_row_size(g_cs->type, g_cs->ne[0] - 1));
    cb(g_last, "g_last", il);

    // TODO: remove this cont when CUDA supports non-cont unary ops
    g_last = ggml_cont(ctx0, g_last);

    // [1, 1, n_chunks, H_v * n_seqs] KDA: [S_k, 1, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last_exp_t = ggml_transpose(ctx0, ggml_exp(ctx0, g_last));
    cb(g_last_exp_t, "g_last_exp_t", il);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_diff = ggml_neg(ctx0, ggml_sub(ctx0, g_cs, g_last));
    cb(g_diff, "g_diff", il);

    ggml_tensor * g_diff_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_exp(ctx0, g_diff)));

    // [S_k, CS, n_chunks, H_v * n_seqs]
    ggml_tensor * kg = ggml_mul(ctx0, k, g_diff_exp_t);
    cb(kg, "key_gdiff", il);

    // [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * kg_t = ggml_cont(ctx0, ggml_transpose(ctx0, kg));
    cb(kg_t, "key_gdiff_t", il);

    s = ggml_reshape_4d(ctx0, s, S_v, S_v, 1, H_v * n_seqs);
    cb(s, "dnet_add_ch_state", il);

    // [CS, S_v, n_chunks, H_v * n_seqs]
    ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, v));

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        ggml_tensor * ch_k_cd    = get_slice_2d(ctx0, k_cd,    chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_v_t     = get_slice_2d(ctx0, v_t,     chunk); // [ CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * ch_kq      = get_slice_2d(ctx0, kq,      chunk); // [ CS,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_q_g_exp = get_slice_2d(ctx0, q_g_exp, chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_kg_t    = get_slice_2d(ctx0, kg_t,    chunk); // [ CS, S_k, 1, H_v * n_seqs]

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_p = ggml_mul_mat(ctx0, ch_k_cd, s);
        cb(v_t_p, "v_prime", il);

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_new = ggml_sub(ctx0, ch_v_t, v_t_p);
        cb(v_t_new, "v_t_new", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * v_attn = ggml_mul_mat(ctx0, v_t_new, ch_kq);
        cb(v_attn, "v_attn", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * attn_inter = ggml_mul_mat(ctx0, s, ch_q_g_exp);
        cb(attn_inter, "attn_inter", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * o_ch = ggml_add(ctx0, attn_inter, v_attn);
        cb(o_ch, "dnet_add_ch_attn_out", il);

        v = ggml_set_inplace(ctx0, v, o_ch, v->nb[1], v->nb[2], v->nb[3], chunk * v->nb[2]);

        // kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
        // TODO: head broadcast might not work here - probably will need a transpose
        ggml_tensor * kgv = ggml_mul_mat(ctx0, ch_kg_t, v_t_new); // [S_k, S_v, 1, H_k * n_seqs]

        // last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew
        ggml_tensor * ch_g_last_exp_t = get_slice_2d(ctx0, g_last_exp_t, chunk);

        s = ggml_mul(ctx0, s, ch_g_last_exp_t);
        s = ggml_add(ctx0, s, kgv);
        cb(s, "dnet_add_ch_state", il);
    }

    // truncate padded tokens
    ggml_tensor * o = ggml_view_4d(ctx0, v,
            S_v, n_tokens, H_v, n_seqs,
            ggml_row_size(v->type, S_v),
            ggml_row_size(v->type, S_v * CS * n_chunks),
            ggml_row_size(v->type, S_v * CS * n_chunks * H_v), 0);
    o = ggml_permute  (ctx0, o, 0, 2, 1, 3); // [S_v, H_v, n_tokens, n_seqs]
    s = ggml_reshape_4d(ctx0, s, S_v, S_v, H_v, n_seqs);
    cb(s, "output_state", il);

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_autoregressive(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b, // beta
        ggml_tensor * s, // state
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(n_tokens == 1);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = ggml_scale(ctx0, q, scale);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    // GDA: [1,  1,  H_v, n_seqs]
    // KDA: [1, S_k, H_v, n_seqs]
    g = ggml_reshape_4d(ctx0, g, 1, g->ne[0], H_v, n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        1, H_v, n_seqs);

    // [S_v, S_v, H_v, n_seqs]
    g = ggml_exp(ctx0, g);
    s = ggml_mul(ctx0, s, g);

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * sk;
    sk = ggml_mul     (ctx0, s, k);
    sk = ggml_sum_rows(ctx0, sk);

    // [S_v, 1, H_v, n_seqs]
    ggml_tensor * d;
    d = ggml_sub(ctx0, v, ggml_transpose(ctx0, sk));
    d = ggml_mul(ctx0, d, b);

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * d_t;
    d_t = ggml_transpose(ctx0, d);

    // [S_v, S_v, H_v, n_seqs]
    ggml_tensor * kd;
    k  = ggml_repeat(ctx0, k, s);
    kd = ggml_mul   (ctx0, k, d_t);

    s = ggml_add(ctx0, s, kd);

    cb(s, "dnet_add_ar_state", il);

    ggml_tensor * s_q = ggml_mul     (ctx0, s, q);
    ggml_tensor * o   = ggml_sum_rows(ctx0, s_q);

    o = ggml_permute  (ctx0, o, 2, 0, 1, 3); // [S_v, H_v, n_tokens, n_seqs]

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_fused(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // K=1: output carries the final state only. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, /*K=*/1);
    if (n_tokens == 1) {
        cb(result, LLAMA_TENSOR_NAME_FGDN_AR, il);
    } else {
        cb(result, LLAMA_TENSOR_NAME_FGDN_CH, il);
    }

    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t n_seq_tokens = q->ne[2];

    if (n_seq_tokens == 1) {
        if (cparams.fused_gdn_ar) {
            return build_delta_net_fused(q, k, v, g, b, s, il);
        }
        return build_delta_net_autoregressive(q, k, v, g, b, s, il);
    }

    if (cparams.fused_gdn_ch) {
        return build_delta_net_fused(q, k, v, g, b, s, il);
    }

    return build_delta_net_chunking(q, k, v, g, b, s, il);
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il,
        std::vector<ggml_tensor *> * deferred_cpys) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head  = mctx_cur->get_head();
    const auto mem_size = mctx_cur->get_size();

    const int64_t n_seqs     = ubatch.n_seqs;
    const int64_t state_cols = conv_kernel_size - 1;
    ggml_tensor * x_raw      = qkv_mixed;

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, state_cols, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    const int64_t row_count = state_cols * conv_channels;
    const size_t  row_size  = ggml_row_size(conv_states_all->type, row_count);

    if (deferred_cpys != nullptr) {
        // Precondition: caller arch must have strict_snapshots enabled in llama_memory_recurrent
        // (writing only slot 0 on prefill graphs where n_tokens > K).
        const int64_t K         = (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_tokens  = conv_input->ne[0] - state_cols;
        const bool    snapshots = cparams.n_rs_seq > 0 && n_tokens <= K;
        const int64_t n_slots   = snapshots ? n_tokens : 1;

        if (!snapshots && n_tokens >= state_cols && n_tokens >= 16) {
            // Prefill fast path (matches qwen4exp): stage the last state_cols rows from
            // untransposed x_raw [channels, n_tokens] BEFORE ssm_conv can overwrite x in-place,
            // and defer copying into conv_states_all until AFTER ssm_conv has read the old conv state.
            // Leaves conv_input single-use so HTP fuses CONCAT + SSM_CONV + SILU in one pass.
            ggml_tensor * x_tail = ggml_view_3d(ctx0, x_raw,
                    conv_channels, state_cols, n_seqs,
                    x_raw->nb[1], x_raw->nb[2],
                    (size_t) (n_tokens - state_cols) * x_raw->nb[1]);
            ggml_tensor * tail = ggml_transpose(ctx0, x_tail);
            ggml_tensor * src  = ggml_cont(ctx0, tail);
            ggml_build_forward_expand(gf, src);

            ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                    row_count, n_seqs, conv_states_all->nb[1],
                    (size_t) kv_head * row_size);
            deferred_cpys->push_back(ggml_cpy(ctx0, src, dst));
            return conv_input;
        }

        const bool defer_snaps = snapshots && n_seqs == 1 &&
                                 state_cols == 3 && n_tokens >= 2 && n_tokens <= 15 && !q4rsdump::enabled();
        for (int64_t s_slot = 0; s_slot < n_slots; ++s_slot) {
            const int64_t s_idx = snapshots ? (n_tokens - s_slot) : n_tokens;

            ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                    state_cols, conv_channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));

            ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                    row_count, n_seqs, conv_states_all->nb[1],
                    ((size_t) s_slot * mem_size + kv_head) * row_size);

            if (defer_snaps) {
                ggml_tensor * src = ggml_cont(ctx0, tail);
                deferred_cpys->push_back(ggml_cpy(ctx0, src, dst));
            } else {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
            }
        }
        return conv_input;
    }

    if (cparams.n_rs_seq == 0) {
        const int64_t s_idx  = conv_input->ne[0] - conv_states->ne[0];
        const int64_t s_slot = 0;

        ggml_tensor * conv_state_last =
            ggml_view_3d(ctx0, conv_input,
                    conv_kernel_size - 1, conv_channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));
        cb(conv_state_last, "conv_state_last", il);

        ggml_tensor * conv_state_update =
            ggml_view_2d(ctx0, conv_states_all,
                    row_count, n_seqs, conv_states_all->nb[1],
                    (s_slot * mem_size + kv_head) * row_size);
        cb(conv_state_update, "conv_state_update", il);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_state_last, conv_state_update));
    } else {
        // [TAG_RECURRENT_ROLLBACK_SPLITS]
        // TODO: this logic incorrectly assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are
        //       inside the same ubatch. currently with `split_equal()` this is not correct

        const int64_t K = (int64_t) cparams.n_rs_seq + 1;

        for (int64_t t = 1; t <= K; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - conv_states->ne[0] - K + t);
            const int64_t s_slot = K - t;

            ggml_tensor * conv_state_last =
                ggml_view_3d(ctx0, conv_input,
                        conv_kernel_size - 1, conv_channels, n_seqs,
                        conv_input->nb[1], conv_input->nb[2],
                        ggml_row_size(conv_input->type, s_idx));

            ggml_tensor * conv_state_update =
                ggml_view_2d(ctx0,
                        conv_states_all, row_count, n_seqs,
                        conv_states_all->nb[1],
                        (s_slot * mem_size + kv_head) * row_size);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_state_last, conv_state_update));
        }
    }

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_conv_tree_and_snaps(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        ggml_tensor *        conv_kernel,
        int64_t              state_cols,
        int64_t              dilation,
        int64_t              channels,
        int                  il,
        std::vector<ggml_tensor *> * deferred_cpys,
        ggml_tensor *        pre_gathered_rows) {
    GGML_ASSERT(ubatch.n_tree_nodes > 0 && ubatch.n_seqs == 1 && ubatch.n_seq_tokens == ubatch.n_tree_nodes);
    GGML_ASSERT(dilation >= 1);

    const auto * mctx_cur = inp->mctx;
    const auto kv_head    = mctx_cur->get_head();
    const auto mem_size   = mctx_cur->get_size();
    const int64_t m       = (int64_t) ubatch.n_tree_nodes;
    const int64_t kern    = conv_kernel->ne[0];
    GGML_ASSERT(state_cols == (kern - 1) * dilation);

    const int64_t row_count = state_cols * channels;
    const size_t  row_size  = ggml_row_size(conv_states_all->type, row_count);

    ggml_tensor * rows = pre_gathered_rows != nullptr
        ? pre_gathered_rows
        : build_rs(inp, conv_states_all, row_count, 1);

    auto get_or_create_tree_op_params = [&]() -> llm_graph_input_tree_op_params * {
        if (tree_op_params_inp == nullptr) {
            auto ptr = std::make_unique<llm_graph_input_tree_op_params>(ubatch.n_tree_nodes);
            tree_op_params_inp = ptr.get();
            res->add_input(std::move(ptr));
        }
        return static_cast<llm_graph_input_tree_op_params *>(tree_op_params_inp);
    };

    auto get_or_create_idx_tensor = [&](bool snaps_only) -> ggml_tensor * {
        const uint64_t cache_key = ((uint64_t) kern << 16) | ((uint64_t) dilation << 1) | (snaps_only ? 1ULL : 0ULL);
        auto it = tree_conv_idx_cache.find(cache_key);
        if (it != tree_conv_idx_cache.end()) {
            return it->second;
        }
        const int64_t n_vals = snaps_only
            ? (m * state_cols)
            : (kern * m + m * state_cols);
        ggml_tensor * idx_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_vals);
        if (snaps_only) {
            ggml_set_name(idx_t, "conv_tree_snap_idx");
        }
        ggml_set_input(idx_t);
        res->add_input(std::make_unique<llm_graph_input_conv_tree_idx>(
            idx_t, kern, dilation, state_cols, ubatch.n_tree_nodes, snaps_only));
        tree_conv_idx_cache.emplace(cache_key, idx_t);
        return idx_t;
    };

    // Fast path for undilated depthwise tree conv (GDN layers: dilation == 1, kern == 4, state_cols == 3, 2 <= m <= 8):
    // Emit CONCAT(state[3,C], transpose(x)[m,C], dim=0) -> GGML_OP_SSM_CONV(tree_parent) -> deferred tree snapshots.
    // On Hexagon HTP, htp_fusion_try_fuse_conv_snap collapses CONCAT + SSM_CONV(+SiLU) + all m snapshots
    // into a single VTCM-resident HVX op (direct == 2, HTP_SSM_CONV_FLAG_TREE_VERIFY), matching linear speed.
    const bool use_ssm_conv_tree =
        dilation == 1 && kern == 4 && state_cols == 3 &&
        m >= 2 && m <= 8 &&
        x->type == GGML_TYPE_F32 && conv_kernel->type == GGML_TYPE_F32 && conv_states_all->type == GGML_TYPE_F32 &&
        !q4rsdump::enabled();

    if (use_ssm_conv_tree) {
        ggml_tensor * state   = ggml_reshape_3d(ctx0, rows, state_cols, channels, 1);
        ggml_tensor * x_3d    = ggml_reshape_3d(ctx0, x, channels, m, 1);
        ggml_tensor * x_trans = ggml_transpose(ctx0, x_3d); // [m, channels, 1]
        ggml_tensor * conv_input = ggml_concat(ctx0, state, x_trans, 0); // [3 + m, channels, 1]
        cb(conv_input, "conv_input", il);

        ggml_tensor * conv_out = ggml_ssm_conv(ctx0, conv_input, conv_kernel); // [channels, m, 1]
        ggml_ssm_conv_set_tree_parent(conv_out, ubatch.tree_parent, (int32_t) m);
        get_or_create_tree_op_params()->add_ssm_conv(conv_out);

        const int64_t K       = (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_slots = std::min<int64_t>(m, K);
        if (n_slots > 0) {
            ggml_tensor * snap_idx   = get_or_create_idx_tensor(/*snaps_only=*/ true);
            ggml_tensor * tokens_all = ggml_cont(ctx0, ggml_transpose(ctx0, conv_input)); // [channels, 3 + m, 1]
            for (int64_t t = 0; t < n_slots; ++t) {
                ggml_tensor * sidx_t    = ggml_view_1d(ctx0, snap_idx, state_cols,
                        (size_t) (t * state_cols) * sizeof(int32_t));
                ggml_tensor * snap_rows = ggml_get_rows(ctx0, tokens_all, sidx_t); // [channels, 3, 1]
                ggml_tensor * snap_t    = ggml_cont(ctx0, ggml_transpose(ctx0, snap_rows)); // [3, channels, 1]
                snap_t = ggml_reshape_2d(ctx0, snap_t, row_count, 1);

                ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all, row_count, 1,
                        conv_states_all->nb[1],
                        ((size_t) t * mem_size + kv_head) * row_size);
                ggml_tensor * cpy = ggml_cpy(ctx0, snap_t, dst);
                if (deferred_cpys != nullptr) {
                    deferred_cpys->push_back(cpy);
                } else {
                    ggml_build_forward_expand(gf, cpy);
                }
            }
        }

        return conv_out;
    }

    // General path (PLE dilated Conv1D, kern != 4, m == 1, or non-F32 kernel).
    // Build tokens_all: [channels, state_cols + m], where rows 0..state_cols-1 are the
    // pre-anchor conv history (oldest -> newest) and rows state_cols..state_cols+m-1 are tree nodes 0..m-1.
    ggml_tensor * x_2d = ggml_reshape_2d(ctx0, x, channels, m);
    ggml_tensor * tokens_all = x_2d;
    if (state_cols > 0) {
        ggml_tensor * state = ggml_reshape_2d(ctx0, rows, state_cols, channels);
        ggml_tensor * state_t = ggml_cont(ctx0, ggml_transpose(ctx0, state)); // [channels, state_cols]
        tokens_all = ggml_concat(ctx0, state_t, x_2d, 1); // [channels, state_cols + m]
    }
    cb(tokens_all, "conv_tree_tokens_all", il);

    // Reuse one shared dynamic I32 index table per (kern, dilation) across all layers in the graph.
    ggml_tensor * idx_tensor = get_or_create_idx_tensor(/*snaps_only=*/ false);

    // Depthwise causal tree conv: out[c, t] = sum_{k=0..kern-1} W[k, c] * tokens_all[c, anc(t, (kern-1-k)*dil)]
    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        ggml_tensor * idx_k = ggml_view_1d(ctx0, idx_tensor, m, (size_t) (k * m) * sizeof(int32_t));
        ggml_tensor * gathered = ggml_get_rows(ctx0, tokens_all, idx_k); // [channels, m]

        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, conv_kernel, 1, channels,
                        conv_kernel->nb[1], (size_t) k * conv_kernel->nb[0]));
        wk = ggml_reshape_1d(ctx0, wk, channels);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, gathered, wk);
        conv_out = conv_out != nullptr ? ggml_add(ctx0, conv_out, term) : term;
    }
    conv_out = ggml_reshape_3d(ctx0, conv_out, channels, m, 1);

    // Write per-node conv state snapshots into planes 0..min(m, K)-1 (plane t = node t's tail).
    if (state_cols > 0) {
        const int64_t K = (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_slots = std::min<int64_t>(m, K);
        for (int64_t t = 0; t < n_slots; ++t) {
            ggml_tensor * sidx_t = ggml_view_1d(ctx0, idx_tensor, state_cols,
                    (size_t) (kern * m + t * state_cols) * sizeof(int32_t));
            ggml_tensor * snap_rows = ggml_get_rows(ctx0, tokens_all, sidx_t); // [channels, state_cols]
            ggml_tensor * snap_t = ggml_cont(ctx0, ggml_transpose(ctx0, snap_rows)); // [state_cols, channels]
            snap_t = ggml_reshape_2d(ctx0, snap_t, row_count, 1);

            ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all, row_count, 1,
                    conv_states_all->nb[1],
                    ((size_t) t * mem_size + kv_head) * row_size);
            ggml_tensor * cpy = ggml_cpy(ctx0, snap_t, dst);
            if (deferred_cpys != nullptr) {
                deferred_cpys->push_back(cpy);
            } else {
                ggml_build_forward_expand(gf, cpy);
            }
        }
    }

    return conv_out;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il,
        ggml_tensor *        k_raw) {
    const auto * mctx_cur   = inp->mctx;
    const auto   kv_head    = mctx_cur->get_head();
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    const bool keep = cparams.n_rs_seq > 0;
    const bool tree_verify = ubatch.n_tree_nodes > 0 && n_seqs == 1 && n_seq_tokens == (int64_t) ubatch.n_tree_nodes;
    GGML_ASSERT(!tree_verify || (keep && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1));

    // Single-slot deferred-commit GDN:
    // - Prefill (n_seq_tokens > K) and single-token decode (n_seq_tokens == 1): run exact K=1
    //   and write new_state directly into single-row ssm_states_all (fused by fuse_gdn_cpy).
    // - Multi-token verify (2 <= n_seq_tokens <= K): run exact K=1 WITHOUT overwriting
    //   ssm_states_all (preserving exact FP32 S_pre in-place), and record tiny (k_raw, v, g, b)
    //   replay tapes (~4.3 MiB across 30 layers) for exact FP32 commit once accepted length is known.
    if (mctx_cur->is_deferred_gdn_commit()) {
        GGML_ASSERT(!tree_verify);
        const int64_t K = (int64_t) cparams.n_rs_seq + 1;
        auto attn_out = build_delta_net(q, k, v, g, b, s, il);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        const bool defer_write = keep && n_seqs == 1 && n_seq_tokens >= 2 && n_seq_tokens <= K;
        if (!defer_write) {
            ggml_build_forward_expand(gf,
                    ggml_cpy(ctx0, new_state,
                        ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                            kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
        } else {
            ggml_tensor * tk = mctx_cur->get_s_tape_k_l(il);
            ggml_tensor * tv = mctx_cur->get_s_tape_v_l(il);
            ggml_tensor * tg = mctx_cur->get_s_tape_g_l(il);
            ggml_tensor * tb = mctx_cur->get_s_tape_b_l(il);
            GGML_ASSERT(tk != nullptr && tv != nullptr && tg != nullptr && tb != nullptr);
            ggml_tensor * k_src = k_raw != nullptr ? k_raw : k;
            // Ensure GDN consumes L2_NORM(q, k) and GDN_GATE_BETA(g, b) before tape copies
            // so all HTP fusions (fuse_l2_gdn, fuse_gdn_gate_beta) stay 100% intact.
            ggml_build_forward_expand(gf, output);

            ggml_tensor * copy_k_src = k_src;
            ggml_tensor * copy_k_dst = ggml_view_4d(ctx0, tk, tk->ne[0], tk->ne[1], n_seq_tokens, 1,
                    tk->nb[1], tk->nb[2], tk->nb[3], 0);
            if (k_src->nb[0] == ggml_element_size(k_src) &&
                k_src->nb[1] == (size_t) k_src->ne[0] * ggml_element_size(k_src)) {
                const int64_t row_k = tk->ne[0] * tk->ne[1];
                copy_k_src = ggml_view_2d(ctx0, k_src, row_k, n_seq_tokens, k_src->nb[2], 0);
                copy_k_dst = ggml_view_2d(ctx0, tk,    row_k, n_seq_tokens, tk->nb[2],    0);
            }

            ggml_tensor * copy_v_src = v;
            ggml_tensor * copy_v_dst = ggml_view_4d(ctx0, tv, tv->ne[0], tv->ne[1], n_seq_tokens, 1,
                    tv->nb[1], tv->nb[2], tv->nb[3], 0);
            if (v->nb[0] == ggml_element_size(v) &&
                v->nb[1] == (size_t) v->ne[0] * ggml_element_size(v)) {
                const int64_t row_v = tv->ne[0] * tv->ne[1];
                copy_v_src = ggml_view_2d(ctx0, v,  row_v, n_seq_tokens, v->nb[2],  0);
                copy_v_dst = ggml_view_2d(ctx0, tv, row_v, n_seq_tokens, tv->nb[2], 0);
            }

            ggml_tensor * dst_g = ggml_view_4d(ctx0, tg, tg->ne[0], tg->ne[1], n_seq_tokens, 1,
                    tg->nb[1], tg->nb[2], tg->nb[3], 0);
            ggml_tensor * dst_b = ggml_view_4d(ctx0, tb, tb->ne[0], tb->ne[1], n_seq_tokens, 1,
                    tb->nb[1], tb->nb[2], tb->nb[3], 0);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, copy_k_src, copy_k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, copy_v_src, copy_v_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, g,          dst_g));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, b,          dst_b));
        }
        return output;
    }
    // QWEN4EXP keeps the *main* recurrent op on the exact K=1 path used by
    // RS=0 and computes the rollback snapshots on a separate side op.  The
    // K=1 op is the fused/HMX path that the prefill and the verifier already
    // use without rollback; the side op only feeds the snapshot planes, so the
    // logits and the current state do not depend on its kernel choice.
    // Other recurrent archs (QWEN35/QWEN35MOE/QWEN3NEXT) keep the existing
    // combined K>1 op unchanged.
    const int fused_rs_verify = q4_fused_rs_verify;
    const bool q4_fused_verify = arch == LLM_ARCH_QWEN4EXP && keep && !tree_verify &&
        n_seq_tokens > 1 && n_seq_tokens <= 9 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1 &&
        (fused_rs_verify == 1 || (fused_rs_verify == 2 && mem_size == 1 && n_seqs == 1));
    const bool q4_side_snapshots = keep && !tree_verify && arch == LLM_ARCH_QWEN4EXP && !q4_fused_verify;
    const int64_t K = (int64_t) cparams.n_rs_seq + 1;
    ggml_tensor * ssm_snaps_all = mctx_cur->get_s_snap_l(il);
    GGML_ASSERT(ssm_snaps_all == nullptr || (cparams.fused_gdn_ar && cparams.fused_gdn_ch && n_seqs == 1));

    // When FP16 rollback snapshots are enabled, ssm_states_all has only 1 row (slot 0, FP32)
    // and rollback planes 1..n_rs_seq live in FP16 ssm_snaps_all. Wire gdn->src[5..7] directly
    // during graph build so:
    //   1. gallocr keeps inp->s_copy_main (and its HTP input_cpy) live through gdn on ALL layers
    //      including the last GDN layer, and
    //   2. the build_rs GET_ROWS node is never executed (preventing OOB on 1-row ssm_states_all).
    auto wire_direct_fp16_snap = [&](ggml_tensor * gdn_node) {
        if (ssm_snaps_all == nullptr || n_seqs != 1 || gdn_node == nullptr ||
            gdn_node->op != GGML_OP_GATED_DELTA_NET || inp == nullptr || inp->s_copy_main == nullptr) {
            return;
        }
        ggml_tensor * gr = nullptr;
        if (s != nullptr) {
            if (s->op == GGML_OP_GET_ROWS) {
                gr = s;
            } else if (s->op == GGML_OP_RESHAPE && s->view_src != nullptr &&
                       s->view_offs == 0 && s->view_src->op == GGML_OP_GET_ROWS) {
                gr = s->view_src;
            }
        }
        if (gr != nullptr && gr->src[0] != nullptr && gr->src[1] == inp->s_copy_main &&
            (gr->src[0] == ssm_states_all || gr->src[0]->view_src == ssm_states_all)) {
            gdn_node->src[5] = ssm_states_all;
            gdn_node->src[6] = inp->s_copy_main;
            gdn_node->src[7] = ssm_snaps_all;
            gr->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        } else {
            gdn_node->src[7] = ssm_snaps_all;
        }
    };

    if (!keep || q4_side_snapshots) {
        auto attn_out = build_delta_net(q, k, v, g, b, s, il);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        if (output != nullptr && output->op == GGML_OP_VIEW && output->view_src != nullptr) {
            wire_direct_fp16_snap(output->view_src);
        }

        // slot 0 is the current state and is written only by the K=1 op
        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

        if (q4_side_snapshots && n_seq_tokens > 1 && n_seq_tokens <= K) {
            if (mem_size == 1 && n_seqs == 1) {
                const size_t bytes = hparams.n_embd_s() * ggml_element_size(ssm_states_all);
                for (int64_t plane = 0; plane < n_seq_tokens; ++plane) {
                    q4gdnstate::add(ssm_states_all, (size_t)(kv_head + plane * mem_size) * bytes,
                            bytes, il, (int32_t)plane);
                }
            }
            // Side K>1 op: slot s is the state after (T - s) tokens.  Only the
            // historical slots 1..T-1 are copied; slot 0 stays owned by the
            // K=1 op.  A graph with T > K (prefill) writes no snapshots and
            // memory marks the slot as non-rollbackable.
            const int64_t D                     = S_v * S_v * H_v;
            const int64_t n_snap                = n_seq_tokens;
            const int64_t attn_score_elems      = S_v * H_v * n_seq_tokens * n_seqs;
            const int64_t state_size_per_snap   = S_v * S_v * H_v * n_seqs;

            ggml_tensor * gdn_snap = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, n_snap);
            cb(gdn_snap, "gdn_snapshots", il);

            const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);
            const size_t src_row  = ggml_row_size(gdn_snap->type, D);

            // Copy one plane at a time.  A single 3D cpy makes the backend
            // reinterpret an outer stride (mem_size * row_size) that is not a
            // multiple of the inner row; the HTP copy path then reshapes or
            // transposes the view, and the last (oldest) plane was observed
            // stale on device.  Each plane here is a plain contiguous 2D view
            // [D, n_seqs] on both sides, so the copy has no outer stride to
            // interpret.  Slot 0 is still written by the K=1 main op above.
            for (int64_t s = 1; s < n_snap; ++s) {
                ggml_tensor * src_plane = ggml_view_2d(ctx0, gdn_snap,
                    D, n_seqs,
                    src_row,
                    ggml_row_size(gdn_snap->type, attn_score_elems + s * state_size_per_snap));

                ggml_tensor * dst_plane = ggml_view_2d(ctx0, ssm_states_all,
                    D, n_seqs,
                    ssm_states_all->nb[1],
                    (size_t) (kv_head + s * mem_size) * row_size);

                ggml_tensor * cpy = ggml_cpy(ctx0, src_plane, dst_plane);
                ggml_build_forward_expand(gf, cpy);

                q4rsdump::add_plane("ssm", dst_plane, src_plane, il, (int32_t) s, D * n_seqs, s);
            }
        }

        return output;
    }

    const int64_t D = S_v * S_v * H_v;

    // For strict-snapshot archs (QWEN35 / QWEN35MOE), prefill graphs (T > K) keep only slot 0
    // (K_eff = 1), unlocking HMX chunked GDN prefill and skipping K-1 unused snapshots.
    const int64_t K_eff = (!tree_verify && (arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN35) && n_seq_tokens > K) ? 1 : K;

    // state s is 4D [S_v, S_v, H_v, n_seqs]; K_eff snapshot slots are written into the output.
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K_eff);
    if (tree_verify) {
        ggml_gated_delta_net_set_tree_parent(gdn_out, ubatch.tree_parent, (int32_t) ubatch.n_tree_nodes);
        if (tree_op_params_inp == nullptr) {
            auto ptr = std::make_unique<llm_graph_input_tree_op_params>(ubatch.n_tree_nodes);
            tree_op_params_inp = ptr.get();
            res->add_input(std::move(ptr));
        }
        static_cast<llm_graph_input_tree_op_params *>(tree_op_params_inp)->add_gdn(gdn_out);
    }
    wire_direct_fp16_snap(gdn_out);
    if (n_seq_tokens > 1) {
        cb(gdn_out, LLAMA_TENSOR_NAME_FGDN_CH, il);
    } else {
        cb(gdn_out, LLAMA_TENSOR_NAME_FGDN_AR, il);
    }

    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // op writes the last min(n_seq_tokens, K_eff) snapshots; trailing slots are left unwritten
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K_eff);

    // Mode 1 keeps explicit plane copies. Mode 2 only permits a physically
    // contiguous single-cell/single-sequence cache, so the existing GDN+CPY
    // backend fusion can write all states directly as it does for Qwen3.5.
    if (q4_fused_verify && mem_size == 1 && n_seqs == 1) {
        if (ssm_snaps_all != nullptr) {
            q4gdnstate::add(ssm_states_all, (size_t) kv_head * row_size, row_size, il, 0);
        } else {
            for (int64_t plane = 0; plane < n_written; ++plane) {
                q4gdnstate::add(ssm_states_all, (size_t)(kv_head + plane * mem_size) * row_size,
                        row_size, il, (int32_t)plane);
            }
        }
    }
    if (q4_fused_verify && fused_rs_verify == 1) {
        for (int64_t plane = 0; plane < n_written; ++plane) {
            ggml_tensor * src_plane = ggml_view_2d(ctx0, gdn_out, D, n_seqs,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, attn_score_elems + plane * state_size_per_snap));
            ggml_tensor * dst_plane = ggml_view_2d(ctx0, ssm_states_all, D, n_seqs,
                ssm_states_all->nb[1], (size_t) (kv_head + plane * mem_size) * row_size);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src_plane, dst_plane));
        }
        return output;
    }

    if (ssm_snaps_all != nullptr) {
        // Split FP32 live slot 0 + FP16 rollback snapshot planes 1..n_written-1.
        // Slot 0 remains 100% FP32 in ssm_states_all; HTP fuses both CPYs into GDN.
        ggml_tensor * src0 = ggml_view_2d(ctx0, gdn_out,
            D, n_seqs,
            ggml_row_size(gdn_out->type, D),
            ggml_row_size(gdn_out->type, attn_score_elems));

        ggml_tensor * dst0 = ggml_view_2d(ctx0, ssm_states_all,
            D, n_seqs,
            ssm_states_all->nb[1],
            (size_t) kv_head * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src0, dst0));

        if (n_written > 1) {
            const size_t snap_row_size = hparams.n_embd_s() * ggml_element_size(ssm_snaps_all);
            // View as [S_v, S_v * H_v, n_written - 1] (row width S_v instead of D) so the unfused
            // F32->F16 CPY passes htp_kparams_solve_cpy VTCM layout (1.5 MiB <= 8 MiB) during
            // ggml_backend_sched op assignment before fuse_gdn_cpy() folds it into GDN.
            ggml_tensor * src_snaps = ggml_view_3d(ctx0, gdn_out,
                S_v, S_v * H_v, n_written - 1,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, state_size_per_snap),
                ggml_row_size(gdn_out->type, attn_score_elems + state_size_per_snap));

            ggml_tensor * dst_snaps = ggml_view_3d(ctx0, ssm_snaps_all,
                S_v, S_v * H_v, n_written - 1,
                ggml_row_size(ssm_snaps_all->type, S_v),
                (size_t) mem_size * snap_row_size,
                (size_t) kv_head * snap_row_size);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src_snaps, dst_snaps));
        }

        return output;
    }

    // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
    ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
        D, n_seqs, n_written,
        ggml_row_size(gdn_out->type, D),
        ggml_row_size(gdn_out->type, state_size_per_snap),
        ggml_row_size(gdn_out->type, attn_score_elems));

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
        D, n_seqs, n_written,
        ssm_states_all->nb[1],
        (size_t) mem_size * row_size,
        (size_t) kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

    return output;
}
