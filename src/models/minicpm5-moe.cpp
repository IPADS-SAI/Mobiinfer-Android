#include "models.h"
#include "../llama-residual-proj.h"
#include "llama-moe-slot.h"

#include <cmath>
#include <stdexcept>
#include <vector>

void llama_model_minicpm5_moe::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
        throw std::runtime_error("MiniCPM5 MoE requires equal key and value head sizes");
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    if (hparams.n_layer_dense_lead > hparams.n_layer) {
        throw std::runtime_error("MiniCPM5 MoE leading_dense_block_count exceeds block_count");
    }

    // Routed expert FFN size may be a single value or one value per layer.
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer);
    hparams.n_ff_exp = hparams.n_ff_exp_arr[0];
    if (hparams.n_ff_exp == 0 && hparams.n_layer_dense_lead < hparams.n_layer) {
        hparams.n_ff_exp = hparams.n_ff_exp_arr[hparams.n_layer_dense_lead];
    }

    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);

    // Reference routing is sigmoid + renormalized top-k + fixed scale.
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    // Reference casts router inputs and weights to F32 before matmul.
    hparams.expert_router_f32 = true;

    hparams.n_ff_shexp = hparams.n_ff_exp * hparams.n_expert_shared;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_minicpm5_moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int n_dense = (int) hparams.n_layer_dense_lead;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // Attention projections
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // Gated attention projection
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (i < n_dense) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        } else {
            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0 for minicpm5_moe");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0 for minicpm5_moe");
            }

            const int64_t n_ff_exp_layer = hparams.n_ff_exp_arr[i] > 0
                ? (int64_t) hparams.n_ff_exp_arr[i]
                : (int64_t) hparams.n_ff_exp;
            const int64_t n_ff_shexp_layer = n_ff_exp_layer * (int64_t) hparams.n_expert_shared;

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert},         TENSOR_NOT_REQUIRED);

            // Optional trained prefetch-routing heads for lookahead prefetch.
            layer.ffn_gate_inp_pred = create_tensor(
                tn(LLM_TENSOR_FFN_GATE_INP_PRED, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);
            layer.ffn_gate_inp_pred_prev = create_tensor(
                tn(LLM_TENSOR_FFN_GATE_INP_PRED_PREV, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);

            if (n_ff_shexp_layer > 0) {
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp_layer}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp_layer, n_embd}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp_layer}, 0);
            }
        }
    }

    // Routed experts share the unified MoE loader (split or fused gate_up per MoEModelSpec),
    // starting at `n_dense` after the leading dense block(s).
    if (n_dense < n_layer) {
        load_routed_expert_tensors(ml, n_layer, n_layer, 0, n_dense);
    }
}

std::unique_ptr<llm_graph_context> llama_model_minicpm5_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

namespace {

// Picks the 2-bank predictor state bank for this ubatch (read previous bank, write other bank)
// so no row is both read and written within the same graph.
class minicpm5_moe_pred_state_input : public llm_graph_input_i {
public:
    minicpm5_moe_pred_state_input(uint64_t & step, int n_layer) : step(step), n_layer(n_layer) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        const int64_t wr_bank = (int64_t) (step & 1);
        const int64_t rd_bank = 1 - wr_bank;
        std::vector<int32_t> rd((size_t) n_layer);
        std::vector<int64_t> wr((size_t) n_layer);
        for (int il = 0; il < n_layer; ++il) {
            rd[(size_t) il] = (int32_t) (rd_bank * n_layer + il);
            wr[(size_t) il] = wr_bank * n_layer + il;
        }
        if (rd_rows && rd_rows->buffer) {
            ggml_backend_tensor_set(rd_rows, rd.data(), 0, rd.size() * sizeof(int32_t));
        }
        if (wr_rows && wr_rows->buffer) {
            ggml_backend_tensor_set(wr_rows, wr.data(), 0, wr.size() * sizeof(int64_t));
        }
        step++;
    }

    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params);
        return true;
    }

    ggml_tensor * rd_rows = nullptr;
    ggml_tensor * wr_rows = nullptr;

private:
    uint64_t & step;
    const int n_layer;
};

} // namespace

llama_model_minicpm5_moe::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Detect optional trained prefetch-routing weights carried by the GGUF.
    const bool lookahead = moe_slots && moe_slots->lookahead_prefetch_enabled();
    bool has_trained_pred = false;
    ggml_backend_buffer_type_t pred_prev_buft = nullptr;
    if (lookahead) {
        for (int il = (int) hparams.n_layer_dense_lead; il < n_layer; ++il) {
            if (model.layers[il].ffn_gate_inp_pred != nullptr) {
                has_trained_pred = true;
            }
            if (!pred_prev_buft && model.layers[il].ffn_gate_inp_pred_prev != nullptr &&
                model.layers[il].ffn_gate_inp_pred_prev->buffer != nullptr) {
                pred_prev_buft = ggml_backend_buffer_get_type(model.layers[il].ffn_gate_inp_pred_prev->buffer);
            }
        }
    }

    ggml_tensor * prev_state   = nullptr;
    ggml_tensor * prev_rd_rows = nullptr;
    ggml_tensor * prev_wr_rows = nullptr;
    if (lookahead && has_trained_pred && pred_prev_buft && !cparams.warmup) {
        prev_state = moe_slots->predictor_state(n_embd, 2 * n_layer, pred_prev_buft);
        if (prev_state) {
            auto inp = std::make_unique<minicpm5_moe_pred_state_input>(moe_slots->predictor_step(), n_layer);
            inp->rd_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_layer);
            inp->wr_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_layer);
            ggml_set_input(inp->rd_rows);
            ggml_set_input(inp->wr_rows);
            prev_rd_rows = inp->rd_rows;
            prev_wr_rows = inp->wr_rows;
            res->add_input(std::move(inp));
        }
    }

    auto build_trained_prediction = [&](ggml_tensor * x, int target) -> ggml_tensor * {
        const auto & tgt = model.layers[target];
        const int pf_depth = std::min<int>(moe_slots->lookahead_prefetch_depth(), (int) n_expert);
        if (pf_depth <= 0 || !tgt.ffn_gate_inp_pred) {
            return nullptr;
        }
        ggml_tensor * logits = ggml_mul_mat(ctx0, tgt.ffn_gate_inp_pred, x);
        if (prev_state && tgt.ffn_gate_inp_pred_prev) {
            ggml_tensor * xprev = ggml_get_rows(ctx0, prev_state,
                ggml_view_1d(ctx0, prev_rd_rows, 1, (size_t) target * prev_rd_rows->nb[0]));
            logits = ggml_add(ctx0, logits, ggml_mul_mat(ctx0, tgt.ffn_gate_inp_pred_prev, xprev));
        }
        ggml_tensor * scores = nullptr;
        switch ((llama_expert_gating_func_type) hparams.expert_gating_func) {
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
                scores = ggml_soft_max(ctx0, logits);
                break;
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
                scores = logits;
                break;
            default:
                scores = ggml_sigmoid(ctx0, logits);
                break;
        }
        if (tgt.ffn_exp_probs_b) {
            scores = ggml_add(ctx0, scores, tgt.ffn_exp_probs_b);
        }
        return ggml_cont(ctx0, ggml_argsort_top_k(ctx0, scores, pf_depth));
    };

    const uint32_t tail_cap = params.embeddings_layer_inp_tail_rows;
    for (int il = 0; il < n_layer; ++il) {
        if (!params.embeddings_layer_inp_skip &&
            (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            ggml_tensor * cap = inpL;
            if (tail_cap > 0 && n_tokens > (int64_t) tail_cap && inpL->ne[0] == n_embd && inpL->ne[1] == n_tokens) {
                const size_t row0 = (size_t) (n_tokens - (int64_t) tail_cap);
                cap = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, (int64_t) tail_cap, inpL->nb[1], row0 * inpL->nb[1]));
            }
            res->t_layer_inp[il] = cap;
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention with gated output before o_proj
        {
            ggml_tensor * attn_inp = cur;

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp, model.layers[il].wqkv_gate_s);
            cb(gate, "attn_gate_proj", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);

            cur = build_attn(inp_attn,
                    nullptr, nullptr, nullptr, // wo is applied after gating
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            // Attention gating: attn_out * sigmoid(gate) before o_proj
            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_out_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
            if (params.residual_proj && params.residual_proj_scale != 0.0f) {
                cur = params.residual_proj->apply_attn(ctx0, cur, il, params.residual_proj_scale);
            }
            cb(cur, "attn_o_proj", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (prev_state && model.layers[il].ffn_gate_inp_pred_prev && cur->ne[1] > 0) {
            ggml_tensor * last = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (cur->ne[1] - 1) * cur->nb[1]);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, prev_state, last,
                ggml_view_1d(ctx0, prev_wr_rows, 1, (size_t) il * prev_wr_rows->nb[0])));
        }

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            ggml_tensor * router_logits = nullptr;
            const bool cur_layer_dsp_fastpath = moe_slots &&
                (moe_slots->layer_full_resident_identity(il) ||
                 moe_slots->layer_dsp_slot_table(il, (int) ubatch.n_tokens) != nullptr ||
                 (cur->ne[1] == (int64_t) ubatch.n_tokens &&
                  moe_slots->layer_dsp_stage2_eligible(il, (int) ubatch.n_tokens)));
            const bool use_trained = lookahead && has_trained_pred && !cur_layer_dsp_fastpath &&
                ubatch.n_tokens <= (uint32_t) moe_slots->lookahead_prefetch_max_rows() &&
                il + 1 < n_layer && model.layers[il + 1].ffn_gate_inp_pred != nullptr;
            if (use_trained) {
                ggml_tensor * prediction = build_trained_prediction(cur, il + 1);
                if (prediction) {
                    ggml_build_forward_expand(gf, prediction);
                }
                moe_slots->set_lookahead_pred(prediction);
            } else {
                router_logits = build_expert_lookahead(model, cur, il, n_layer, model.layers[il].ffn_gate_inp);
            }

            const bool use_dec_window = use_moe_decode_window(cur);
            const auto views = moe_routed_views(model, il, use_dec_window);

            ggml_tensor * moe_out = build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
                    views.up,
                    views.gate,
                    views.down,
                    model.layers[il].ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    router_logits,
                    views.gate_up);
            cb(moe_out, "ffn_moe_out", il);

            if (model.layers[il].ffn_gate_shexp) {
                ggml_tensor * ffn_shexp = build_ffn(cur,
                        model.layers[il].ffn_up_shexp,   NULL, NULL,
                        model.layers[il].ffn_gate_shexp, NULL, NULL,
                        model.layers[il].ffn_down_shexp, NULL, NULL,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(ffn_shexp, "ffn_shexp", il);

                moe_out = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(moe_out, "ffn_out", il);
            }

            cur = moe_out;
        }

        if (params.residual_proj && params.residual_proj_scale != 0.0f) {
            cur = params.residual_proj->apply_ffn(ctx0, cur, il, params.residual_proj_scale);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
