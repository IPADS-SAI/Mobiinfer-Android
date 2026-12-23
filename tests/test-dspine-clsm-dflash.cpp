// Host C++ unit & parity tests for CLSM-DFlash (DSpine2 zero-bridge/zero-tail
// 3L/4L/5L runtime + shortlist lm_head + rank-R Markov Selector greedy walk).
//
// Verifies:
//   1. Synthetic 5L, 4L, and 3L CLSM-DFlash GGUFs with dspine.bridge.hops=0,
//      dspine.tail.steps=0, dspine_shortlist.ids, and selector codebooks
//      (F32, Q8_0, Q4_0) load cleanly without any Bridge or Tail tensors.
//   2. llama_dspine_warmup() takes the zero-ION host-embedding fast-path
//      (t_tok_embd_dev == nullptr, t_lm_core == nullptr).
//   3. Unary Pass-1 shortlist argmax (no_selector = true) matches exact
//      shortlist_ids[argmax(p1_logits)] 7/7 across 5L, 4L, and 3L.
//   4. Host Markov Selector greedy walk (no_selector = false) matches exact
//      analytical reference 7/7 for F32, Q8_0, and Q4_0 selector codebooks
//      (both QSA_FA=0 and QSA_FA=2), and strictly overrides unary argmax when
//      pairwise transition scores dominate.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "speculative-adaptive.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

static std::string make_tmp_path(const std::string & tag) {
    return "/tmp/test_clsm_dflash_" + std::to_string((long) getpid()) + "_" + tag + ".gguf";
}

struct gguf_builder {
    gguf_context * ctx = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params p = { 64 * 1024 * 1024, nullptr, /*no_alloc=*/ true };
        gctx = ggml_init(p);
    }
    ~gguf_builder() {
        if (ctx)  gguf_free(ctx);
        if (gctx) ggml_free(gctx);
    }

    ggml_tensor * add_f32(const char * name, std::initializer_list<int64_t> ne, const std::vector<float> & vals) {
        int64_t dims[4] = { 1, 1, 1, 1 };
        int nd = 0;
        for (int64_t d : ne) dims[nd++] = d;
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, nd, dims);
        ggml_set_name(t, name);
        CHECK((int64_t) vals.size() == ggml_nelements(t));
        storage.emplace_back(ggml_nbytes(t));
        std::memcpy(storage.back().data(), vals.data(), ggml_nbytes(t));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
        return t;
    }

    ggml_tensor * add_i32(const char * name, std::initializer_list<int64_t> ne, const std::vector<int32_t> & vals) {
        int64_t dims[4] = { 1, 1, 1, 1 };
        int nd = 0;
        for (int64_t d : ne) dims[nd++] = d;
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_I32, nd, dims);
        ggml_set_name(t, name);
        CHECK((int64_t) vals.size() == ggml_nelements(t));
        storage.emplace_back(ggml_nbytes(t));
        std::memcpy(storage.back().data(), vals.data(), ggml_nbytes(t));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
        return t;
    }

    ggml_tensor * add_quant_2d(const char * name, int64_t ne0, int64_t ne1, ggml_type qtype, const std::vector<float> & vals) {
        CHECK((int64_t) vals.size() == ne0 * ne1);
        ggml_tensor * t = ggml_new_tensor_2d(gctx, qtype, ne0, ne1);
        ggml_set_name(t, name);
        const size_t nbytes = ggml_nbytes(t);
        storage.emplace_back(nbytes);
        if (qtype == GGML_TYPE_F32) {
            std::memcpy(storage.back().data(), vals.data(), nbytes);
        } else {
            const size_t row_bytes = ggml_row_size(qtype, ne0);
            for (int64_t r = 0; r < ne1; ++r) {
                ggml_quantize_chunk(qtype, vals.data() + r * ne0, storage.back().data() + r * row_bytes, 0, 1, ne0, nullptr);
            }
        }
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
        return t;
    }

    void write(const std::string & path) {
        CHECK(gguf_write_to_file(ctx, path.c_str(), /*only_meta=*/ false));
    }
};

static void add_dummy_vocab(gguf_context * ctx, int32_t n_vocab) {
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "llama");
    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, 1);
    for (int32_t i = 0; i < n_vocab; ++i) {
        toks[i] = "t" + std::to_string(i);
        ptrs[i] = toks[i].c_str();
    }
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", ptrs.data(), n_vocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), n_vocab);
}

static void write_mini_target_gguf(const std::string & path, int32_t n_vocab, int32_t H, uint32_t seed) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "llama");
    gguf_set_val_str(b.ctx, "general.name", "mini-target");
    gguf_set_val_u32(b.ctx, "llama.context_length", 64);
    gguf_set_val_u32(b.ctx, "llama.embedding_length", H);
    gguf_set_val_u32(b.ctx, "llama.block_count", 1);
    gguf_set_val_u32(b.ctx, "llama.feed_forward_length", 256);
    gguf_set_val_u32(b.ctx, "llama.attention.head_count", 8);
    gguf_set_val_u32(b.ctx, "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(b.ctx, "llama.attention.layer_norm_rms_epsilon", 1e-6f);
    add_dummy_vocab(b.ctx, n_vocab);

    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 0.1f);
    std::vector<float> emb((size_t) n_vocab * H);
    for (float & v : emb) v = dis(gen);
    b.add_f32("token_embd.weight", { H, n_vocab }, emb);
    b.add_f32("output_norm.weight", { H }, std::vector<float>(H, 1.0f));
    b.add_f32("blk.0.attn_norm.weight", { H }, std::vector<float>(H, 1.0f));
    b.add_f32("blk.0.ffn_norm.weight", { H }, std::vector<float>(H, 1.0f));
    b.add_f32("blk.0.attn_q.weight", { H, H }, std::vector<float>((size_t) H * H, 0.0f));
    b.add_f32("blk.0.attn_k.weight", { H, H / 4 }, std::vector<float>((size_t) H * (H / 4), 0.0f));
    b.add_f32("blk.0.attn_v.weight", { H, H / 4 }, std::vector<float>((size_t) H * (H / 4), 0.0f));
    b.add_f32("blk.0.attn_output.weight", { H, H }, std::vector<float>((size_t) H * H, 0.0f));
    b.add_f32("blk.0.ffn_gate.weight", { H, 256 }, std::vector<float>((size_t) H * 256, 0.0f));
    b.add_f32("blk.0.ffn_up.weight", { H, 256 }, std::vector<float>((size_t) H * 256, 0.0f));
    b.add_f32("blk.0.ffn_down.weight", { 256, H }, std::vector<float>((size_t) 256 * H, 0.0f));
    b.write(path);
}

static void write_clsm_dflash_gguf(
        const std::string & path,
        int32_t n_layer,
        const std::vector<int32_t> & qsa_layers,
        const std::vector<int32_t> & gdn_layers,
        const std::vector<int32_t> & gdn_modes,
        int32_t n_vocab,
        int32_t n_sl,
        const std::vector<int32_t> & sl_ids,
        int32_t sel_rank,
        int32_t sel_topk,
        ggml_type sel_qtype,
        uint32_t seed,
        bool use_dotted_topk_key = false,
        bool omit_topk_key = false,
        const std::vector<float> * decay_logits = nullptr) {
    constexpr int32_t H = 2048;
    constexpr int32_t n_ff = 256; // small FFN for fast host test
    constexpr int32_t n_head = 16;
    constexpr int32_t n_head_kv = 2;
    constexpr int32_t n_hd = 256;
    constexpr int32_t B = 7;

    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "dspine");
    gguf_set_val_str(b.ctx, "general.name", "test-clsm-dflash");
    gguf_set_val_u32(b.ctx, "dspine.context_length", 64);
    gguf_set_val_u32(b.ctx, "dspine.embedding_length", H);
    gguf_set_val_u32(b.ctx, "dspine.block_count", n_layer);
    gguf_set_val_u32(b.ctx, "dspine.feed_forward_length", n_ff);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count", n_head);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(b.ctx, "dspine.attention.key_length", n_hd);
    gguf_set_val_u32(b.ctx, "dspine.attention.value_length", n_hd);
    gguf_set_val_u32(b.ctx, "dspine.rope.dimension_count", 64);
    gguf_set_val_f32(b.ctx, "dspine.rope.freq_base", 10000000.0f);
    gguf_set_val_f32(b.ctx, "dspine.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(b.ctx, "dspine.block_size", B + 1);
    gguf_set_val_u32(b.ctx, "dspine.conv_kernel_size", 2);
    gguf_set_val_u32(b.ctx, "dspine.conv_group_size", 16);
    gguf_set_val_u32(b.ctx, "dspine.bridge.hops", 0);
    gguf_set_val_u32(b.ctx, "dspine.tail.steps", 0);
    gguf_set_val_u32(b.ctx, "dspine.selector_rank", sel_rank);
    if (!omit_topk_key) {
        gguf_set_val_u32(b.ctx, use_dotted_topk_key ? "dspine.selector.top_k" : "dspine.selector_top_k", sel_topk);
    }
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", 2048);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", 512);

    const int32_t tgt_lids[5] = { 20, 24, 28, 32, 36 };
    gguf_set_arr_data(b.ctx, "dspine.target_layers", GGUF_TYPE_INT32, tgt_lids, 5);
    gguf_set_arr_data(b.ctx, "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_modes", GGUF_TYPE_INT32, gdn_modes.data(), n_layer);
    add_dummy_vocab(b.ctx, n_vocab);

    std::mt19937 gen(seed);
    auto rvec = [&](int64_t n, float stdv = 0.03f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };

    // Shortlist LM head + selector
    b.add_i32("dspine_shortlist.ids", { n_sl }, sl_ids);
    b.add_quant_2d("output.weight", H, n_sl, GGML_TYPE_F32, rvec((int64_t) H * n_sl, 0.05f));
    b.add_quant_2d("selector_hidden.weight", H, sel_rank, GGML_TYPE_F32, rvec((int64_t) H * sel_rank, 0.25f));
    b.add_quant_2d("selector_predecessor.weight", sel_rank, n_vocab, sel_qtype, rvec((int64_t) sel_rank * n_vocab, 0.35f));
    b.add_quant_2d("selector_successor.weight",   sel_rank, n_vocab, sel_qtype, rvec((int64_t) sel_rank * n_vocab, 0.35f));
    if (decay_logits != nullptr) {
        CHECK((int32_t) decay_logits->size() == sel_rank);
        b.add_f32("selector_decay_logit", { sel_rank }, *decay_logits);
    }

    // Entry conditioning
    b.add_f32("aux_fusion_norm.weight", { H, 5 }, std::vector<float>(5 * H, 1.0f));
    b.add_f32("aux_fusion_down.weight", { 5 * H, 64 }, rvec(5LL * H * 64));
    b.add_f32("aux_fusion_up.weight",   { 64, H },     rvec(64LL * H));
    b.add_f32("mtp_slot0_enorm.weight",   { H }, std::vector<float>(H, 1.0f));
    b.add_f32("mtp_slot0_hnorm.weight",   { H }, std::vector<float>(H, 1.0f));
    b.add_f32("mtp_slot0_eh_proj.weight", { 2 * H, H }, rvec(2LL * H * H));
    b.add_f32("mtp_slot0_gate",           { H }, std::vector<float>(H, 0.5f));
    b.add_f32("slot_init_enorm.weight",   { H }, std::vector<float>(H, 1.0f));
    b.add_f32("slot_init_hnorm.weight",   { H }, std::vector<float>(H, 1.0f));
    b.add_f32("slot_init_down.weight",    { 2 * H, 6 * 64 }, rvec(2LL * H * 6 * 64));
    b.add_f32("slot_init_up.weight",      { 64, H, 6 }, rvec(64LL * H * 6));
    b.add_f32("slot_init_embed",          { H, 6 }, rvec(6LL * H, 0.1f));
    b.add_f32("fc.weight",                { 6 * H, H }, rvec(6LL * H * H));
    b.add_f32("enc.output_norm.weight",   { H }, std::vector<float>(H, 1.0f));
    b.add_f32("layer_fusion_weights",     { 6, n_layer }, rvec(6LL * n_layer, 0.2f));
    b.add_f32("output_norm.weight",       { H }, std::vector<float>(H, 1.0f));

    for (int i = 0; i < n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.add_f32((p + "attn_norm.weight").c_str(), { H }, std::vector<float>(H, 1.0f));
        b.add_f32((p + "ffn_norm.weight").c_str(),  { H }, std::vector<float>(H, 1.0f));
        b.add_f32((p + "ctx_inject_proj.weight").c_str(), { H, H }, rvec((int64_t) H * H));
        b.add_f32((p + "ctx_inject_gate").c_str(),        { H }, std::vector<float>(H, 0.2f));
        b.add_f32((p + "attn_conv_base").c_str(),        { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "attn_conv_proj.weight").c_str(), { H, 512 },  rvec((int64_t) H * 512));
        b.add_f32((p + "ffn_conv_base").c_str(),         { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "ffn_conv_proj.weight").c_str(),  { H, 512 },  rvec((int64_t) H * 512));

        b.add_f32((p + "attn_q.weight").c_str(),      { H, n_head * n_hd * 2 }, rvec((int64_t) H * n_head * n_hd * 2, 0.01f));
        b.add_f32((p + "attn_k.weight").c_str(),      { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.01f));
        b.add_f32((p + "attn_v.weight").c_str(),      { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.01f));
        b.add_f32((p + "attn_output.weight").c_str(), { n_head * n_hd, H },     rvec((int64_t) n_head * n_hd * H, 0.01f));
        b.add_f32((p + "attn_q_norm.weight").c_str(), { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_k_norm.weight").c_str(), { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_sinks.weight").c_str(),  { n_head }, std::vector<float>(n_head, -1.0f));
        b.add_f32((p + "qsa_q_scale").c_str(),        { n_hd, n_head }, std::vector<float>(n_hd * n_head, 1.0f));
        b.add_f32((p + "qsa_oadapt_down.weight").c_str(), { H, 256 }, rvec((int64_t) H * 256));
        b.add_f32((p + "qsa_oadapt_up.weight").c_str(),   { 256, H }, rvec(256LL * H));

        b.add_f32((p + "ffn_gate.weight").c_str(), { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_up.weight").c_str(),   { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_down.weight").c_str(), { n_ff, H }, rvec((int64_t) n_ff * H));

        if (gdn_modes[i] > 0) {
            b.add_f32((p + "gdn_q_proj.weight").c_str(),    { H, 2048 }, rvec((int64_t) H * 2048, 0.01f));
            b.add_f32((p + "gdn_conv_q").c_str(),           { 4, 2048 }, rvec(4LL * 2048, 0.2f));
            b.add_f32((p + "gdn_in_proj_z.weight").c_str(), { H, 4096 }, rvec((int64_t) H * 4096, 0.01f));
            b.add_f32((p + "gdn_norm.weight").c_str(),      { 128 },     std::vector<float>(128, 1.0f));
            b.add_f32((p + "gdn_out_proj.weight").c_str(),  { 4096, H }, rvec(4096LL * H, 0.01f));
            if (gdn_modes[i] == 2) {
                b.add_f32((p + "gdn_kv_proj.weight").c_str(),   { H, 6144 }, rvec((int64_t) H * 6144, 0.01f));
                b.add_f32((p + "gdn_conv_kv").c_str(),          { 4, 6144 }, rvec(4LL * 6144, 0.2f));
                b.add_f32((p + "gdn_in_proj_a.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
                b.add_f32((p + "gdn_in_proj_b.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
                b.add_f32((p + "gdn_dt_bias").c_str(),          { 32 },      std::vector<float>(32, 0.0f));
                b.add_f32((p + "gdn_a").c_str(),                { 32 },      std::vector<float>(32, -0.5f));
            }
            b.add_f32((p + "clsm_base_scale").c_str(),     { H },        std::vector<float>(H, 0.15f));
            b.add_f32((p + "clsm_h_down.weight").c_str(),  { H, 128 },   rvec((int64_t) H * 128));
            b.add_f32((p + "clsm_s_down.weight").c_str(),  { 32, 128 },  rvec(32LL * 128));
            b.add_f32((p + "clsm_s_down.bias").c_str(),    { 128 },      std::vector<float>(128, 0.0f));
            b.add_f32((p + "clsm_gate_up.weight").c_str(), { 128, H },   rvec(128LL * H));
        }
    }
    b.write(path);
}

static std::vector<llama_token> reference_selector_walk(
        const llama_model * model,
        const float * h_raw,     // [B, H]
        const float * p1_logits, // [B, n_sl]
        int32_t B,
        int32_t H,
        int32_t n_sl,
        const std::vector<int32_t> & sl_ids,
        int32_t top_k,
        int32_t rank,
        llama_token anc_tok,
        const std::vector<float> * decay_logits = nullptr,
        std::vector<float> * out_probs = nullptr) {
    auto deq_row = [&](const ggml_tensor * t, int32_t row) {
        std::vector<float> out((size_t) t->ne[0]);
        const uint8_t * raw = (const uint8_t *) t->data + (size_t) row * t->nb[1];
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), raw, out.size() * sizeof(float));
        } else {
            ggml_get_type_traits(t->type)->to_float(raw, out.data(), t->ne[0]);
        }
        return out;
    };

    std::vector<float> decay;
    if (decay_logits != nullptr) {
        CHECK((int32_t) decay_logits->size() == rank);
        decay.resize(rank);
        for (int32_t r = 0; r < rank; ++r) {
            decay[r] = 1.0f / (1.0f + std::exp(-(*decay_logits)[r]));
        }
    }

    std::vector<float> prefix_state(rank, 0.0f);
    std::vector<llama_token> preds(B, -1);
    if (out_probs != nullptr) {
        out_probs->assign(B, 1.0f);
    }
    llama_token prev = anc_tok;
    for (int32_t pos = 0; pos < B; ++pos) {
        // top-k local indices
        std::vector<int32_t> idx(n_sl);
        for (int32_t i = 0; i < n_sl; ++i) idx[i] = i;
        const float * lrow = p1_logits + (size_t) pos * n_sl;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                [&](int32_t a, int32_t b) { return lrow[a] > lrow[b]; });

        // gate[pos] = h_raw[pos] @ selector_hidden^T
        std::vector<float> gate(rank, 0.0f);
        const float * hrow = h_raw + (size_t) pos * H;
        for (int32_t r = 0; r < rank; ++r) {
            auto wrow = deq_row(model->dflash_selector_hidden, r);
            float s = 0.0f;
            for (int32_t d = 0; d < H; ++d) s += hrow[d] * wrow[d];
            gate[r] = s;
        }

        auto p_emb = deq_row(model->dflash_selector_prev, (int32_t) prev);
        const float * state_vec = p_emb.data();
        if (!decay.empty()) {
            if (pos == 0) {
                prefix_state = p_emb;
            } else {
                for (int32_t r = 0; r < rank; ++r) {
                    prefix_state[r] = decay[r] * prefix_state[r] + (1.0f - decay[r]) * p_emb[r];
                }
            }
            state_vec = prefix_state.data();
        }
        int32_t best_k = 0;
        float best_sc = -1e30f;
        std::vector<float> sc_vec(top_k, 0.0f);
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t gid = sl_ids[idx[k]];
            auto s_emb = deq_row(model->dflash_selector_next, gid);
            float dot = 0.0f;
            for (int32_t r = 0; r < rank; ++r) dot += s_emb[r] * (state_vec[r] * gate[r]);
            const float sc = lrow[idx[k]] + dot;
            sc_vec[k] = sc;
            if (k == 0 || sc > best_sc) {
                best_sc = sc;
                best_k = k;
            }
        }
        if (out_probs != nullptr) {
            float sum_exp = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                const float diff = sc_vec[k] - best_sc;
                if (diff > -80.0f) {
                    sum_exp += std::exp(diff);
                }
            }
            (*out_probs)[pos] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;
        }
        prev = sl_ids[idx[best_k]];
        preds[pos] = prev;
    }
    return preds;
}

static void run_case(
        const char * label,
        int32_t n_layer,
        const std::vector<int32_t> & qsa_layers,
        const std::vector<int32_t> & gdn_layers,
        const std::vector<int32_t> & gdn_modes,
        ggml_type sel_qtype,
        uint32_t seed,
        int32_t sel_rank = 64,
        int32_t sel_topk = 16,
        bool use_dotted_topk_key = false,
        bool omit_topk_key = false,
        bool use_prefix_recurrent = false,
        int32_t env_sel_topk_ovr = 0) {
    constexpr int32_t H = 2048;
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_sl = 64;
    constexpr int32_t K_pre = 16;

    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = i * 3 + 5; // sparse mapping inside [0, 256)

    std::vector<float> decay_logits;
    if (use_prefix_recurrent) {
        std::mt19937 dgen(seed + 777);
        std::uniform_real_distribution<float> ddis(-1.0f, 2.5f);
        decay_logits.resize(sel_rank);
        for (int32_t r = 0; r < sel_rank; ++r) decay_logits[r] = ddis(dgen);
    }

    const std::string tgt_path = make_tmp_path(std::string(label) + "_tgt");
    const std::string dft_path = make_tmp_path(std::string(label) + "_dft");
    write_mini_target_gguf(tgt_path, n_vocab, H, seed);
    write_clsm_dflash_gguf(dft_path, n_layer, qsa_layers, gdn_layers, gdn_modes,
            n_vocab, n_sl, sl_ids, sel_rank, sel_topk, sel_qtype, seed + 17,
            use_dotted_topk_key, omit_topk_key,
            use_prefix_recurrent ? &decay_logits : nullptr);

    if (env_sel_topk_ovr > 0) {
        setenv("LLAMA_DSPINE_SEL_TOPK", std::to_string(env_sel_topk_ovr).c_str(), 1);
    } else {
        unsetenv("LLAMA_DSPINE_SEL_TOPK");
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr);
    CHECK(model_dft != nullptr);
    CHECK(llama_model_is_dspine(model_dft));
    CHECK(llama_model_dspine_has_selector(model_dft));
    CHECK(llama_model_n_layer(model_dft) == n_layer);
    CHECK((int32_t) model_dft->hparams.dflash_selector_rank == sel_rank);
    const int32_t expected_meta_topk = omit_topk_key ? 16 : sel_topk;
    CHECK((int32_t) model_dft->hparams.dflash_selector_top_k == expected_meta_topk);
    CHECK((model_dft->dflash_selector_decay != nullptr) == use_prefix_recurrent);
    CHECK(model_dft->hparams.dspine_bridge_hops == 0);
    CHECK(model_dft->hparams.dspine_tail_steps == 0);
    CHECK(model_dft->dspine.bridge_core_ids == nullptr);
    CHECK(model_dft->dspine.tail_h_norm == nullptr);

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx = 64; ct_p.n_batch = 16; ct_p.n_ubatch = 16; ct_p.n_threads = 4; ct_p.n_threads_batch = 4;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_p);

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx = 64; cd_p.n_batch = 16; cd_p.n_ubatch = 16; cd_p.n_threads = 4; cd_p.n_threads_batch = 4;
    cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cd_p.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cd_p);
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr);

    // Zero-ION warmup check: zero tok_embd device mirror and zero bridge core cache
    CHECK(llama_dspine_warmup(ctx_dft));
    CHECK(ctx_dft->dspine_step().t_tok_embd_dev == nullptr);
    CHECK(ctx_dft->dspine_step().t_lm_core == nullptr);

    std::mt19937 gen(seed + 99);
    auto rvec = [&](int64_t n, float stdv = 0.2f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };

    auto h_prev   = rvec(H);
    auto aux_prev = rvec(5 * H);
    auto bnd34    = rvec(3 * H);
    auto bnd38    = rvec(3 * H);
    auto gdn34    = rvec(32LL * 128 * 128, 0.05f);
    auto gdn38    = rvec(32LL * 128 * 128, 0.05f);
    std::vector<std::vector<float>> qk(n_layer), qv(n_layer);
    for (int i = 0; i < n_layer; ++i) {
        qk[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
        qv[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
    }

    llama_dspine_step_input inp = {};
    inp.anc_tok = 17;
    inp.anc_pos = 32;
    inp.seq_id  = 0;
    inp.valid_prev = true;
    inp.h_prev = h_prev.data();
    inp.aux_prev = aux_prev.data();
    inp.gdn_bnd_34 = bnd34.data();
    inp.gdn_bnd_38 = bnd38.data();
    inp.gdn_bnd_valid[0] = inp.gdn_bnd_valid[1] = inp.gdn_bnd_valid[2] = 1;
    inp.use_ext_clsm = true;
    inp.qsa_n_kv = K_pre;
    for (int i = 0; i < n_layer; ++i) {
        inp.qsa_k_ext[i] = qk[i].data();
        inp.qsa_v_ext[i] = qv[i].data();
    }
    inp.gdn_s_ext[0] = gdn34.data();
    inp.gdn_s_ext[1] = gdn38.data();

    // 1. Unary Pass-1 shortlist argmax (no_selector = true)
    inp.no_selector = true;
    inp.capture_debug = true;
    std::vector<llama_token> u_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, u_toks.data(), 7) == 7);

    size_t n_h = 0, n_l = 0;
    const float * h_raw = llama_dspine_get_debug_h_raw(ctx_dft, &n_h);
    const float * p1_l  = llama_dspine_get_debug_p1_logits(ctx_dft, &n_l);
    CHECK(h_raw != nullptr && n_h == (size_t) (7 * H));
    CHECK(p1_l  != nullptr && n_l == (size_t) (7 * n_sl));

    for (int pos = 0; pos < 7; ++pos) {
        int best_i = 0;
        for (int j = 1; j < n_sl; ++j) {
            if (p1_l[pos * n_sl + j] > p1_l[pos * n_sl + best_i]) best_i = j;
        }
        CHECK(u_toks[pos] == sl_ids[best_i]);
    }

    // 2. Host Markov / Prefix-Recurrent Selector greedy walk (no_selector = false)
    inp.no_selector = false;
    inp.capture_debug = false;
    std::vector<llama_token> s_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, s_toks.data(), 7) == 7);

    const int32_t eff_topk = env_sel_topk_ovr > 0 ? env_sel_topk_ovr : expected_meta_topk;
    CHECK((int32_t) ctx_dft->dspine_step().sel_cand.size() == eff_topk * 7);

    std::vector<float> ref_probs;
    auto ref_s = reference_selector_walk(model_dft, h_raw, p1_l, 7, H, n_sl, sl_ids,
            eff_topk, sel_rank, inp.anc_tok,
            use_prefix_recurrent ? &decay_logits : nullptr,
            &ref_probs);
    size_t n_probs = 0;
    const float * got_probs = llama_dspine_get_last_probs(ctx_dft, &n_probs);
    CHECK(got_probs != nullptr && n_probs == 7);
    for (int pos = 0; pos < 7; ++pos) {
        CHECK(s_toks[pos] == ref_s[pos]);
        CHECK(std::isfinite(got_probs[pos]) && got_probs[pos] > 0.0f && got_probs[pos] <= 1.0f);
        CHECK(std::fabs(got_probs[pos] - ref_probs[pos]) < 1e-4f);
    }

    // Verify early selector walk truncation (max_out = 4) matches prefix of full 7-slot walk
    if (n_layer <= 3) {
        std::vector<llama_token> s_toks4(4, -1);
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, s_toks4.data(), 4) == 4);
        size_t n_probs4 = 0;
        const float * got_probs4 = llama_dspine_get_last_probs(ctx_dft, &n_probs4);
        CHECK(got_probs4 != nullptr && n_probs4 == 4);
        for (int pos = 0; pos < 4; ++pos) {
            CHECK(s_toks4[pos] == ref_s[pos]);
            CHECK(std::fabs(got_probs4[pos] - ref_probs[pos]) < 1e-4f);
        }
    }
    if (use_prefix_recurrent) {
        // Verify recurrence genuinely changes predictions relative to pure Markov (decay = 0)
        // on at least one slot pos >= 1 (slot 0 is identical by definition: s_0 = p_emb(anc_tok)).
        auto ref_markov = reference_selector_walk(model_dft, h_raw, p1_l, 7, H, n_sl, sl_ids,
                eff_topk, sel_rank, inp.anc_tok, nullptr);
        CHECK(s_toks[0] == ref_markov[0]);
        bool any_diff = false;
        for (int pos = 1; pos < 7; ++pos) {
            if (s_toks[pos] != ref_markov[pos]) any_diff = true;
        }
        CHECK(any_diff);
    }

    std::printf("[PASS] %s (n_layer=%d, sel=%s, rank=%d, top_k=%d, rec=%d): unary=7/7 exact, selector=7/7 exact, probs=7/7 exact\n",
            label, n_layer, ggml_type_name(sel_qtype), sel_rank, eff_topk, use_prefix_recurrent ? 1 : 0);
    std::fflush(stdout);

    unsetenv("LLAMA_DSPINE_SEL_TOPK");
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
}

static void test_conf_adaptive_truncation() {
    common_speculative_dspine_conf_config cfg{};
    cfg.p_min_tok = 0.30f;
    cfg.p_min_cum = 0.15f;
    cfg.min_keep  = 2;

    // 1. High-confidence chain (e.g., HumanEval): keeps all 7 tokens
    const float hi_probs[7] = { 0.99f, 0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f };
    CHECK(common_speculative_dspine_conf_truncate(cfg, hi_probs, 7, 7) == 7);
    // Respects IO-adaptive n_cap ceiling
    CHECK(common_speculative_dspine_conf_truncate(cfg, hi_probs, 7, 5) == 5);

    // 2. Low-confidence chain (e.g., uncertain MT-Bench prose): truncates cleanly to min_keep=2
    const float lo_probs[7] = { 0.20f, 0.25f, 0.18f, 0.15f, 0.10f, 0.08f, 0.05f };
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 7) == 2);
    // When n_cap < min_keep (e.g. IO-adaptive shrank cap to 1), keeps n_cap=1 without clamping UB
    CHECK(common_speculative_dspine_conf_truncate(cfg, lo_probs, 7, 1) == 1);

    // 3. Mid-confidence chain: truncates at first slot where cum_p < p_min_cum (0.15)
    // cum: 0.70, 0.49, 0.294, 0.147 (< 0.15 at slot 3 -> returns 3)
    const float mid_probs[7] = { 0.70f, 0.70f, 0.60f, 0.50f, 0.50f, 0.50f, 0.50f };
    CHECK(common_speculative_dspine_conf_truncate(cfg, mid_probs, 7, 7) == 3);

    // 4. Token-level dip below p_min_tok (0.30) while cum_p is still >= 0.15
    // cum: 0.95, 0.9025, 0.857, 0.240 -> slot 3 has p=0.28 < 0.30 -> returns 3
    const float dip_probs[7] = { 0.95f, 0.95f, 0.95f, 0.28f, 0.90f, 0.90f, 0.90f };
    CHECK(common_speculative_dspine_conf_truncate(cfg, dip_probs, 7, 7) == 3);

    // 5. Disabled thresholds (both 0) keep full lim
    common_speculative_dspine_conf_config off_cfg{};
    off_cfg.p_min_tok = 0.0f;
    off_cfg.p_min_cum = 0.0f;
    off_cfg.min_keep  = 2;
    CHECK(common_speculative_dspine_conf_truncate(off_cfg, lo_probs, 7, 7) == 7);

    // 6. Non-finite / NaN probability safely falls back to full lim
    const float nan_probs[7] = { 0.9f, 0.9f, std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.1f, 0.1f, 0.1f };
    CHECK(common_speculative_dspine_conf_truncate(cfg, nan_probs, 7, 7) == 7);

    // 7. High-acceptance streak bypass (p_geo >= bypass_p_geo keeps full n_cap)
    cfg.bypass_p_geo = 0.80f;
    CHECK(common_speculative_dspine_conf_truncate(cfg, mid_probs, 7, 7, /*obs_p_geo=*/ 0.85f) == 7);
    CHECK(common_speculative_dspine_conf_truncate(cfg, mid_probs, 7, 7, /*obs_p_geo=*/ 0.72f) == 3);

    // 8. Env parsing helper
    auto fake_lookup = [](const char * k) -> const char * {
        if (std::strcmp(k, "LLAMA_DSPINE_CONF_MIN_P") == 0)        return "0.35";
        if (std::strcmp(k, "LLAMA_DSPINE_CONF_MIN_CUM") == 0)      return "0.20";
        if (std::strcmp(k, "LLAMA_DSPINE_CONF_MIN_KEEP") == 0)     return "3";
        if (std::strcmp(k, "LLAMA_DSPINE_CONF_BYPASS_P_GEO") == 0) return "0.82";
        return nullptr;
    };
    const auto parsed = common_speculative_dspine_conf_apply_lookup(cfg, fake_lookup);
    CHECK(std::fabs(parsed.p_min_tok - 0.35f) < 1e-6f);
    CHECK(std::fabs(parsed.p_min_cum - 0.20f) < 1e-6f);
    CHECK(parsed.min_keep == 3);
    CHECK(std::fabs(parsed.bypass_p_geo - 0.82f) < 1e-6f);

    std::printf("[PASS] conf_adaptive_truncation: high=7/7, cap=5/7, low=2/7, cum=3/7, tok=3/7, nan_fallback=7/7, bypass=ok, env=ok\n");
    std::fflush(stdout);
}

} // namespace

int main() {
    llama_backend_init();

    test_conf_adaptive_truncation();

    run_case("5L_F32_sel",  5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 }, GGML_TYPE_F32,  101);
    run_case("4L_Q8_0_sel", 4, { 23, 31, 35, 39 },     { -1, 34, 34, 38 },     { 0, 1, 2, 2 },    GGML_TYPE_Q8_0, 202);
    run_case("3L_Q4_0_sel", 3, { 23, 35, 39 },         { -1, 34, 38 },         { 0, 2, 2 },       GGML_TYPE_Q4_0, 303);

    // Wave 2 C3: rank=512 Q8_0 top_k=32 via dspine.selector.top_k metadata
    run_case("5L_Q8_0_r512_k32", 5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 },
            GGML_TYPE_Q8_0, 404, /*sel_rank=*/ 512, /*sel_topk=*/ 32, /*use_dotted_topk_key=*/ true);

    // Wave 2 C4: Running Prefix-State Recurrent Selector (rank=512 Q8_0 top_k=32 + selector_decay_logit)
    run_case("5L_Q8_0_r512_k32_prefix_rec", 5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 },
            GGML_TYPE_Q8_0, 505, /*sel_rank=*/ 512, /*sel_topk=*/ 32, /*use_dotted_topk_key=*/ true,
            /*omit_topk_key=*/ false, /*use_prefix_recurrent=*/ true);

    // Backward-compatible default top_k=16 when key omitted, plus LLAMA_DSPINE_SEL_TOPK=32 override
    run_case("5L_Q8_0_default_topk16", 5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 },
            GGML_TYPE_Q8_0, 606, /*sel_rank=*/ 256, /*sel_topk=*/ 16, /*use_dotted_topk_key=*/ false,
            /*omit_topk_key=*/ true);
    run_case("5L_Q8_0_env_topk32", 5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 },
            GGML_TYPE_Q8_0, 707, /*sel_rank=*/ 512, /*sel_topk=*/ 16, /*use_dotted_topk_key=*/ false,
            /*omit_topk_key=*/ false, /*use_prefix_recurrent=*/ false, /*env_sel_topk_ovr=*/ 32);

    llama_backend_free();
    return 0;
}
