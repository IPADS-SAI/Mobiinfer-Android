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
#include "speculative.h"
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
    const char * dir = std::getenv("TMPDIR");
    if (!dir || !*dir) {
        dir = "/tmp";
    }
    return std::string(dir) + "/test_clsm_dflash_" + std::to_string((long) getpid()) + "_" + tag + ".gguf";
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

static void write_mini_target_gguf(
        const std::string & path,
        int32_t n_vocab,
        int32_t H,
        uint32_t seed,
        ggml_type tok_embd_qtype = GGML_TYPE_F32,
        ggml_type output_qtype = GGML_TYPE_COUNT,
        int32_t n_layer = 1) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "llama");
    gguf_set_val_str(b.ctx, "general.name", "mini-target");
    gguf_set_val_u32(b.ctx, "llama.context_length", 64);
    gguf_set_val_u32(b.ctx, "llama.embedding_length", H);
    gguf_set_val_u32(b.ctx, "llama.block_count", (uint32_t) n_layer);
    gguf_set_val_u32(b.ctx, "llama.feed_forward_length", 256);
    gguf_set_val_u32(b.ctx, "llama.attention.head_count", 8);
    gguf_set_val_u32(b.ctx, "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(b.ctx, "llama.attention.layer_norm_rms_epsilon", 1e-6f);
    add_dummy_vocab(b.ctx, n_vocab);

    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 0.1f);
    std::vector<float> emb((size_t) n_vocab * H);
    for (float & v : emb) v = dis(gen);
    b.add_quant_2d("token_embd.weight", H, n_vocab, tok_embd_qtype, emb);
    if (output_qtype != GGML_TYPE_COUNT) {
        std::vector<float> out_w((size_t) n_vocab * H);
        std::normal_distribution<float> odis(0.0f, 0.05f);
        for (float & v : out_w) v = odis(gen);
        b.add_quant_2d("output.weight", H, n_vocab, output_qtype, out_w);
    }
    b.add_f32("output_norm.weight", { H }, std::vector<float>(H, 1.0f));
    for (int32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32((p + "attn_norm.weight").c_str(),   { H }, std::vector<float>(H, 1.0f));
        b.add_f32((p + "ffn_norm.weight").c_str(),    { H }, std::vector<float>(H, 1.0f));
        b.add_f32((p + "attn_q.weight").c_str(),      { H, H }, std::vector<float>((size_t) H * H, 0.0f));
        b.add_f32((p + "attn_k.weight").c_str(),      { H, H / 4 }, std::vector<float>((size_t) H * (H / 4), 0.0f));
        b.add_f32((p + "attn_v.weight").c_str(),      { H, H / 4 }, std::vector<float>((size_t) H * (H / 4), 0.0f));
        b.add_f32((p + "attn_output.weight").c_str(), { H, H }, std::vector<float>((size_t) H * H, 0.0f));
        b.add_f32((p + "ffn_gate.weight").c_str(),    { H, 256 }, std::vector<float>((size_t) H * 256, 0.0f));
        b.add_f32((p + "ffn_up.weight").c_str(),      { H, 256 }, std::vector<float>((size_t) H * 256, 0.0f));
        b.add_f32((p + "ffn_down.weight").c_str(),    { 256, H }, std::vector<float>((size_t) 256 * H, 0.0f));
    }
    b.write(path);
}

struct minitail_test_cfg {
    bool      enabled  = false;
    int32_t   dim      = 64;
    int32_t   top_k    = 32;
    ggml_type w_qtype  = GGML_TYPE_F32;
    float     alpha    = 0.8f;
    bool      include_markov = true;
    bool      use_shortlist  = true;
    ggml_type lm_head_qtype  = GGML_TYPE_F32;
    ggml_type markov_qtype   = GGML_TYPE_Q8_0;
};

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
        const std::vector<float> * decay_logits = nullptr,
        const minitail_test_cfg * mt_cfg = nullptr,
        const int32_t * custom_tgt_lids = nullptr) {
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
    const bool emit_markov    = (mt_cfg == nullptr) || mt_cfg->include_markov;
    const bool emit_shortlist = (mt_cfg == nullptr) || mt_cfg->use_shortlist;
    const ggml_type lm_qtype  = (mt_cfg != nullptr) ? mt_cfg->lm_head_qtype : GGML_TYPE_F32;
    if (emit_markov) {
        gguf_set_val_u32(b.ctx, "dspine.selector_rank", sel_rank);
        if (!omit_topk_key) {
            gguf_set_val_u32(b.ctx, use_dotted_topk_key ? "dspine.selector.top_k" : "dspine.selector_top_k", sel_topk);
        }
    }
    if (mt_cfg != nullptr && mt_cfg->enabled) {
        gguf_set_val_str(b.ctx, "dspine.minitail.type", "gru");
        gguf_set_val_u32(b.ctx, "dspine.minitail.dim", (uint32_t) mt_cfg->dim);
        gguf_set_val_u32(b.ctx, "dspine.minitail.top_k", (uint32_t) mt_cfg->top_k);
    }
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", 2048);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", 512);

    const int32_t default_tgt_lids[5] = { 20, 24, 28, 32, 36 };
    const int32_t * tgt_lids = custom_tgt_lids ? custom_tgt_lids : default_tgt_lids;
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

    // Shortlist LM head + optional Markov selector + optional MiniTail-GRU
    if (emit_shortlist) {
        b.add_i32("dspine_shortlist.ids", { n_sl }, sl_ids);
        b.add_quant_2d("output.weight", H, n_sl, lm_qtype, rvec((int64_t) H * n_sl, 0.05f));
    }
    if (emit_markov) {
        b.add_quant_2d("selector_hidden.weight", H, sel_rank, GGML_TYPE_F32, rvec((int64_t) H * sel_rank, 0.25f));
        b.add_quant_2d("selector_predecessor.weight", sel_rank, n_vocab, sel_qtype, rvec((int64_t) sel_rank * n_vocab, 0.35f));
        b.add_quant_2d("selector_successor.weight",   sel_rank, n_vocab, sel_qtype, rvec((int64_t) sel_rank * n_vocab, 0.35f));
        if (decay_logits != nullptr) {
            CHECK((int32_t) decay_logits->size() == sel_rank);
            b.add_f32("selector_decay_logit", { sel_rank }, *decay_logits);
        }
    }
    if (mt_cfg != nullptr && mt_cfg->enabled) {
        const int32_t d_mt = mt_cfg->dim;
        const ggml_type wq = mt_cfg->w_qtype;
        b.add_quant_2d("minitail.h_proj.weight",   H,        d_mt,     wq, rvec((int64_t) H * d_mt,        0.08f));
        b.add_quant_2d("minitail.emb_proj.weight", H,        d_mt,     wq, rvec((int64_t) H * d_mt,        0.12f));
        b.add_f32     ("minitail.in_norm.weight",  { d_mt },               rvec(d_mt, 0.15f));
        b.add_quant_2d("minitail.gru_ih.weight",   d_mt,     3 * d_mt, wq, rvec((int64_t) d_mt * 3 * d_mt, 0.12f));
        b.add_f32     ("minitail.gru_ih.bias",     { 3 * d_mt },           rvec(3 * d_mt, 0.08f));
        b.add_quant_2d("minitail.gru_hh.weight",   d_mt,     3 * d_mt, wq, rvec((int64_t) d_mt * 3 * d_mt, 0.12f));
        b.add_f32     ("minitail.gru_hh.bias",     { 3 * d_mt },           rvec(3 * d_mt, 0.08f));
        b.add_f32     ("minitail.out_norm.weight", { d_mt },               rvec(d_mt, 0.20f));
        b.add_quant_2d("minitail.out_proj.weight", d_mt,     H,        wq, rvec((int64_t) d_mt * H,        0.15f));
        b.add_f32     ("minitail.alpha",           { 1 },                  { mt_cfg->alpha });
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

    // Strict kernel-level parity against dequantize_row_iq4_nl using the exact runtime gate/unary buffers
    if (sel_qtype == GGML_TYPE_IQ4_NL) {
        const auto & st = ctx_dft->dspine_step();
        const auto * prev_traits = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
        CHECK(prev_traits != nullptr && prev_traits->to_float != nullptr);
        std::vector<float> ref_prev(sel_rank), ref_next(sel_rank), ref_state(sel_rank, 0.0f), ref_cond(sel_rank, 0.0f);
        std::vector<float> ref_decay(sel_rank, 0.0f);
        if (use_prefix_recurrent) {
            for (int32_t r = 0; r < sel_rank; ++r) {
                ref_decay[r] = 1.0f / (1.0f + std::exp(-decay_logits[r]));
            }
        }
        int32_t pred = inp.anc_tok;
        for (int32_t pos = 0; pos < 7; ++pos) {
            const uint8_t * prev_raw = (const uint8_t *) model_dft->dflash_selector_prev->data +
                    (size_t) pred * model_dft->dflash_selector_prev->nb[1];
            prev_traits->to_float(prev_raw, ref_prev.data(), sel_rank);
            const float * gate_row = st.sel_gate.data() + (size_t) pos * (size_t) sel_rank;
            if (use_prefix_recurrent) {
                for (int32_t r = 0; r < sel_rank; ++r) {
                    ref_state[r] = (pos == 0) ? ref_prev[r] : (ref_decay[r] * ref_state[r] + (1.0f - ref_decay[r]) * ref_prev[r]);
                    ref_cond[r]  = ref_state[r] * gate_row[r];
                }
            } else {
                for (int32_t r = 0; r < sel_rank; ++r) {
                    ref_cond[r] = ref_prev[r] * gate_row[r];
                }
            }
            pred = s_toks[pos];
        }
        // Final slot state & cond must match reference dequantize_row_iq4_nl to < 1e-6 (0-ULP on mul/prefix)
        float max_cond_diff = 0.0f;
        for (int32_t r = 0; r < sel_rank; ++r) {
            max_cond_diff = std::max(max_cond_diff, std::fabs(st.sel_cond_buf[r] - ref_cond[r]));
        }
        CHECK(max_cond_diff < 1e-6f);
        if (use_prefix_recurrent) {
            float max_state_diff = 0.0f;
            for (int32_t r = 0; r < sel_rank; ++r) {
                max_state_diff = std::max(max_state_diff, std::fabs(st.sel_prefix_state_buf[r] - ref_state[r]));
            }
            CHECK(max_state_diff < 1e-6f);
        }
        // Final slot top_k candidate scores must match reference dequantize_row_iq4_nl dot to < 1e-6 rel-L1
        const float * last_unary = st.sel_unary.data() + (size_t) 6 * (size_t) eff_topk;
        float max_score_diff = 0.0f;
        float max_score_rel  = 0.0f;
        for (int32_t k = 0; k < eff_topk; ++k) {
            const int32_t gid = st.sel_cands_buf[k];
            const uint8_t * next_raw = (const uint8_t *) model_dft->dflash_selector_next->data +
                    (size_t) gid * model_dft->dflash_selector_next->nb[1];
            prev_traits->to_float(next_raw, ref_next.data(), sel_rank);
            double dot    = 0.0;
            double dot_l1 = 0.0;
            for (int32_t r = 0; r < sel_rank; ++r) {
                const double prod = (double) ref_cond[r] * (double) ref_next[r];
                dot    += prod;
                dot_l1 += std::fabs(prod);
            }
            const float ref_sc = last_unary[k] + (float) dot;
            const float diff   = std::fabs(st.sel_scores_buf[k] - ref_sc);
            const float scale  = std::max(1.0f, std::fabs(last_unary[k]) + (float) dot_l1);
            max_score_diff = std::max(max_score_diff, diff);
            max_score_rel  = std::max(max_score_rel, diff / scale);
            CHECK(diff <= 1e-6f * scale);
        }
        std::printf("  [IQ4_NL-PARITY] %s: max_cond_diff=%.2e, max_score_diff=%.2e (rel_l1=%.2e)\n",
                label, (double) max_cond_diff, (double) max_score_diff, (double) max_score_rel);
    }

    // 2b. Causal active-slot shrinking parity: all 3 buckets {1->1, 2->2, 4->6} must match B=7 bit-for-bit.
    if (sel_qtype == GGML_TYPE_IQ4_NL && use_prefix_recurrent && env_sel_topk_ovr <= 0) {
        const struct { int32_t req; int32_t bucket; } cases[] = {
            { 1, 1 }, { 2, 2 }, { 4, 6 },
        };
        for (const auto & tc : cases) {
            std::vector<llama_token> sh_toks((size_t) tc.req, -1);
            CHECK(llama_dspine_draft_step(ctx_dft, &inp, sh_toks.data(), tc.req) == tc.req);
            CHECK(ctx_dft->dspine_step().n_prop_active == tc.bucket);
            CHECK((int32_t) ctx_dft->dspine_step().sel_cand.size() == eff_topk * tc.bucket);
            size_t sh_n_probs = 0;
            const float * sh_probs = llama_dspine_get_last_probs(ctx_dft, &sh_n_probs);
            CHECK(sh_probs != nullptr && (int32_t) sh_n_probs == tc.req);
            for (int32_t pos = 0; pos < tc.req; ++pos) {
                CHECK(sh_toks[pos] == s_toks[pos]);
                CHECK(std::fabs(sh_probs[pos] - ref_probs[pos]) < 1e-4f);
            }
        }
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

static void test_speculative_dspine_init_and_lifecycle() {
    constexpr int32_t H       = 2048;
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_sl    = 64;
    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) {
        sl_ids[i] = i * 3 + 1;
    }

    const std::string tgt_path = make_tmp_path("spec_init_tgt");
    const std::string dft_path = make_tmp_path("spec_init_dft");
    // 2-layer synthetic target + 2-layer DSpine2 GGUF with in-range layer ids
    write_mini_target_gguf(tgt_path, n_vocab, H, 901, GGML_TYPE_F32, GGML_TYPE_F32, /*n_layer=*/ 2);
    const int32_t custom_tgt_lids[5] = { 0, 0, 0, 1, 1 };
    write_clsm_dflash_gguf(dft_path, /*n_layer=*/ 2, { 0, 1 }, { 0, 1 }, { 0, 0 },
            n_vocab, n_sl, sl_ids, /*sel_rank=*/ 64, /*sel_topk=*/ 16, GGML_TYPE_F32,
            918, /*use_dotted_topk_key=*/ true, /*omit_topk_key=*/ false,
            nullptr, nullptr, custom_tgt_lids);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);
    CHECK(llama_model_is_dspine(model_dft));

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx = 64; ct_p.n_batch = 16; ct_p.n_ubatch = 16; ct_p.n_seq_max = 2;
    ct_p.n_threads = 2; ct_p.n_threads_batch = 2;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_p);

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx = 64; cd_p.n_batch = 16; cd_p.n_ubatch = 16; cd_p.n_seq_max = 2;
    cd_p.n_threads = 2; cd_p.n_threads_batch = 2;
    cd_p.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cd_p);
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr);

    // P2-1: LLAMA_DSPINE_QSA_TOPK_TAP parsed via common_runtime_config::parse_bool_env (supports "false"/"off"/"0")
    setenv("LLAMA_DSPINE_QSA_TOPK_TAP", "false", 1);

    // P0-2: Auto-enabling draft-dspine clears ALL mutually exclusive draft impl flags
    //       (preventing dual-impl construction crash when Android App or CLI passes DSpine GGUF).
    const std::vector<std::vector<common_speculative_type>> mismatched_sets = {
        { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH },
        { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK },
        { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
          COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, COMMON_SPECULATIVE_TYPE_DRAFT_MTP },
        { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH },
    };
    for (const auto & types : mismatched_sets) {
        common_params_speculative sp{};
        sp.types               = types;
        sp.draft.ctx_tgt       = ctx_tgt;
        sp.draft.ctx_dft       = ctx_dft;
        sp.draft.mparams.path  = dft_path;
        sp.draft.n_max         = 3;
        sp.draft.n_max_explicit = false;
        common_speculative * spec = common_speculative_init(sp, /*n_seq=*/ 1);
        CHECK(spec != nullptr);
        CHECK(common_speculative_can_defer_process(spec));
        common_speculative_free(spec);
    }

    // P0-6: Pure n_max resolution invariants + real init/process lifecycle
    CHECK(common_speculative_dspine_resolve_n_max(/*params=*/ 3, /*explicit=*/ false, /*proposals=*/ 7, /*rs=*/ 0) == 6);
    CHECK(common_speculative_dspine_resolve_n_max(/*params=*/ 3, /*explicit=*/ false, /*proposals=*/ 4, /*rs=*/ 0) == 4);
    CHECK(common_speculative_dspine_resolve_n_max(/*params=*/ 3, /*explicit=*/ true,  /*proposals=*/ 7, /*rs=*/ 0) == 3);
    CHECK(common_speculative_dspine_resolve_n_max(/*params=*/ 0, /*explicit=*/ true,  /*proposals=*/ 7, /*rs=*/ 0) == 6);
    CHECK(common_speculative_dspine_resolve_n_max(/*params=*/ 9, /*explicit=*/ true,  /*proposals=*/ 7, /*rs=*/ 0) == 7);
    CHECK(common_speculative_dspine_resolve_n_max(/*params=*/ 6, /*explicit=*/ true,  /*proposals=*/ 7, /*rs=*/ 4) == 4);

    // P0-5: Pure non-monotonic sequence reset invariants
    CHECK( common_speculative_dspine_should_reset_seq(/*first=*/ 0, /*last=*/ -1));
    CHECK( common_speculative_dspine_should_reset_seq(/*first=*/ 0, /*last=*/ 5));
    CHECK(!common_speculative_dspine_should_reset_seq(/*first=*/ 6, /*last=*/ 5));  // contiguous next token
    CHECK( common_speculative_dspine_should_reset_seq(/*first=*/ 10, /*last=*/ 5)); // forward .kvsnap jump
    CHECK( common_speculative_dspine_should_reset_seq(/*first=*/ 2, /*last=*/ 5));  // backward prefix switch
    CHECK( common_speculative_dspine_should_reset_seq(/*first=*/ 5, /*last=*/ 5));  // duplicate pos rollback
    CHECK(!common_speculative_dspine_should_reset_seq(/*first=*/ 10, /*last=*/ -1)); // first batch after reset

    // Real common_speculative_init + begin + process_rows lifecycle (P0-5, P0-6, P1-6)
    {
        llama_batch pb = llama_batch_init(8, 0, 2);
        for (int i = 0; i < 3; ++i) {
            pb.token[i]     = (llama_token) (10 + i);
            pb.pos[i]       = i;
            pb.n_seq_id[i]  = 1;
            pb.seq_id[i][0] = 0;
            pb.logits[i]    = (i == 2) ? 1 : 0;
        }
        pb.n_tokens = 3;

        common_params_speculative sp_auto{};
        sp_auto.types                = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
        sp_auto.draft.ctx_tgt        = ctx_tgt;
        sp_auto.draft.ctx_dft        = ctx_dft;
        sp_auto.draft.mparams.path   = dft_path;
        sp_auto.draft.n_max          = 3;
        sp_auto.draft.n_max_explicit = false;
        common_speculative * spec_auto = common_speculative_init(sp_auto, /*n_seq=*/ 1);
        CHECK(spec_auto != nullptr);

        CHECK(llama_decode(ctx_tgt, pb) == 0);
        CHECK(common_speculative_process(spec_auto, pb));
        llama_tokens prompt_toks = { 10, 11, 12 };
        common_speculative_begin(spec_auto, 0, prompt_toks);

        // P0-5: Explicit empty prompt begin(seq, {}) + non-monotonic pos jumps (.kvsnap restore & prefix switch)
        common_speculative_begin(spec_auto, 0, {});
        // Populate target KV up to pos 9 without feeding spec (simulates .kvsnap checkpoint restore)
        llama_batch fill_b = llama_batch_init(8, 0, 2);
        for (int i = 0; i < 7; ++i) {
            fill_b.token[i]     = (llama_token) (13 + i);
            fill_b.pos[i]       = 3 + i;
            fill_b.n_seq_id[i]  = 1;
            fill_b.seq_id[i][0] = 0;
            fill_b.logits[i]    = 0;
        }
        fill_b.n_tokens = 7;
        CHECK(llama_decode(ctx_tgt, fill_b) == 0);
        llama_batch_free(fill_b);

        llama_batch jb = llama_batch_init(4, 0, 2);
        jb.token[0]     = 25;
        jb.pos[0]       = 10; // non-monotonic forward jump for spec_auto (last_pos=-1 after begin({}, then 10)
        jb.n_seq_id[0]  = 1;
        jb.seq_id[0][0] = 0;
        jb.logits[0]    = 1;
        jb.n_tokens     = 1;
        CHECK(llama_decode(ctx_tgt, jb) == 0);
        CHECK(common_speculative_process(spec_auto, jb));
        // Backward jump (multi-turn prefix switch: pos 10 -> pos 1)
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, 1, -1);
        jb.token[0] = 26;
        jb.pos[0]   = 1;
        CHECK(llama_decode(ctx_tgt, jb) == 0);
        CHECK(common_speculative_process(spec_auto, jb));
        llama_batch_free(jb);
        common_speculative_free(spec_auto);

        // P1-6: Multi-seq (n_seq=2) init + per-seq process/begin lifecycle
        common_params_speculative sp_par{};
        sp_par.types                = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
        sp_par.draft.ctx_tgt        = ctx_tgt;
        sp_par.draft.ctx_dft        = ctx_dft;
        sp_par.draft.mparams.path   = dft_path;
        sp_par.draft.n_max          = 4;
        sp_par.draft.n_max_explicit = true;
        common_speculative * spec_par = common_speculative_init(sp_par, /*n_seq=*/ 2);
        CHECK(spec_par != nullptr);
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), -1, -1, -1);
        for (int32_t s = 0; s < 2; ++s) {
            for (int i = 0; i < 3; ++i) {
                pb.seq_id[i][0] = s;
            }
            CHECK(llama_decode(ctx_tgt, pb) == 0);
            CHECK(common_speculative_process(spec_par, pb));
            common_speculative_begin(spec_par, s, prompt_toks);
        }
        common_speculative_free(spec_par);
        llama_batch_free(pb);
    }

    // Verify non-mmap DSpine2 load (AUTO fallback when accelerator lacks mmap_support)
    // keeps Markov selector and shortlist tables in resident plain CPU heap buffers
    // (0 MiB ION/DMA-BUF and immune to MADV_RANDOM file-cache reclaim).
    {
        llama_model_params mp_nommap = llama_model_default_params();
        mp_nommap.n_gpu_layers = 0;
        mp_nommap.use_mmap     = false;
        mp_nommap.load_mode    = LLAMA_LOAD_MODE_NONE;
        llama_model * model_dft_nommap = llama_model_load_from_file(dft_path.c_str(), mp_nommap);
        CHECK(model_dft_nommap != nullptr);
        const ggml_tensor * host_tables[] = {
            model_dft_nommap->dflash_selector_prev,
            model_dft_nommap->dflash_selector_next,
            model_dft_nommap->dspine.shortlist_ids,
        };
        for (const ggml_tensor * t : host_tables) {
            CHECK(t != nullptr && t->buffer != nullptr && t->data != nullptr);
            CHECK(ggml_backend_buffer_is_host(t->buffer));
            CHECK(ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_buffer_type());
            CHECK(std::strcmp(ggml_backend_buffer_name(t->buffer), "CPU_Mapped") != 0);
        }
        llama_model_free(model_dft_nommap);
    }

    unsetenv("LLAMA_DSPINE_QSA_TOPK_TAP");

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("PASS test_speculative_dspine_init_and_lifecycle\n");
    std::fflush(stdout);
}

static void test_pure_qsa_null_buffer_set_input() {
    constexpr int32_t H       = 2048;
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_sl    = 64;
    constexpr int32_t K_pre   = 4;
    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) {
        sl_ids[i] = i * 3 + 1;
    }

    const std::string tgt_path = make_tmp_path("pure_qsa_nullbuf_tgt");
    const std::string dft_path = make_tmp_path("pure_qsa_nullbuf_dft");
    write_mini_target_gguf(tgt_path, n_vocab, H, 931, GGML_TYPE_F32, GGML_TYPE_F32, /*n_layer=*/ 2);
    const int32_t custom_tgt_lids[5] = { 0, 0, 0, 1, 1 };
    // Pure-QSA DSpine2 model: all gdn_modes == 0 -> t_gdn_bnd and t_gdn_s_ext[0..1] are created as
    // graph inputs but never referenced by any graph node, so gallocr leaves ->buffer == nullptr.
    write_clsm_dflash_gguf(dft_path, /*n_layer=*/ 2, { 0, 1 }, { -1, -1 }, { 0, 0 },
            n_vocab, n_sl, sl_ids, /*sel_rank=*/ 64, /*sel_topk=*/ 16, GGML_TYPE_F32,
            932, /*use_dotted_topk_key=*/ true, /*omit_topk_key=*/ false,
            nullptr, nullptr, custom_tgt_lids);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    std::mt19937 gen(933);
    auto rvec = [&](int64_t n, float stdv = 0.15f) {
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
    std::vector<std::vector<float>> qk(2), qv(2);
    for (int i = 0; i < 2; ++i) {
        qk[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
        qv[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
    }

    // Exercise both qsa_fa_mode == 1 (creates both t_qsa_mask and t_qsa_mask_f16; pure-QSA only
    // attaches t_qsa_mask_f16 so t_qsa_mask->buffer == nullptr!) and qsa_fa_mode == 0 (F32 mask).
    for (int fa_mode : { 1, 0 }) {
        setenv("LLAMA_DSPINE_QSA_FA", fa_mode == 1 ? "1" : "0", 1);

        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx = 64; ct_p.n_batch = 16; ct_p.n_ubatch = 16; ct_p.n_threads = 2; ct_p.n_threads_batch = 2;
        llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_p);

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx = 64; cd_p.n_batch = 16; cd_p.n_ubatch = 16; cd_p.n_threads = 2; cd_p.n_threads_batch = 2;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other = ctx_tgt;
        llama_context * ctx_dft = llama_init_from_model(model_dft, cd_p);
        CHECK(ctx_tgt != nullptr && ctx_dft != nullptr);

        llama_dspine_step_input inp = {};
        inp.anc_tok = 17;
        inp.anc_pos = 16;
        inp.seq_id  = 0;
        inp.valid_prev = true;
        inp.h_prev = h_prev.data();
        inp.aux_prev = aux_prev.data();
        inp.gdn_bnd_34 = bnd34.data();
        inp.gdn_bnd_38 = bnd38.data();
        inp.gdn_bnd_valid[0] = inp.gdn_bnd_valid[1] = inp.gdn_bnd_valid[2] = 1;
        inp.use_ext_clsm = true;
        inp.qsa_n_kv = K_pre;
        for (int i = 0; i < 2; ++i) {
            inp.qsa_k_ext[i] = qk[i].data();
            inp.qsa_v_ext[i] = qv[i].data();
        }
        // Supply non-null gdn_s_ext -> has_gdn=true creates t_gdn_s_ext[0..1] with ->buffer == nullptr.
        inp.gdn_s_ext[0] = gdn34.data();
        inp.gdn_s_ext[1] = gdn38.data();

        std::vector<llama_token> toks(7, -1);
        // Call 1: fresh graph build; Call 2: cached graph reuse (can_reuse == true).
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, toks.data(), 7) == 7);
        size_t n_p = 0;
        const float * p = llama_dspine_get_last_probs(ctx_dft, &n_p);
        CHECK(p != nullptr && n_p == 7);
        for (size_t i = 0; i < 7; ++i) {
            CHECK(std::isfinite(p[i]) && p[i] >= 0.0f && p[i] <= 1.0f);
        }

        inp.anc_pos = 17;
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, toks.data(), 7) == 7);

        // Also exercise valid_prev=false (zero-fill branch for t_gdn_s_ext) with null ->buffer.
        inp.valid_prev = false;
        inp.anc_pos = 18;
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, toks.data(), 7) == 7);

        llama_free(ctx_dft);
        llama_free(ctx_tgt);
    }
    unsetenv("LLAMA_DSPINE_QSA_FA");

    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] pure_qsa_null_buffer_set_input: fa_mode=1 & fa_mode=0 with null t_qsa_mask/t_gdn_s_ext/t_gdn_bnd buffers\n");
    std::fflush(stdout);
}

static void test_speculative_dspine_ngram_prematch() {
    constexpr int32_t H       = 2048;
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_sl    = 64;
    constexpr int32_t K_pre   = 4;
    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) {
        sl_ids[i] = i * 3 + 1;
    }

    const std::string tgt_path = make_tmp_path("spec_ngram_tgt");
    const std::string dft_path = make_tmp_path("spec_ngram_dft");
    write_mini_target_gguf(tgt_path, n_vocab, H, 941, GGML_TYPE_F32, GGML_TYPE_F32, /*n_layer=*/ 2);
    const int32_t custom_tgt_lids[5] = { 0, 0, 0, 1, 1 };
    write_clsm_dflash_gguf(dft_path, /*n_layer=*/ 2, { 0, 1 }, { 0, 1 }, { 0, 0 },
            n_vocab, n_sl, sl_ids, /*sel_rank=*/ 64, /*sel_topk=*/ 16, GGML_TYPE_F32,
            942, /*use_dotted_topk_key=*/ true, /*omit_topk_key=*/ false,
            nullptr, nullptr, custom_tgt_lids);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx = 64; ct_p.n_batch = 32; ct_p.n_ubatch = 32; ct_p.n_seq_max = 1;
    ct_p.n_threads = 2; ct_p.n_threads_batch = 2;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_p);

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx = 64; cd_p.n_batch = 32; cd_p.n_ubatch = 32; cd_p.n_seq_max = 1;
    cd_p.n_threads = 2; cd_p.n_threads_batch = 2;
    cd_p.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cd_p);
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr);

    setenv("LLAMA_DSPINE_QSA_TOPK_TAP", "0", 1);
    setenv("LLAMA_SPEC_NGRAM_PREMATCH", "1", 1);
    setenv("LLAMA_SPEC_NGRAM_MIN", "4", 1);
    setenv("LLAMA_SPEC_NGRAM_MIN_DRAFT", "2", 1);
    setenv("LLAMA_SPEC_NGRAM_COOLDOWN", "2", 1);
    setenv("LLAMA_SPEC_NGRAM_UNIQUE", "1", 1);

    common_params_speculative sp{};
    sp.types                = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
    sp.draft.ctx_tgt        = ctx_tgt;
    sp.draft.ctx_dft        = ctx_dft;
    sp.draft.mparams.path   = dft_path;
    sp.draft.n_max          = 4;
    sp.draft.n_max_explicit = true;

    common_speculative * spec = common_speculative_init(sp, /*n_seq=*/ 1);
    CHECK(spec != nullptr);

    // Unambiguous prompt containing repeating 4-gram [10, 11, 12, 13] -> [14, 15, 16, 17].
    const llama_tokens prompt = {
        10, 11, 12, 13, 14, 15, 16, 17,
        50, 51, 52, 53,
        10, 11, 12
    };
    llama_batch pb = llama_batch_init(32, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        pb.token[i]     = prompt[i];
        pb.pos[i]       = (llama_pos) i;
        pb.n_seq_id[i]  = 1;
        pb.seq_id[i][0] = 0;
        pb.logits[i]    = (i + 1 == prompt.size()) ? 1 : 0;
    }
    pb.n_tokens = (int32_t) prompt.size();
    CHECK(llama_decode(ctx_tgt, pb) == 0);
    CHECK(common_speculative_process(spec, pb));
    common_speculative_begin(spec, 0, prompt);

    // Step 1: N-gram pre-match MUST hit and skip llama_dspine_draft_step completely
    // (calling live llama_dspine_draft_step on this non-hybrid mini target would assert).
    llama_tokens draft_out;
    {
        auto & dp   = common_speculative_get_draft_params(spec, 0);
        dp.drafting = true;
        dp.n_max    = 4;
        dp.n_past   = (llama_pos) prompt.size();
        dp.id_last  = 13;
        dp.prompt   = &prompt;
        dp.result   = &draft_out;
        common_speculative_draft(spec);
    }
    CHECK(draft_out == (llama_tokens{ 14, 15, 16, 17 }));

    // Verify batch runs on target and process() still updates draft-dspine GDN boundary ring state.
    common_speculative_set_verified(spec, 0, (uint16_t) draft_out.size());
    llama_batch vb = llama_batch_init(16, 0, 1);
    const llama_tokens verify_toks = { 13, 14, 15, 16, 17 };
    for (size_t i = 0; i < verify_toks.size(); ++i) {
        vb.token[i]     = verify_toks[i];
        vb.pos[i]       = (llama_pos) (prompt.size() + i);
        vb.n_seq_id[i]  = 1;
        vb.seq_id[i][0] = 0;
        vb.logits[i]    = 1;
    }
    vb.n_tokens = (int32_t) verify_toks.size();
    CHECK(llama_decode(ctx_tgt, vb) == 0);
    CHECK(common_speculative_process(spec, vb));
    common_speculative_accept(spec, 0, 4);

    // Step 2: 0-accept rejection sets cooldown, then begin(0, prompt) resets cooldown cleanly
    // so the exact same suffix hits immediately on the fresh request.
    {
        draft_out.clear();
        auto & dp   = common_speculative_get_draft_params(spec, 0);
        dp.drafting = true;
        dp.n_max    = 3;
        dp.n_past   = (llama_pos) prompt.size();
        dp.id_last  = 13;
        dp.prompt   = &prompt;
        dp.result   = &draft_out;
        common_speculative_draft(spec);
    }
    CHECK(draft_out == (llama_tokens{ 14, 15, 16 }));
    common_speculative_set_verified(spec, 0, 3);
    common_speculative_accept(spec, 0, 0); // 0-accept -> cooldown + reject_sig

    // Fresh request via begin() clears cooldown & reject_ring -> immediate N-gram hit again.
    common_speculative_begin(spec, 0, prompt);
    {
        draft_out.clear();
        auto & dp   = common_speculative_get_draft_params(spec, 0);
        dp.drafting = true;
        dp.n_max    = 2;
        dp.n_past   = (llama_pos) prompt.size();
        dp.id_last  = 13;
        dp.prompt   = &prompt;
        dp.result   = &draft_out;
        common_speculative_draft(spec);
    }
    CHECK(draft_out == (llama_tokens{ 14, 15 }));
    // Empty verify (n_verified = 0) clears pending ngram state safely.
    common_speculative_set_verified(spec, 0, 0);
    common_speculative_accept(spec, 0, 0);

    // Subsequent neural llama_dspine_draft_step on ctx_dft resumes cleanly after N-gram steps.
    {
        std::mt19937 gen(943);
        auto rvec = [&](int64_t n, float stdv = 0.15f) {
            std::normal_distribution<float> d(0.0f, stdv);
            std::vector<float> v((size_t) n);
            for (float & x : v) x = d(gen);
            return v;
        };
        auto h_prev   = rvec(H);
        auto aux_prev = rvec(5 * H);
        auto bnd34    = rvec(3 * H);
        auto bnd38    = rvec(3 * H);
        std::vector<std::vector<float>> qk(2), qv(2);
        for (int i = 0; i < 2; ++i) {
            qk[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
            qv[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
        }
        llama_dspine_step_input inp = {};
        inp.anc_tok = 17;
        inp.anc_pos = (llama_pos) (prompt.size() + verify_toks.size());
        inp.seq_id  = 0;
        inp.valid_prev = true;
        inp.h_prev = h_prev.data();
        inp.aux_prev = aux_prev.data();
        inp.gdn_bnd_34 = bnd34.data();
        inp.gdn_bnd_38 = bnd38.data();
        inp.gdn_bnd_valid[0] = inp.gdn_bnd_valid[1] = inp.gdn_bnd_valid[2] = 1;
        inp.use_ext_clsm = true;
        inp.qsa_n_kv = K_pre;
        for (int i = 0; i < 2; ++i) {
            inp.qsa_k_ext[i] = qk[i].data();
            inp.qsa_v_ext[i] = qv[i].data();
        }
        std::vector<llama_token> neural_out(7, -1);
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, neural_out.data(), 7) == 7);
    }

    common_speculative_print_stats(spec);
    common_speculative_free(spec);
    llama_batch_free(vb);
    llama_batch_free(pb);

    unsetenv("LLAMA_DSPINE_QSA_TOPK_TAP");
    unsetenv("LLAMA_SPEC_NGRAM_PREMATCH");
    unsetenv("LLAMA_SPEC_NGRAM_MIN");
    unsetenv("LLAMA_SPEC_NGRAM_MIN_DRAFT");
    unsetenv("LLAMA_SPEC_NGRAM_COOLDOWN");
    unsetenv("LLAMA_SPEC_NGRAM_UNIQUE");

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] speculative_dspine_ngram_prematch: hit skips neural draft, process_rows preserves state, cooldown/reset & neural resume ok\n");
    std::fflush(stdout);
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

// Exact standalone PyTorch-matching FP32 reference for MiniTail-GRU + lm_head Top-K reranker
// (supports both Pure MiniTail and Hybrid MiniTail + Markov / Prefix-Recurrent Selector).
static std::vector<llama_token> reference_minitail_walk(
        const llama_model * model_dft,
        const llama_model * model_tgt,
        const float * h_raw,      // [B, H]
        const float * p1_logits,  // [B, V_head]
        int32_t B,
        int32_t H,
        int32_t V_head,
        const std::vector<int32_t> * sl_ids, // nullptr when using full shared target lm_head
        int32_t top_k,
        llama_token anc_tok,
        bool hybrid_markov,
        int32_t markov_rank,
        const std::vector<float> * decay_logits,
        std::vector<float> * out_probs,
        std::vector<float> * out_all_scores = nullptr) {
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
    auto matvec = [&](const ggml_tensor * w, const std::vector<float> & x, const std::vector<float> * bias) {
        const int32_t n_in  = (int32_t) w->ne[0];
        const int32_t n_out = (int32_t) w->ne[1];
        CHECK((int32_t) x.size() == n_in);
        std::vector<float> y(n_out, 0.0f);
        for (int32_t r = 0; r < n_out; ++r) {
            auto wrow = deq_row(w, r);
            double s = bias ? (double) (*bias)[r] : 0.0;
            for (int32_t c = 0; c < n_in; ++c) {
                s += (double) wrow[c] * (double) x[c];
            }
            y[r] = (float) s;
        }
        return y;
    };
    auto rmsnorm = [&](const std::vector<float> & x, const std::vector<float> & w) {
        const int32_t n = (int32_t) x.size();
        double ss = 0.0;
        for (int32_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
        const float inv = 1.0f / std::sqrt((float) (ss / (double) n) + 1.0e-6f);
        std::vector<float> out(n);
        for (int32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
        return out;
    };

    const auto & ds = model_dft->dspine;
    const int32_t d_mt = (int32_t) model_dft->hparams.dspine_minitail_dim;
    const auto in_norm  = deq_row(ds.minitail_in_norm,  0);
    const auto out_norm = deq_row(ds.minitail_out_norm, 0);
    const auto ih_b     = deq_row(ds.minitail_gru_ih_b, 0);
    const auto hh_b     = deq_row(ds.minitail_gru_hh_b, 0);
    const float alpha   = deq_row(ds.minitail_alpha, 0)[0];
    const ggml_tensor * lm_head = (model_dft->output != nullptr) ? model_dft->output : model_tgt->output;

    std::vector<float> decay;
    if (hybrid_markov && decay_logits != nullptr) {
        decay.resize(markov_rank);
        for (int32_t r = 0; r < markov_rank; ++r) {
            decay[r] = 1.0f / (1.0f + std::exp(-(*decay_logits)[r]));
        }
    }
    std::vector<float> prefix_state(hybrid_markov ? markov_rank : 0, 0.0f);
    std::vector<float> h_gru(d_mt, 0.0f);
    std::vector<llama_token> preds(B, -1);
    if (out_probs != nullptr) {
        out_probs->assign(B, 1.0f);
    }
    if (out_all_scores != nullptr) {
        out_all_scores->assign((size_t) B * (size_t) V_head, -1e30f);
    }

    llama_token prev = anc_tok;
    for (int32_t pos = 0; pos < B; ++pos) {
        std::vector<int32_t> idx(V_head);
        for (int32_t i = 0; i < V_head; ++i) idx[i] = i;
        const float * lrow = p1_logits + (size_t) pos * (size_t) V_head;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                [&](int32_t a, int32_t b) { return lrow[a] > lrow[b]; });

        std::vector<float> h_s(h_raw + (size_t) pos * (size_t) H, h_raw + (size_t) (pos + 1) * (size_t) H);
        auto e_prev = deq_row(model_tgt->tok_embd, (int32_t) prev);
        auto hp = matvec(ds.minitail_h_proj, h_s, nullptr);
        auto ep = matvec(ds.minitail_emb_proj, e_prev, nullptr);
        std::vector<float> sum_he(d_mt);
        for (int32_t i = 0; i < d_mt; ++i) sum_he[i] = hp[i] + ep[i];
        auto x_s = rmsnorm(sum_he, in_norm);

        auto ih = matvec(ds.minitail_gru_ih_w, x_s, &ih_b);
        auto hh = matvec(ds.minitail_gru_hh_w, h_gru, &hh_b);
        for (int32_t i = 0; i < d_mt; ++i) {
            const float r = 1.0f / (1.0f + std::exp(-(ih[i] + hh[i])));
            const float z = 1.0f / (1.0f + std::exp(-(ih[d_mt + i] + hh[d_mt + i])));
            const float n = std::tanh(ih[2 * d_mt + i] + r * hh[2 * d_mt + i]);
            h_gru[i] = (1.0f - z) * n + z * h_gru[i];
        }
        auto h_out_n = rmsnorm(h_gru, out_norm);
        auto u_s = matvec(ds.minitail_out_proj, h_out_n, nullptr);

        std::vector<float> cond;
        if (hybrid_markov) {
            auto gate = matvec(model_dft->dflash_selector_hidden, h_s, nullptr);
            auto p_emb = deq_row(model_dft->dflash_selector_prev, (int32_t) prev);
            const float * state_vec = p_emb.data();
            if (!decay.empty()) {
                if (pos == 0) {
                    prefix_state = p_emb;
                } else {
                    for (int32_t r = 0; r < markov_rank; ++r) {
                        prefix_state[r] = decay[r] * prefix_state[r] + (1.0f - decay[r]) * p_emb[r];
                    }
                }
                state_vec = prefix_state.data();
            }
            cond.resize(markov_rank);
            for (int32_t r = 0; r < markov_rank; ++r) cond[r] = state_vec[r] * gate[r];
        }

        int32_t best_k = 0;
        float best_sc = -1e30f;
        std::vector<float> sc_vec(top_k, 0.0f);
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t local_id = idx[k];
            const int32_t gid = sl_ids ? (*sl_ids)[local_id] : local_id;
            auto lm_row = deq_row(lm_head, local_id);
            double dot = 0.0;
            for (int32_t d = 0; d < H; ++d) dot += (double) lm_row[d] * (double) u_s[d];
            float sc = lrow[local_id] + alpha * (float) dot;
            if (hybrid_markov) {
                auto s_emb = deq_row(model_dft->dflash_selector_next, gid);
                double mdot = 0.0;
                for (int32_t r = 0; r < markov_rank; ++r) mdot += (double) s_emb[r] * (double) cond[r];
                sc += (float) mdot;
            }
            sc_vec[k] = sc;
            if (out_all_scores != nullptr) {
                (*out_all_scores)[(size_t) pos * (size_t) V_head + (size_t) local_id] = sc;
            }
            if (k == 0 || sc > best_sc) {
                best_sc = sc;
                best_k = k;
            }
        }
        if (out_probs != nullptr) {
            float sum_exp = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                const float diff = sc_vec[k] - best_sc;
                if (diff > -80.0f) sum_exp += std::exp(diff);
            }
            (*out_probs)[pos] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;
        }
        prev = sl_ids ? (*sl_ids)[idx[best_k]] : idx[best_k];
        preds[pos] = prev;
    }
    return preds;
}

static void run_minitail_case(
        const char * label,
        const minitail_test_cfg & mt_cfg,
        ggml_type tok_embd_qtype,
        ggml_type tgt_out_qtype,
        bool use_prefix_recurrent,
        uint32_t seed,
        float max_prob_tol,
        bool run_bench = false) {
    constexpr int32_t H = 2048;
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_sl = 64;
    constexpr int32_t K_pre = 16;
    constexpr int32_t sel_rank = 64;
    const std::vector<int32_t> qsa_layers = { 23, 35, 39 };
    const std::vector<int32_t> gdn_layers = { -1, 34, 38 };
    const std::vector<int32_t> gdn_modes  = {  0,  2,  2 };

    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = i * 3 + 5;

    std::vector<float> decay_logits;
    if (mt_cfg.include_markov && use_prefix_recurrent) {
        std::mt19937 dgen(seed + 777);
        std::uniform_real_distribution<float> ddis(-1.0f, 2.5f);
        decay_logits.resize(sel_rank);
        for (int32_t r = 0; r < sel_rank; ++r) decay_logits[r] = ddis(dgen);
    }

    const std::string tgt_path = make_tmp_path(std::string(label) + "_tgt");
    const std::string dft_path = make_tmp_path(std::string(label) + "_dft");
    write_mini_target_gguf(tgt_path, n_vocab, H, seed, tok_embd_qtype, tgt_out_qtype);
    write_clsm_dflash_gguf(dft_path, 3, qsa_layers, gdn_layers, gdn_modes,
            n_vocab, n_sl, sl_ids, sel_rank, mt_cfg.top_k, mt_cfg.markov_qtype, seed + 23,
            /*use_dotted_topk_key=*/ true, /*omit_topk_key=*/ false,
            (mt_cfg.include_markov && use_prefix_recurrent) ? &decay_logits : nullptr,
            &mt_cfg);

    unsetenv("LLAMA_DSPINE_SEL_TOPK");
    unsetenv("LLAMA_DSPINE_NO_MINITAIL");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);
    CHECK(llama_model_is_dspine(model_dft));
    CHECK(llama_model_dspine_has_minitail(model_dft));
    CHECK(llama_model_dspine_has_selector(model_dft));
    CHECK(model_dft->hparams.dspine_minitail_type == LLAMA_DSPINE_MINITAIL_TYPE_GRU);
    CHECK((int32_t) model_dft->hparams.dspine_minitail_dim == mt_cfg.dim);
    CHECK((int32_t) model_dft->hparams.dspine_minitail_top_k == mt_cfg.top_k);

    if (!mt_cfg.include_markov) {
        // Pure MiniTail: 0 MiB Markov RAM
        CHECK(model_dft->dflash_selector_hidden == nullptr);
        CHECK(model_dft->dflash_selector_prev == nullptr);
        CHECK(model_dft->dflash_selector_next == nullptr);
    }
    if (!mt_cfg.use_shortlist) {
        CHECK(model_dft->dspine.shortlist_ids == nullptr);
        CHECK(model_dft->output == nullptr);
    }

    // All 10 MiniTail tensors MUST reside on host CPU RAM (0 MiB HTP0 ION, zero opaque repack)
    const ggml_tensor * mt_tensors[10] = {
        model_dft->dspine.minitail_h_proj,   model_dft->dspine.minitail_emb_proj,
        model_dft->dspine.minitail_in_norm,  model_dft->dspine.minitail_gru_ih_w,
        model_dft->dspine.minitail_gru_ih_b, model_dft->dspine.minitail_gru_hh_w,
        model_dft->dspine.minitail_gru_hh_b, model_dft->dspine.minitail_out_norm,
        model_dft->dspine.minitail_out_proj, model_dft->dspine.minitail_alpha,
    };
    for (const ggml_tensor * t : mt_tensors) {
        CHECK(t != nullptr && t->data != nullptr && t->extra == nullptr);
        CHECK(t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer));
    }

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx = 64; ct_p.n_batch = 16; ct_p.n_ubatch = 16; ct_p.n_threads = 4; ct_p.n_threads_batch = 4;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_p);

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx = 64; cd_p.n_batch = 16; cd_p.n_ubatch = 16; cd_p.n_threads = 4; cd_p.n_threads_batch = 4;
    cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cd_p.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cd_p);
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr);
    CHECK(llama_dspine_warmup(ctx_dft));
    CHECK(ctx_dft->dspine_step().t_tok_embd_dev == nullptr);
    CHECK(ctx_dft->dspine_step().t_lm_core == nullptr);

    std::mt19937 gen(seed + 199);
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
    std::vector<std::vector<float>> qk(3), qv(3);
    for (int i = 0; i < 3; ++i) {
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
    for (int i = 0; i < 3; ++i) {
        inp.qsa_k_ext[i] = qk[i].data();
        inp.qsa_v_ext[i] = qv[i].data();
    }
    inp.gdn_s_ext[0] = gdn34.data();
    inp.gdn_s_ext[1] = gdn38.data();

    // 1. Unary Pass-1 baseline (no_selector = true) + capture exact h_raw and p1_logits
    inp.no_selector = true;
    inp.capture_debug = true;
    std::vector<llama_token> u_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, u_toks.data(), 7) == 7);

    const int32_t V_head = mt_cfg.use_shortlist ? n_sl : n_vocab;
    size_t n_h = 0, n_l = 0;
    const float * h_raw = llama_dspine_get_debug_h_raw(ctx_dft, &n_h);
    const float * p1_l  = llama_dspine_get_debug_p1_logits(ctx_dft, &n_l);
    CHECK(h_raw != nullptr && n_h == (size_t) (7 * H));
    CHECK(p1_l  != nullptr && n_l == (size_t) (7 * V_head));

    // 2. MiniTail (Pure or Hybrid) walk
    inp.no_selector = false;
    inp.capture_debug = false;
    std::vector<llama_token> mt_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, mt_toks.data(), 7) == 7);

    std::vector<float> ref_probs;
    std::vector<float> ref_scores;
    auto ref_toks = reference_minitail_walk(model_dft, model_tgt, h_raw, p1_l, 7, H, V_head,
            mt_cfg.use_shortlist ? &sl_ids : nullptr,
            mt_cfg.top_k, inp.anc_tok, mt_cfg.include_markov, sel_rank,
            (mt_cfg.include_markov && use_prefix_recurrent) ? &decay_logits : nullptr,
            &ref_probs, &ref_scores);

    size_t n_probs = 0;
    const float * got_probs = llama_dspine_get_last_probs(ctx_dft, &n_probs);
    CHECK(got_probs != nullptr && n_probs == 7);

    // Verify logit score parity on the final walk slot (all top_k candidates matched by local_id)
    const auto & last_scores = ctx_dft->dspine_step().sel_scores_buf;
    const auto & last_locals = ctx_dft->dspine_step().mt_local_cands_buf;
    CHECK((int32_t) last_scores.size() == mt_cfg.top_k);
    CHECK((int32_t) last_locals.size() == mt_cfg.top_k);
    float max_sc_diff = 0.0f;
    for (int32_t k = 0; k < mt_cfg.top_k; ++k) {
        const float ref_sc = ref_scores[6 * V_head + last_locals[k]];
        CHECK(ref_sc > -1e29f);
        const float sd = std::fabs(last_scores[k] - ref_sc);
        max_sc_diff = std::max(max_sc_diff, sd);
    }
    const float score_tol = (mt_cfg.w_qtype == GGML_TYPE_F32 && mt_cfg.lm_head_qtype == GGML_TYPE_F32 &&
                             (mt_cfg.use_shortlist || tgt_out_qtype == GGML_TYPE_F32)) ? 1e-4f : 5e-2f;
    if (!(max_sc_diff < score_tol)) {
        std::fprintf(stderr, "[%s] max_sc_diff=%.6g >= score_tol=%.6g\n", label, (double) max_sc_diff, (double) score_tol);
    }
    CHECK(max_sc_diff < score_tol);

    float max_p_diff = 0.0f;
    bool any_override = false;
    for (int pos = 0; pos < 7; ++pos) {
        if (mt_toks[pos] != u_toks[pos]) any_override = true;
        CHECK(std::isfinite(got_probs[pos]) && got_probs[pos] > 0.0f && got_probs[pos] <= 1.0f);
        const float pd = std::fabs(got_probs[pos] - ref_probs[pos]);
        max_p_diff = std::max(max_p_diff, pd);
        if (mt_cfg.w_qtype == GGML_TYPE_F32 && mt_cfg.lm_head_qtype == GGML_TYPE_F32 &&
            (mt_cfg.use_shortlist || tgt_out_qtype == GGML_TYPE_F32)) {
            CHECK(mt_toks[pos] == ref_toks[pos]);
        }
        CHECK(pd < max_prob_tol);
    }
    // For quantized vec_dot (Q8_0/Q4_0/Q6_K/F16), verify tokens match too (with strong alpha margins)
    int32_t tok_matches = 0;
    for (int pos = 0; pos < 7; ++pos) {
        if (mt_toks[pos] == ref_toks[pos]) tok_matches++;
    }
    CHECK(tok_matches == 7);
    CHECK(any_override);

    // 3. Early walk truncation (max_out = 4) matches exact prefix of full 7-slot walk
    std::vector<llama_token> mt_toks4(4, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, mt_toks4.data(), 4) == 4);
    size_t n_probs4 = 0;
    const float * got_probs4 = llama_dspine_get_last_probs(ctx_dft, &n_probs4);
    CHECK(got_probs4 != nullptr && n_probs4 == 4);
    for (int pos = 0; pos < 4; ++pos) {
        CHECK(mt_toks4[pos] == mt_toks[pos]);
        CHECK(std::fabs(got_probs4[pos] - ref_probs[pos]) < max_prob_tol);
    }

    // 4. Optional ARM64/host microbenchmark of MiniTail-GRU x lm_head walk latency
    double avg_mt_us = 0.0;
    if (run_bench) {
        const int n_iters = 20;
        const int64_t calls0 = ctx_dft->dspine_step().mt_walk_calls;
        const int64_t us0    = ctx_dft->dspine_step().mt_walk_us;
        for (int it = 0; it < n_iters; ++it) {
            CHECK(llama_dspine_draft_step(ctx_dft, &inp, mt_toks.data(), 7) == 7);
        }
        const int64_t d_calls = ctx_dft->dspine_step().mt_walk_calls - calls0;
        const int64_t d_us    = ctx_dft->dspine_step().mt_walk_us - us0;
        avg_mt_us = d_calls > 0 ? (double) d_us / (double) d_calls : 0.0;
    }

    // 5. Verify LLAMA_DSPINE_NO_MINITAIL=1 ablation bypass cleanly falls back (to Markov in hybrid, unary in pure)
    {
        setenv("LLAMA_DSPINE_NO_MINITAIL", "1", 1);
        llama_context * ctx_nomt = llama_init_from_model(model_dft, cd_p);
        CHECK(ctx_nomt != nullptr);
        std::vector<llama_token> nomt_toks(7, -1);
        CHECK(llama_dspine_draft_step(ctx_nomt, &inp, nomt_toks.data(), 7) == 7);
        if (!mt_cfg.include_markov) {
            for (int pos = 0; pos < 7; ++pos) CHECK(nomt_toks[pos] == u_toks[pos]);
        } else {
            auto ref_mk = reference_selector_walk(model_dft, h_raw, p1_l, 7, H, n_sl, sl_ids,
                    mt_cfg.top_k, sel_rank, inp.anc_tok,
                    use_prefix_recurrent ? &decay_logits : nullptr);
            for (int pos = 0; pos < 7; ++pos) CHECK(nomt_toks[pos] == ref_mk[pos]);
        }
        llama_free(ctx_nomt);
        unsetenv("LLAMA_DSPINE_NO_MINITAIL");
    }

    if (run_bench) {
        std::printf("[PASS] %s (mode=%s, d_mt=%d, top_k=%d, w=%s, lm=%s, emb=%s): 7/7 exact, max_sc_diff=%.2e, max_prob_diff=%.2e, avg_minitail_us=%.1f us\n",
                label, mt_cfg.include_markov ? "hybrid" : "pure", mt_cfg.dim, mt_cfg.top_k,
                ggml_type_name(mt_cfg.w_qtype),
                ggml_type_name(mt_cfg.use_shortlist ? mt_cfg.lm_head_qtype : tgt_out_qtype),
                ggml_type_name(tok_embd_qtype),
                (double) max_sc_diff, (double) max_p_diff, avg_mt_us);
    } else {
        std::printf("[PASS] %s (mode=%s, d_mt=%d, top_k=%d, w=%s, lm=%s, emb=%s): 7/7 exact, max_sc_diff=%.2e, max_prob_diff=%.2e, trunc4=exact, bypass=exact\n",
                label, mt_cfg.include_markov ? "hybrid" : "pure", mt_cfg.dim, mt_cfg.top_k,
                ggml_type_name(mt_cfg.w_qtype),
                ggml_type_name(mt_cfg.use_shortlist ? mt_cfg.lm_head_qtype : tgt_out_qtype),
                ggml_type_name(tok_embd_qtype),
                (double) max_sc_diff, (double) max_p_diff);
    }
    std::fflush(stdout);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
}

static void test_dspine_graph_fusion_topology() {
    constexpr int32_t H = 2048;
    constexpr int32_t n_layer = 5;
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_sl = 64;
    constexpr int32_t sel_rank = 64;
    constexpr int32_t sel_topk = 16;
    constexpr int32_t K_pre = 16;

    const std::vector<int32_t> qsa_layers = { 23, 27, 31, 35, 39 };
    const std::vector<int32_t> gdn_layers = { -1, -1, 34, 34, 38 };
    const std::vector<int32_t> gdn_modes  = {  0,  0,  1,  2,  2 };

    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = i * 3 + 5;

    const std::string tgt_path = make_tmp_path("fusion_topo_tgt");
    const std::string dft_path = make_tmp_path("fusion_topo_dft");
    write_mini_target_gguf(tgt_path, n_vocab, H, 911);
    write_clsm_dflash_gguf(dft_path, n_layer, qsa_layers, gdn_layers, gdn_modes,
            n_vocab, n_sl, sl_ids, sel_rank, sel_topk, GGML_TYPE_F32, 929);

    unsetenv("LLAMA_DSPINE_SEL_TOPK");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    struct eval_rec {
        const ggml_tensor * node;
        ggml_op             op;
        const ggml_tensor * src0;
        const ggml_tensor * src1;
        int32_t             glu_op;
        int32_t             unary_op;
    };
    struct trace_state {
        bool                  recording = false;
        std::vector<eval_rec> ops;
    };
    trace_state tr;

    auto trace_cb = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
        auto * st = static_cast<trace_state *>(ud);
        auto is_empty_op = [](ggml_op op) -> bool {
            return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW ||
                   op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
        };
        if (ask && st && st->recording && t != nullptr && !is_empty_op(t->op)) {
            eval_rec r{};
            r.node     = t;
            r.op       = t->op;
            r.src0     = t->src[0];
            r.src1     = t->src[1];
            r.glu_op   = (t->op == GGML_OP_GLU)   ? (int32_t) ggml_get_glu_op(t)   : -1;
            r.unary_op = (t->op == GGML_OP_UNARY) ? (int32_t) ggml_get_unary_op(t) : -1;
            st->ops.push_back(r);
        }
        return false;
    };

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx = 64; ct_p.n_batch = 16; ct_p.n_ubatch = 16; ct_p.n_threads = 4; ct_p.n_threads_batch = 4;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_p);

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx = 64; cd_p.n_batch = 16; cd_p.n_ubatch = 16; cd_p.n_threads = 4; cd_p.n_threads_batch = 4;
    cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cd_p.ctx_other = ctx_tgt;
    cd_p.cb_eval = trace_cb;
    cd_p.cb_eval_user_data = &tr;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cd_p);
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr);
    CHECK(llama_dspine_warmup(ctx_dft));

    std::mt19937 gen(991);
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
    inp.anc_tok = 19;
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

    auto base_tensor = [](const ggml_tensor * t) -> const ggml_tensor * {
        while (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };

    // Capture debug h_raw / p1_logits once for numerical reference parity
    inp.no_selector = true;
    inp.capture_debug = true;
    std::vector<llama_token> u_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, u_toks.data(), 7) == 7);
    size_t n_h = 0, n_l = 0;
    const float * h_raw_ptr = llama_dspine_get_debug_h_raw(ctx_dft, &n_h);
    const float * p1_l_ptr  = llama_dspine_get_debug_p1_logits(ctx_dft, &n_l);
    CHECK(h_raw_ptr != nullptr && n_h == (size_t) (7 * H));
    CHECK(p1_l_ptr  != nullptr && n_l == (size_t) (7 * n_sl));
    std::vector<float> h_raw_ref(h_raw_ptr, h_raw_ptr + n_h);
    std::vector<float> p1_l_ref(p1_l_ptr, p1_l_ptr + n_l);
    auto ref_s = reference_selector_walk(model_dft, h_raw_ref.data(), p1_l_ref.data(), 7, H, n_sl, sl_ids,
            sel_topk, sel_rank, inp.anc_tok);

    // Inspect both HMX-sized (B=7) and HVX-sized (B=2) selector graphs
    for (int32_t max_out : { 7, 2 }) {
        tr.ops.clear();
        tr.recording = true;
        inp.no_selector = false;
        inp.capture_debug = false;
        std::vector<llama_token> s_toks((size_t) max_out, -1);
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, s_toks.data(), max_out) == max_out);
        tr.recording = false;

        for (int32_t p = 0; p < max_out; ++p) {
            CHECK(s_toks[(size_t) p] == ref_s[(size_t) p]);
        }

        const auto & ops = tr.ops;
        CHECK(!ops.empty());

        // 1. Every layer emits canonical SwiGLU: MUL_MAT(gate) -> MUL_MAT(up) -> GLU(SWIGLU, gate, up) -> MUL_MAT(down)
        int ffn_swiglu_matched = 0;
        for (int li = 0; li < n_layer; ++li) {
            const auto & layer = model_dft->layers[li];
            bool found = false;
            for (size_t i = 0; i + 3 < ops.size(); ++i) {
                if (ops[i].op == GGML_OP_MUL_MAT && ops[i].src0 == layer.ffn_gate) {
                    CHECK(ops[i + 1].op == GGML_OP_MUL_MAT && ops[i + 1].src0 == layer.ffn_up);
                    CHECK(ops[i + 1].src1 == ops[i].src1);
                    CHECK(ops[i + 2].op == GGML_OP_GLU && ops[i + 2].glu_op == (int32_t) GGML_GLU_OP_SWIGLU);
                    CHECK(ops[i + 2].src0 == ops[i].node && ops[i + 2].src1 == ops[i + 1].node);
                    CHECK(ops[i + 3].op == GGML_OP_MUL_MAT && ops[i + 3].src0 == layer.ffn_down);
                    CHECK(ops[i + 3].src1 == ops[i + 2].node);
                    found = true;
                    break;
                }
            }
            CHECK(found);
            ffn_swiglu_matched++;
        }
        CHECK(ffn_swiglu_matched == n_layer);

        // 2. Coalesced hn_conv fan-out matmuls + GDN_GATE_BETA_PREP + RMS_NORM_MUL_SIGMOID + unbroken QSA chains
        int gdn_gate_beta_matched = 0;
        int gdn_rms_sig_matched   = 0;
        int q_rope_scale_matched  = 0;
        int k_rope_matched        = 0;
        for (int li = 0; li < n_layer; ++li) {
            const auto & layer = model_dft->layers[li];
            const auto & dl    = layer.dspine;

            // 2a. hn_conv fan-out adjacency
            const ggml_tensor * z_lin_node = nullptr;
            const ggml_tensor * a_lin_node = nullptr;
            const ggml_tensor * b_lin_node = nullptr;
            bool found_wq = false;
            for (size_t i = 0; i + 2 < ops.size(); ++i) {
                if (ops[i].op == GGML_OP_MUL_MAT && ops[i].src0 == layer.wq) {
                    const ggml_tensor * hn_conv = ops[i].src1;
                    CHECK(ops[i + 1].op == GGML_OP_MUL_MAT && ops[i + 1].src0 == layer.wk && ops[i + 1].src1 == hn_conv);
                    CHECK(ops[i + 2].op == GGML_OP_MUL_MAT && ops[i + 2].src0 == layer.wv && ops[i + 2].src1 == hn_conv);
                    if (gdn_modes[li] > 0) {
                        CHECK(i + 4 < ops.size());
                        CHECK(ops[i + 3].op == GGML_OP_MUL_MAT && ops[i + 3].src0 == dl.gdn_in_proj_z && ops[i + 3].src1 == hn_conv);
                        CHECK(ops[i + 4].op == GGML_OP_MUL_MAT && ops[i + 4].src0 == dl.clsm_h_down   && ops[i + 4].src1 == hn_conv);
                        z_lin_node = ops[i + 3].node;
                    }
                    if (gdn_modes[li] == 2) {
                        CHECK(i + 6 < ops.size());
                        CHECK(ops[i + 5].op == GGML_OP_MUL_MAT && ops[i + 5].src0 == dl.gdn_in_proj_a && ops[i + 5].src1 == hn_conv);
                        CHECK(ops[i + 6].op == GGML_OP_MUL_MAT && ops[i + 6].src0 == dl.gdn_in_proj_b && ops[i + 6].src1 == hn_conv);
                        a_lin_node = ops[i + 5].node;
                        b_lin_node = ops[i + 6].node;
                    }
                    found_wq = true;
                    break;
                }
            }
            CHECK(found_wq);

            // 2b. Unbroken QSA Q chain (RMS_NORM -> MUL(q_norm) -> ROPE -> MUL(qsa_q_scale))
            bool found_q_chain = false;
            for (size_t i = 1; i + 2 < ops.size(); ++i) {
                if (ops[i].op == GGML_OP_MUL && ops[i].src1 == layer.attn_q_norm) {
                    CHECK(ops[i - 1].op == GGML_OP_RMS_NORM);
                    CHECK(ops[i + 1].op == GGML_OP_ROPE);
                    CHECK(ops[i + 2].op == GGML_OP_MUL && ops[i + 2].src1 == dl.qsa_q_scale);
                    found_q_chain = true;
                    break;
                }
            }
            CHECK(found_q_chain);
            q_rope_scale_matched++;

            // 2c. Unbroken QSA K chain (RMS_NORM -> MUL(k_norm) -> ROPE)
            bool found_k_chain = false;
            for (size_t i = 1; i + 1 < ops.size(); ++i) {
                if (ops[i].op == GGML_OP_MUL && ops[i].src1 == layer.attn_k_norm) {
                    CHECK(ops[i - 1].op == GGML_OP_RMS_NORM);
                    CHECK(ops[i + 1].op == GGML_OP_ROPE);
                    found_k_chain = true;
                    break;
                }
            }
            CHECK(found_k_chain);
            k_rope_matched++;

            // 2d. GDN_GATE_BETA_PREP adjacency: ADD(a_lin, dt_bias) -> SOFTPLUS -> MUL(gdn_a) -> SIGMOID(b_lin)
            if (gdn_modes[li] == 2) {
                bool found_gb = false;
                for (size_t i = 0; i + 3 < ops.size(); ++i) {
                    if (ops[i].op == GGML_OP_ADD && ops[i].src0 == a_lin_node && ops[i].src1 == dl.gdn_dt_bias) {
                        CHECK(ops[i + 1].op == GGML_OP_UNARY && ops[i + 1].unary_op == (int32_t) GGML_UNARY_OP_SOFTPLUS && ops[i + 1].src0 == ops[i].node);
                        CHECK(ops[i + 2].op == GGML_OP_MUL   && ops[i + 2].src0 == ops[i + 1].node && ops[i + 2].src1 == dl.gdn_a);
                        CHECK(ops[i + 3].op == GGML_OP_UNARY && ops[i + 3].unary_op == (int32_t) GGML_UNARY_OP_SIGMOID && ops[i + 3].src0 == b_lin_node);
                        found_gb = true;
                        break;
                    }
                }
                CHECK(found_gb);
                gdn_gate_beta_matched++;
            }

            // 2e. GDN RMS_NORM_MUL_SIGMOID adjacency: RMS_NORM -> MUL(gdn_norm) -> SIGMOID(z) -> MUL
            if (gdn_modes[li] > 0) {
                bool found_rs = false;
                for (size_t i = 1; i + 2 < ops.size(); ++i) {
                    if (ops[i].op == GGML_OP_MUL && ops[i].src1 == dl.gdn_norm) {
                        CHECK(ops[i - 1].op == GGML_OP_RMS_NORM);
                        CHECK(ops[i + 1].op == GGML_OP_UNARY && ops[i + 1].unary_op == (int32_t) GGML_UNARY_OP_SIGMOID);
                        CHECK(base_tensor(ops[i + 1].src0) == z_lin_node);
                        CHECK(ops[i + 2].op == GGML_OP_MUL && ops[i + 2].src0 == ops[i].node && ops[i + 2].src1 == ops[i + 1].node);
                        found_rs = true;
                        break;
                    }
                }
                CHECK(found_rs);
                gdn_rms_sig_matched++;
            }
        }
        CHECK(q_rope_scale_matched  == n_layer);
        CHECK(k_rope_matched        == n_layer);
        CHECK(gdn_gate_beta_matched == 2);
        CHECK(gdn_rms_sig_matched   == 3);

        // 3. Coalesced lm_head_p1 + sel_gate BEFORE TOP_K + GET_ROWS
        bool found_lm_sel = false;
        for (size_t i = 0; i + 3 < ops.size(); ++i) {
            if (ops[i].op == GGML_OP_MUL_MAT && ops[i].src0 == model_dft->output) {
                CHECK(ops[i + 1].op == GGML_OP_MUL_MAT && ops[i + 1].src0 == model_dft->dflash_selector_hidden);
                CHECK(ops[i + 1].src1 == ops[i].src1);
                CHECK(ops[i + 2].op == GGML_OP_TOP_K && ops[i + 2].src0 == ops[i].node);
                CHECK(ops[i + 3].op == GGML_OP_GET_ROWS && base_tensor(ops[i + 3].src0) == ops[i].node && ops[i + 3].src1 == ops[i + 2].node);
                found_lm_sel = true;
                break;
            }
        }
        CHECK(found_lm_sel);
    }

    std::printf("[PASS] test_dspine_graph_fusion_topology (B=7 & B=2: 5/5 FFN SwiGLU, 5/5 hn_conv NX fan-out, 2/2 GDN_GATE_BETA_PREP, 3/3 GDN RMS_NORM_MUL_SIGMOID, lm_head+sel_gate NX before TOP_K+GET_ROWS, exact parity)\n");
    std::fflush(stdout);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
}
} // namespace

int main() {
    llama_backend_init();

    const bool bench_only = (std::getenv("DSPINE_MINITAIL_BENCH_ONLY") != nullptr &&
                             std::strcmp(std::getenv("DSPINE_MINITAIL_BENCH_ONLY"), "0") != 0);
    if (bench_only) {
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 512; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_Q8_0; cfg.alpha = 0.85f;
        cfg.include_markov = false; cfg.use_shortlist = true; cfg.lm_head_qtype = GGML_TYPE_Q4_0;
        run_minitail_case("minitail_pure_Q8_d512_slQ4_0", cfg, GGML_TYPE_Q4_0, GGML_TYPE_COUNT, false, 802, 2e-2f, /*run_bench=*/ true);
        llama_backend_free();
        return 0;
    }

    test_conf_adaptive_truncation();
    test_speculative_dspine_init_and_lifecycle();
    test_pure_qsa_null_buffer_set_input();
    test_speculative_dspine_ngram_prematch();
    test_dspine_graph_fusion_topology();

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

    // IQ4_NL Host Markov Selector (2-GDN production geometry rank=256 top_k=32, pure & prefix-recurrent)
    run_case("5L_IQ4_NL_r256_k32", 5, { 23, 27, 31, 35, 39 }, { -1, -1, -1, 34, 38 }, { 0, 0, 0, 2, 2 },
            GGML_TYPE_IQ4_NL, 515, /*sel_rank=*/ 256, /*sel_topk=*/ 32, /*use_dotted_topk_key=*/ true);
    run_case("5L_IQ4_NL_r256_k32_prefix_rec", 5, { 23, 27, 31, 35, 39 }, { -1, -1, -1, 34, 38 }, { 0, 0, 0, 2, 2 },
            GGML_TYPE_IQ4_NL, 525, /*sel_rank=*/ 256, /*sel_topk=*/ 32, /*use_dotted_topk_key=*/ true,
            /*omit_topk_key=*/ false, /*use_prefix_recurrent=*/ true);

    // Backward-compatible default top_k=16 when key omitted, plus LLAMA_DSPINE_SEL_TOPK=32 override
    run_case("5L_Q8_0_default_topk16", 5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 },
            GGML_TYPE_Q8_0, 606, /*sel_rank=*/ 256, /*sel_topk=*/ 16, /*use_dotted_topk_key=*/ false,
            /*omit_topk_key=*/ true);
    run_case("5L_Q8_0_env_topk32", 5, { 23, 27, 31, 35, 39 }, { -1, -1, 34, 34, 38 }, { 0, 0, 1, 2, 2 },
            GGML_TYPE_Q8_0, 707, /*sel_rank=*/ 512, /*sel_topk=*/ 16, /*use_dotted_topk_key=*/ false,
            /*omit_topk_key=*/ false, /*use_prefix_recurrent=*/ false, /*env_sel_topk_ovr=*/ 32);

    // MiniTail-GRU + Zero-Copy lm_head Top-32 Candidate Reranker parity tests
    const bool bench_mt = (std::getenv("DSPINE_MINITAIL_BENCH") != nullptr &&
                           std::strcmp(std::getenv("DSPINE_MINITAIL_BENCH"), "0") != 0);
    {
        // 1. Pure MiniTail F32 (0 MiB Markov RAM, shortlist F32 head): strict < 1e-4 parity
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 64; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_F32; cfg.alpha = 0.85f;
        cfg.include_markov = false; cfg.use_shortlist = true; cfg.lm_head_qtype = GGML_TYPE_F32;
        run_minitail_case("minitail_pure_F32_slF32", cfg, GGML_TYPE_F32, GGML_TYPE_COUNT, false, 801, 1e-4f);
    }
    {
        // 2. Pure MiniTail Q8_0 (production d_mt=512, top_k=32, Q4_0 shortlist head, Q4_0 tok_embd)
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 512; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_Q8_0; cfg.alpha = 0.85f;
        cfg.include_markov = false; cfg.use_shortlist = true; cfg.lm_head_qtype = GGML_TYPE_Q4_0;
        run_minitail_case("minitail_pure_Q8_d512_slQ4_0", cfg, GGML_TYPE_Q4_0, GGML_TYPE_COUNT, false, 802, 2e-2f, bench_mt);
    }
    {
        // 3. Pure MiniTail Q8_0 + shared target Q6_K lm_head (no shortlist, model.output == nullptr)
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 128; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_Q8_0; cfg.alpha = 0.85f;
        cfg.include_markov = false; cfg.use_shortlist = false; cfg.lm_head_qtype = GGML_TYPE_Q6_K;
        run_minitail_case("minitail_pure_Q8_sharedQ6_K", cfg, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, false, 803, 2e-2f);
    }
    {
        // 4. Pure MiniTail F16 + F16 shortlist lm_head
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 128; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_F16; cfg.alpha = 0.85f;
        cfg.include_markov = false; cfg.use_shortlist = true; cfg.lm_head_qtype = GGML_TYPE_F16;
        run_minitail_case("minitail_pure_F16_slF16", cfg, GGML_TYPE_F16, GGML_TYPE_COUNT, false, 804, 2e-2f);
    }
    {
        // 5. Hybrid MiniTail (Q8_0, d_mt=128) + Prefix-Recurrent Markov Selector (Q8_0, rank=64, top_k=32)
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 128; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_Q8_0; cfg.alpha = 0.75f;
        cfg.include_markov = true; cfg.use_shortlist = true; cfg.lm_head_qtype = GGML_TYPE_Q4_0;
        run_minitail_case("minitail_hybrid_Q8_rec_slQ4_0", cfg, GGML_TYPE_Q8_0, GGML_TYPE_COUNT, true, 805, 2e-2f);
    }
    {
        // 6. Hybrid MiniTail (Q8_0, d_mt=128) + Prefix-Recurrent IQ4_NL Markov Selector (rank=64, top_k=32)
        minitail_test_cfg cfg{};
        cfg.enabled = true; cfg.dim = 128; cfg.top_k = 32;
        cfg.w_qtype = GGML_TYPE_Q8_0; cfg.alpha = 0.75f;
        cfg.include_markov = true; cfg.use_shortlist = true; cfg.lm_head_qtype = GGML_TYPE_Q4_0;
        cfg.markov_qtype = GGML_TYPE_IQ4_NL;
        run_minitail_case("minitail_hybrid_Q8_iq4nl_rec_slQ4_0", cfg, GGML_TYPE_Q8_0, GGML_TYPE_COUNT, true, 806, 2e-2f);
    }

    llama_backend_free();
    return 0;
}
