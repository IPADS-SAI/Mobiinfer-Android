// Host C++ unit & parity tests for MiniTail-GRU bounded host lm_head raw-row cache,
// cache invalidation, warm hit-rate, two-tier prefix + 2-way set-associative hash lookup,
// and exact/quantized parity across Q4_0, IQ2_NL, IQ3_NL, and Q3_K lm_head types.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"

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
    return std::string(dir) + "/test_mt_cache_" + std::to_string((long) getpid()) + "_" + tag + ".gguf";
}

struct gguf_builder {
    gguf_context * ctx  = nullptr;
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
    gguf_set_val_str(b.ctx, "general.name", "mini-target-mt-cache");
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
    std::vector<float> emb((size_t) n_vocab * (size_t) H);
    for (float & v : emb) v = dis(gen);
    b.add_quant_2d("token_embd.weight", H, n_vocab, GGML_TYPE_Q4_0, emb);

    auto rvec = [&](int64_t n) {
        std::vector<float> v((size_t) n);
        for (float & x : v) x = dis(gen);
        return v;
    };
    b.add_f32("output_norm.weight",       { H },       std::vector<float>(H, 1.0f));
    b.add_f32("blk.0.attn_norm.weight",   { H },       std::vector<float>(H, 1.0f));
    b.add_f32("blk.0.ffn_norm.weight",    { H },       std::vector<float>(H, 1.0f));
    b.add_f32("blk.0.attn_q.weight",      { H, H },    rvec((int64_t) H * H));
    b.add_f32("blk.0.attn_k.weight",      { H, 512 },  rvec((int64_t) H * 512));
    b.add_f32("blk.0.attn_v.weight",      { H, 512 },  rvec((int64_t) H * 512));
    b.add_f32("blk.0.attn_output.weight", { H, H },    rvec((int64_t) H * H));
    b.add_f32("blk.0.ffn_gate.weight",    { H, 256 },  rvec((int64_t) H * 256));
    b.add_f32("blk.0.ffn_up.weight",      { H, 256 },  rvec((int64_t) H * 256));
    b.add_f32("blk.0.ffn_down.weight",    { 256, H },  rvec((int64_t) 256 * H));
    b.write(path);
}

static void write_minitail_draft_gguf(
        const std::string & path,
        int32_t n_vocab,
        int32_t n_sl,
        const std::vector<int32_t> & sl_ids,
        int32_t d_mt,
        int32_t top_k,
        ggml_type w_qtype,
        ggml_type lm_head_qtype,
        uint32_t seed) {
    constexpr int32_t H = 2048;
    constexpr int32_t n_layer = 3;
    constexpr int32_t n_ff = 256;
    constexpr int32_t n_prop = 7;
    constexpr int32_t n_head = 8;
    constexpr int32_t n_head_kv = 2;
    constexpr int32_t n_hd = 256;
    const std::vector<int32_t> qsa_layers = { 23, 35, 39 };
    const std::vector<int32_t> gdn_layers = { -1, 34, 38 };
    const std::vector<int32_t> gdn_modes  = {  0,  2,  2 };

    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "dspine");
    gguf_set_val_str(b.ctx, "general.name", "dspine-mt-cache-test");
    gguf_set_val_u32(b.ctx, "dspine.context_length", 64);
    gguf_set_val_u32(b.ctx, "dspine.embedding_length", H);
    gguf_set_val_u32(b.ctx, "dspine.block_count", n_layer);
    gguf_set_val_u32(b.ctx, "dspine.feed_forward_length", n_ff);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count", n_head);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(b.ctx, "dspine.attention.key_length", n_hd);
    gguf_set_val_u32(b.ctx, "dspine.attention.value_length", n_hd);
    gguf_set_val_f32(b.ctx, "dspine.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "dspine.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "dspine.rope.dimension_count", 64);
    gguf_set_val_u32(b.ctx, "dspine.block_size", n_prop + 1);
    gguf_set_val_u32(b.ctx, "dspine.conv_kernel_size", 2);
    gguf_set_val_u32(b.ctx, "dspine.conv_group_size", 16);
    gguf_set_val_u32(b.ctx, "dspine.bridge.hops", 0);
    gguf_set_val_u32(b.ctx, "dspine.tail.steps", 0);
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", 2048);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", 512);
    gguf_set_val_str(b.ctx, "dspine.minitail.type", "gru");
    gguf_set_val_u32(b.ctx, "dspine.minitail.dim", (uint32_t) d_mt);
    gguf_set_val_u32(b.ctx, "dspine.minitail.top_k", (uint32_t) top_k);
    const int32_t tgt_lids[5] = { 20, 24, 28, 32, 36 };
    gguf_set_arr_data(b.ctx, "dspine.target_layers",     GGUF_TYPE_INT32, tgt_lids,          5);
    gguf_set_arr_data(b.ctx, "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_modes",         GGUF_TYPE_INT32, gdn_modes.data(),  n_layer);
    add_dummy_vocab(b.ctx, n_vocab);

    std::mt19937 gen(seed);
    auto rvec = [&](int64_t n, float stdv = 0.03f) {
        std::normal_distribution<float> dis(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = dis(gen);
        return v;
    };

    b.add_i32("dspine_shortlist.ids", { n_sl }, sl_ids);
    b.add_quant_2d("output.weight", H, n_sl, lm_head_qtype, rvec((int64_t) H * n_sl, 0.08f));

    b.add_quant_2d("minitail.h_proj.weight",   H,        d_mt,     w_qtype, rvec((int64_t) H * d_mt,        0.08f));
    b.add_quant_2d("minitail.emb_proj.weight", H,        d_mt,     w_qtype, rvec((int64_t) H * d_mt,        0.12f));
    b.add_f32     ("minitail.in_norm.weight",  { d_mt },                    rvec(d_mt, 0.15f));
    b.add_quant_2d("minitail.gru_ih.weight",   d_mt,     3 * d_mt, w_qtype, rvec((int64_t) d_mt * 3 * d_mt, 0.12f));
    b.add_f32     ("minitail.gru_ih.bias",     { 3 * d_mt },                rvec(3 * d_mt, 0.08f));
    b.add_quant_2d("minitail.gru_hh.weight",   d_mt,     3 * d_mt, w_qtype, rvec((int64_t) d_mt * 3 * d_mt, 0.12f));
    b.add_f32     ("minitail.gru_hh.bias",     { 3 * d_mt },                rvec(3 * d_mt, 0.08f));
    b.add_f32     ("minitail.out_norm.weight", { d_mt },                    rvec(d_mt, 0.20f));
    b.add_quant_2d("minitail.out_proj.weight", d_mt,     H,        w_qtype, rvec((int64_t) d_mt * H,        0.15f));
    b.add_f32     ("minitail.alpha",           { 1 },                       { 0.85f });

    // Entry conditioning
    b.add_f32("aux_fusion_norm.weight",   { H, 5 },       std::vector<float>(5 * H, 1.0f));
    b.add_f32("aux_fusion_down.weight",   { 5 * H, 64 },  rvec(5LL * H * 64));
    b.add_f32("aux_fusion_up.weight",     { 64, H },      rvec(64LL * H));
    b.add_f32("mtp_slot0_enorm.weight",   { H },          std::vector<float>(H, 1.0f));
    b.add_f32("mtp_slot0_hnorm.weight",   { H },          std::vector<float>(H, 1.0f));
    b.add_f32("mtp_slot0_eh_proj.weight", { 2 * H, H },   rvec(2LL * H * H));
    b.add_f32("mtp_slot0_gate",           { H },          std::vector<float>(H, 0.5f));
    b.add_f32("slot_init_enorm.weight",   { H },          std::vector<float>(H, 1.0f));
    b.add_f32("slot_init_hnorm.weight",   { H },          std::vector<float>(H, 1.0f));
    b.add_f32("slot_init_down.weight",    { 2 * H, 6 * 64 }, rvec(2LL * H * 6 * 64));
    b.add_f32("slot_init_up.weight",      { 64, H, 6 },   rvec(64LL * H * 6));
    b.add_f32("slot_init_embed",          { H, 6 },       rvec(6LL * H, 0.1f));
    b.add_f32("fc.weight",                { 6 * H, H },   rvec(6LL * H * H));
    b.add_f32("enc.output_norm.weight",   { H },          std::vector<float>(H, 1.0f));
    b.add_f32("layer_fusion_weights",     { 6, n_layer }, rvec(6LL * n_layer, 0.2f));
    b.add_f32("output_norm.weight",       { H },          std::vector<float>(H, 1.0f));

    for (int32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32((p + "attn_norm.weight").c_str(),     { H }, std::vector<float>(H, 1.0f));
        b.add_f32((p + "ffn_norm.weight").c_str(),      { H }, std::vector<float>(H, 1.0f));
        b.add_f32((p + "ctx_inject_proj.weight").c_str(), { H, H }, rvec((int64_t) H * H));
        b.add_f32((p + "ctx_inject_gate").c_str(),        { H }, std::vector<float>(H, 0.2f));
        b.add_f32((p + "attn_conv_base").c_str(),        { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "attn_conv_proj.weight").c_str(), { H, 512 },  rvec((int64_t) H * 512));
        b.add_f32((p + "ffn_conv_base").c_str(),         { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "ffn_conv_proj.weight").c_str(),  { H, 512 },  rvec((int64_t) H * 512));
        b.add_f32((p + "attn_q.weight").c_str(),        { H, n_head * n_hd * 2 }, rvec((int64_t) H * n_head * n_hd * 2, 0.01f));
        b.add_f32((p + "attn_k.weight").c_str(),        { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.01f));
        b.add_f32((p + "attn_v.weight").c_str(),        { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.01f));
        b.add_f32((p + "attn_output.weight").c_str(),   { n_head * n_hd, H },     rvec((int64_t) n_head * n_hd * H, 0.01f));
        b.add_f32((p + "attn_q_norm.weight").c_str(),   { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_k_norm.weight").c_str(),   { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_sinks.weight").c_str(),    { n_head }, std::vector<float>(n_head, -1.0f));
        b.add_f32((p + "qsa_q_scale").c_str(),          { n_hd, n_head }, std::vector<float>(n_hd * n_head, 1.0f));
        b.add_f32((p + "qsa_oadapt_down.weight").c_str(), { H, 256 }, rvec((int64_t) H * 256));
        b.add_f32((p + "qsa_oadapt_up.weight").c_str(),   { 256, H }, rvec(256LL * H));
        b.add_f32((p + "ffn_gate.weight").c_str(),      { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_up.weight").c_str(),        { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_down.weight").c_str(),      { n_ff, H }, rvec((int64_t) n_ff * H));
        if (gdn_modes[il] > 0) {
            b.add_f32((p + "gdn_q_proj.weight").c_str(),    { H, 2048 }, rvec((int64_t) H * 2048, 0.01f));
            b.add_f32((p + "gdn_conv_q").c_str(),           { 4, 2048 }, rvec(4LL * 2048, 0.2f));
            b.add_f32((p + "gdn_in_proj_z.weight").c_str(), { H, 4096 }, rvec((int64_t) H * 4096, 0.01f));
            b.add_f32((p + "gdn_norm.weight").c_str(),      { 128 },     std::vector<float>(128, 1.0f));
            b.add_f32((p + "gdn_out_proj.weight").c_str(),  { 4096, H }, rvec(4096LL * H, 0.01f));
            if (gdn_modes[il] == 2) {
                b.add_f32((p + "gdn_kv_proj.weight").c_str(),   { H, 6144 }, rvec((int64_t) H * 6144, 0.01f));
                b.add_f32((p + "gdn_conv_kv").c_str(),          { 4, 6144 }, rvec(4LL * 6144, 0.2f));
                b.add_f32((p + "gdn_in_proj_a.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
                b.add_f32((p + "gdn_in_proj_b.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
                b.add_f32((p + "gdn_dt_bias").c_str(),          { 32 },      std::vector<float>(32, 0.0f));
                b.add_f32((p + "gdn_a").c_str(),                { 32 },      std::vector<float>(32, -0.5f));
            }
            b.add_f32((p + "clsm_base_scale").c_str(),     { H },        std::vector<float>(H, 0.15f));
            b.add_f32((p + "clsm_h_down.weight").c_str(),  { H, 128 },   rvec((int64_t) H * 128));
            b.add_f32((p + "clsm_s_down.weight").c_str(),  { 16, 128 },  rvec(16LL * 128));
            b.add_f32((p + "clsm_s_down.bias").c_str(),    { 128 },      std::vector<float>(128, 0.0f));
            b.add_f32((p + "clsm_gate_up.weight").c_str(), { 128, H },   rvec(128LL * H));
        }
    }
    b.write(path);
}

static void run_cache_and_parity_case(
        const char * label,
        ggml_type lm_head_qtype,
        int32_t n_sl,
        uint32_t seed) {
    constexpr int32_t H = 2048;
    constexpr int32_t d_mt = 64;
    constexpr int32_t top_k = 32;
    constexpr int32_t K_pre = 8;
    const int32_t n_vocab = std::max<int32_t>(256, n_sl + 16);

    std::vector<int32_t> sl_ids((size_t) n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = i + 5;

    const std::string tgt_path = make_tmp_path(std::string(label) + "_tgt");
    const std::string dft_path = make_tmp_path(std::string(label) + "_dft");
    write_mini_target_gguf(tgt_path, n_vocab, H, seed);
    write_minitail_draft_gguf(dft_path, n_vocab, n_sl, sl_ids, d_mt, top_k, GGML_TYPE_Q8_0, lm_head_qtype, seed + 17);

    unsetenv("LLAMA_DSPINE_MT_LM_CACHE");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr && model_dft->output != nullptr);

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
    std::vector<std::vector<float>> qk(3), qv(3);
    for (int i = 0; i < 3; ++i) {
        qk[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
        qv[i] = rvec((int64_t) K_pre * 2 * 256, 0.15f);
    }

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
    for (int i = 0; i < 3; ++i) {
        inp.qsa_k_ext[i] = qk[i].data();
        inp.qsa_v_ext[i] = qv[i].data();
    }
    inp.gdn_s_ext[0] = gdn34.data();
    inp.gdn_s_ext[1] = gdn38.data();

    // 1. Direct host-readable baseline
    std::vector<llama_token> host_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, host_toks.data(), 7) == 7);
    const std::vector<float> host_scores = ctx_dft->dspine_step().sel_scores_buf;
    CHECK(ctx_dft->dspine_step().mt_lm_cache.rows.empty()); // zero host cache RAM when already host-readable

    // 2. Simulate non-host (HTP0) lm_head via non-null extra -> exercises mt_lm_cache + tensor_get
    ggml_tensor * lm_t = model_dft->output;
    void * orig_extra  = lm_t->extra;
    void * orig_data   = lm_t->data;
    const size_t lm_bytes = ggml_nbytes(lm_t);

    lm_t->extra = reinterpret_cast<void *>(uintptr_t(1));
    std::vector<llama_token> cached_toks1(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, cached_toks1.data(), 7) == 7);
    const auto & c1 = ctx_dft->dspine_step().mt_lm_cache;
    CHECK(c1.tensor == lm_t && c1.data == orig_data && c1.type == lm_t->type);
    CHECK(c1.misses > 0);
    CHECK(c1.rows.size() <= 6u * 1024u * 1024u);
    if (n_sl > 4096) {
        CHECK(c1.n_prefix == 2048);
        CHECK(c1.n_sets == 1024);
    }
    float max_diff = 0.0f;
    for (int pos = 0; pos < 7; ++pos) CHECK(cached_toks1[pos] == host_toks[pos]);
    for (int32_t k = 0; k < top_k; ++k) {
        max_diff = std::max(max_diff, std::fabs(ctx_dft->dspine_step().sel_scores_buf[k] - host_scores[k]));
    }
    CHECK(max_diff < 1e-4f);

    // 3. Repeated step: 100% cache hit-rate (0 new misses, +224 hits)
    const int64_t misses_cold = c1.misses;
    const int64_t hits_cold   = c1.hits;
    std::vector<llama_token> cached_toks2(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, cached_toks2.data(), 7) == 7);
    CHECK(ctx_dft->dspine_step().mt_lm_cache.misses == misses_cold);
    CHECK(ctx_dft->dspine_step().mt_lm_cache.hits == hits_cold + (int64_t) (7 * top_k));
    for (int pos = 0; pos < 7; ++pos) CHECK(cached_toks2[pos] == host_toks[pos]);

    // 4. Pointer-change invalidation: swap lm_t->data to a modified copy and verify zero stale reads
    std::vector<uint8_t> zero_lm(lm_bytes, 0u);
    lm_t->data = zero_lm.data();
    std::vector<llama_token> zero_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, zero_toks.data(), 7) == 7);
    CHECK(ctx_dft->dspine_step().mt_lm_cache.data == zero_lm.data());
    CHECK(ctx_dft->dspine_step().mt_lm_cache.misses > 0);
    // With zero lm_head weights, all scores collapse to 0.0f (unary=0 + alpha*0)
    for (int32_t k = 0; k < top_k; ++k) {
        CHECK(std::fabs(ctx_dft->dspine_step().sel_scores_buf[k]) < 1e-6f);
    }

    // 5. Restore original data -> cache invalidates back and recovers exact scores (< 1e-4)
    lm_t->data = orig_data;
    std::vector<llama_token> restored_toks(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, restored_toks.data(), 7) == 7);
    CHECK(ctx_dft->dspine_step().mt_lm_cache.data == orig_data);
    for (int pos = 0; pos < 7; ++pos) CHECK(restored_toks[pos] == host_toks[pos]);
    for (int32_t k = 0; k < top_k; ++k) {
        CHECK(std::fabs(ctx_dft->dspine_step().sel_scores_buf[k] - host_scores[k]) < 1e-4f);
    }

    // 6. LLAMA_DSPINE_MT_LM_CACHE=0 disables cache cleanly with < 1e-4 parity
    {
        setenv("LLAMA_DSPINE_MT_LM_CACHE", "0", 1);
        llama_context * ctx_nocache = llama_init_from_model(model_dft, cd_p);
        CHECK(ctx_nocache != nullptr);
        std::vector<llama_token> nocache_toks(7, -1);
        CHECK(llama_dspine_draft_step(ctx_nocache, &inp, nocache_toks.data(), 7) == 7);
        CHECK(ctx_nocache->dspine_step().mt_lm_cache.rows.empty());
        for (int pos = 0; pos < 7; ++pos) CHECK(nocache_toks[pos] == host_toks[pos]);
        for (int32_t k = 0; k < top_k; ++k) {
            CHECK(std::fabs(ctx_nocache->dspine_step().sel_scores_buf[k] - host_scores[k]) < 1e-4f);
        }
        llama_free(ctx_nocache);
        unsetenv("LLAMA_DSPINE_MT_LM_CACHE");
    }

    lm_t->extra = orig_extra;
    std::printf("[PASS] %s (lm=%s, n_sl=%d, cache_bytes=%.2f KiB, max_diff=%.2e, warm_hit=100%%, inv=ok)\n",
            label, ggml_type_name(lm_head_qtype), n_sl,
            (double) ctx_dft->dspine_step().mt_lm_cache.rows.size() / 1024.0,
            (double) max_diff);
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

    run_cache_and_parity_case("mt_cache_Q4_0",          GGML_TYPE_Q4_0,   64,   901);
    run_cache_and_parity_case("mt_cache_IQ2_NL",        GGML_TYPE_IQ2_NL, 64,   902);
    run_cache_and_parity_case("mt_cache_IQ3_NL",        GGML_TYPE_IQ3_NL, 64,   903);
    run_cache_and_parity_case("mt_cache_Q3_K",          GGML_TYPE_Q3_K,   64,   904);
    run_cache_and_parity_case("mt_cache_2tier_IQ2_NL",  GGML_TYPE_IQ2_NL, 4200, 905);

    llama_backend_free();
    return 0;
}
