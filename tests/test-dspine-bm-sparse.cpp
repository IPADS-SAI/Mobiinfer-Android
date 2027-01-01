// Host ASan+UBSan unit & parity tests for MiniCPM5 0-GDN DFlashSpine +
// Fast Block-Mean Key Proxy Sparse Selector (LLAMA_DSPINE_FALLBACK_MODE=2/3).
//
// Verifies:
//   1. LLAMA_DSPINE_FALLBACK_MODE (0/1/2/3) & LLAMA_DSPINE_FALLBACK_WLOC config parsing.
//   2. MiniCPM5-MoE tail-sliced t_layer_inp[il] capture parity & selective layer capture.
//   3. Pure-KV 0-GDN DFlashSpine live CLSM execution (no llama_memory_recurrent) and
//      common_speculative lifecycle with has_gdn == false.
//   4. Fast Block-Mean Key Proxy (mode=2 & mode=3):
//      - Exact analytical F32 parity (RMSNorm, W_q matvec, NEOX RoPE inv_freq, GQA softmax)
//      - Q4_K / Q8_0 / F32 native vec_dot parity + Q8_0 fallback for opaque-repacked W_q
//      - Short-context passthrough (n_kv <= k_sel), deterministic tie-breaking,
//        odd/unaligned n_kv & partial-tail budget preservation (w_loc never truncated),
//        k_sel <= k_sink & mid_budget < 64 safe fallbacks, NaN/Inf resilience,
//        warm-step 2-segment incremental KV DMA parity & cache invalidation,
//        per-layer mode=3 specialization, and multi-thread (1/4/8) determinism.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-block-index.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model-config.h"
#include "../src/llama-model.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

constexpr int32_t kNVocab   = 128;
constexpr int32_t kH        = 256; // multiple of 256 so Q4_K, Q8_0, and F32 are all valid
constexpr int32_t kNHead    = 8;
constexpr int32_t kNHeadKv  = 2;
constexpr int32_t kNHd      = 32;
constexpr int32_t kNRot     = 32;
constexpr int32_t kNFf      = 64;
constexpr int32_t kTgtLayer = 6;
constexpr int32_t kDftLayer = 3;
constexpr float   kFreqBase = 5000000.0f;
constexpr float   kRmsEps   = 1e-6f;

std::string make_tmp_path(const std::string & tag) {
    const char * dir = std::getenv("TMPDIR");
    if (!dir || !*dir) {
        dir = "/tmp";
    }
    return std::string(dir) + "/test_dspine_bm_sparse_" + std::to_string((long) getpid()) + "_" + tag + ".gguf";
}

std::vector<ggml_backend_dev_t> cpu_only_devs() {
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
            break;
        }
    }
    devs.push_back(nullptr);
    return devs;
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

void add_dummy_vocab(gguf_context * ctx, int32_t n_vocab) {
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

std::vector<float> make_rand(size_t n, uint32_t seed, float stddev = 0.08f) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> d(0.0f, stddev);
    std::vector<float> v(n);
    for (float & x : v) x = d(gen);
    return v;
}

void write_minicpm5_target_gguf(
        const std::string & path,
        ggml_type           wq_type,
        uint32_t            seed,
        int32_t             n_head = kNHead,
        int32_t             n_hd   = kNHd,
        int32_t             n_rot  = kNRot) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "minicpm5_moe");
    gguf_set_val_str(b.ctx, "general.name", "mini-minicpm5-target");
    gguf_set_val_u32(b.ctx, "minicpm5_moe.context_length", 1024);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.embedding_length", kH);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.block_count", kTgtLayer);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.leading_dense_block_count", kTgtLayer);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.feed_forward_length", kNFf);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.expert_feed_forward_length", 32);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.expert_shared_count", 0);
    gguf_set_val_f32(b.ctx, "minicpm5_moe.expert_weights_scale", 3.66f);
    gguf_set_val_bool(b.ctx, "minicpm5_moe.expert_weights_norm", true);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.attention.head_count", (uint32_t) n_head);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.attention.head_count_kv", kNHeadKv);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.attention.key_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.attention.value_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "minicpm5_moe.rope.dimension_count", (uint32_t) n_rot);
    gguf_set_val_f32(b.ctx, "minicpm5_moe.rope.freq_base", kFreqBase);
    gguf_set_val_f32(b.ctx, "minicpm5_moe.attention.layer_norm_rms_epsilon", kRmsEps);
    add_dummy_vocab(b.ctx, kNVocab);

    b.add_f32("token_embd.weight",  { kH, kNVocab }, make_rand((size_t) kH * kNVocab, seed + 1, 0.12f));
    b.add_f32("output_norm.weight", { kH },          std::vector<float>(kH, 1.0f));
    b.add_f32("output.weight",      { kH, kNVocab }, make_rand((size_t) kH * kNVocab, seed + 2, 0.08f));

    for (int32_t il = 0; il < kTgtLayer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        std::vector<float> anorm(kH);
        for (int32_t i = 0; i < kH; ++i) {
            anorm[i] = 0.85f + 0.3f * std::sin((float) (il * 17 + i) * 0.13f);
        }
        b.add_f32((p + "attn_norm.weight").c_str(), { kH }, anorm);
        b.add_quant_2d((p + "attn_q.weight").c_str(), kH, (int64_t) n_head * n_hd, wq_type,
                make_rand((size_t) kH * (size_t) n_head * (size_t) n_hd, seed + 100u + (uint32_t) il * 10u, 0.12f));
        b.add_f32((p + "attn_k.weight").c_str(), { kH, (int64_t) kNHeadKv * n_hd },
                make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, seed + 101u + (uint32_t) il * 10u, 0.08f));
        b.add_f32((p + "attn_v.weight").c_str(), { kH, (int64_t) kNHeadKv * n_hd },
                make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, seed + 102u + (uint32_t) il * 10u, 0.08f));
        b.add_f32((p + "attn_output.weight").c_str(), { (int64_t) n_head * n_hd, kH },
                make_rand((size_t) n_head * (size_t) n_hd * kH, seed + 103u + (uint32_t) il * 10u, 0.05f));
        b.add_f32((p + "attn_gate.weight").c_str(), { kH, (int64_t) n_head * n_hd },
                make_rand((size_t) kH * (size_t) n_head * (size_t) n_hd, seed + 104u + (uint32_t) il * 10u, 0.05f));
        b.add_f32((p + "ffn_norm.weight").c_str(), { kH }, std::vector<float>(kH, 1.0f));
        b.add_f32((p + "ffn_gate.weight").c_str(), { kH, kNFf },
                make_rand((size_t) kH * kNFf, seed + 105u + (uint32_t) il * 10u, 0.05f));
        b.add_f32((p + "ffn_up.weight").c_str(),   { kH, kNFf },
                make_rand((size_t) kH * kNFf, seed + 106u + (uint32_t) il * 10u, 0.05f));
        b.add_f32((p + "ffn_down.weight").c_str(), { kNFf, kH },
                make_rand((size_t) kNFf * kH, seed + 107u + (uint32_t) il * 10u, 0.05f));
    }
    b.write(path);
}

void write_0gdn_dspine_gguf(
        const std::string & path,
        int32_t             k_sel,
        int32_t             w_loc,
        uint32_t            seed,
        int32_t             n_head = kNHead,
        int32_t             n_hd   = kNHd,
        int32_t             n_rot  = kNRot) {
    constexpr int32_t B        = 4;
    constexpr int32_t n_sl     = 64;
    constexpr int32_t conv_d   = 2 * 2 * (kH / 16); // 64
    constexpr int32_t aux_rank = 32;
    constexpr int32_t slot_rk  = 32;

    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "dspine");
    gguf_set_val_str(b.ctx, "general.name", "mini-0gdn-dspine");
    gguf_set_val_u32(b.ctx, "dspine.context_length", 1024);
    gguf_set_val_u32(b.ctx, "dspine.embedding_length", kH);
    gguf_set_val_u32(b.ctx, "dspine.block_count", kDftLayer);
    gguf_set_val_u32(b.ctx, "dspine.feed_forward_length", kNFf);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count", (uint32_t) n_head);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count_kv", kNHeadKv);
    gguf_set_val_u32(b.ctx, "dspine.attention.key_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "dspine.attention.value_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "dspine.rope.dimension_count", (uint32_t) n_rot);
    gguf_set_val_f32(b.ctx, "dspine.rope.freq_base", kFreqBase);
    gguf_set_val_f32(b.ctx, "dspine.attention.layer_norm_rms_epsilon", kRmsEps);
    gguf_set_val_u32(b.ctx, "dspine.block_size", B + 1);
    gguf_set_val_u32(b.ctx, "dspine.conv_kernel_size", 2);
    gguf_set_val_u32(b.ctx, "dspine.conv_group_size", 16);
    gguf_set_val_u32(b.ctx, "dspine.bridge.hops", 0);
    gguf_set_val_u32(b.ctx, "dspine.tail.steps", 0);
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", aux_rank);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", slot_rk);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", (uint32_t) k_sel);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", (uint32_t) w_loc);

    const int32_t tgt_lids[5] = { 0, 1, 2, 3, 5 };
    const int32_t qsa_lids[kDftLayer] = { 1, 3, 5 };
    const int32_t gdn_lids[kDftLayer] = { -1, -1, -1 };
    const int32_t gdn_modes[kDftLayer] = { 0, 0, 0 };
    gguf_set_arr_data(b.ctx, "dspine.target_layers",     GGUF_TYPE_INT32, tgt_lids,  5);
    gguf_set_arr_data(b.ctx, "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_lids,  kDftLayer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_lids,  kDftLayer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_modes",         GGUF_TYPE_INT32, gdn_modes, kDftLayer);
    add_dummy_vocab(b.ctx, kNVocab);

    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = i * 2;
    b.add_i32("dspine_shortlist.ids", { n_sl }, sl_ids);
    b.add_f32("output.weight", { kH, n_sl }, make_rand((size_t) kH * n_sl, seed + 10, 0.08f));

    b.add_f32("aux_fusion_norm.weight",   { kH, 5 },                  std::vector<float>(5 * kH, 1.0f));
    b.add_f32("aux_fusion_down.weight",   { 5 * kH, aux_rank },       make_rand(5u * kH * aux_rank, seed + 11, 0.04f));
    b.add_f32("aux_fusion_up.weight",     { aux_rank, kH },           make_rand((size_t) aux_rank * kH, seed + 12, 0.04f));
    b.add_f32("mtp_slot0_enorm.weight",   { kH },                     std::vector<float>(kH, 1.0f));
    b.add_f32("mtp_slot0_hnorm.weight",   { kH },                     std::vector<float>(kH, 1.0f));
    b.add_f32("mtp_slot0_eh_proj.weight", { 2 * kH, kH },             make_rand(2u * kH * kH, seed + 13, 0.04f));
    b.add_f32("mtp_slot0_gate",           { kH },                     std::vector<float>(kH, 0.5f));
    b.add_f32("slot_init_enorm.weight",   { kH },                     std::vector<float>(kH, 1.0f));
    b.add_f32("slot_init_hnorm.weight",   { kH },                     std::vector<float>(kH, 1.0f));
    b.add_f32("slot_init_down.weight",    { 2 * kH, (B - 1) * slot_rk }, make_rand(2u * kH * (B - 1) * slot_rk, seed + 14, 0.04f));
    b.add_f32("slot_init_up.weight",      { slot_rk, kH, B - 1 },     make_rand((size_t) slot_rk * kH * (B - 1), seed + 15, 0.04f));
    b.add_f32("slot_init_embed",          { kH, B - 1 },              make_rand((size_t) kH * (B - 1), seed + 16, 0.08f));
    b.add_f32("fc.weight",                { 6 * kH, kH },             make_rand(6u * kH * kH, seed + 17, 0.04f));
    b.add_f32("enc.output_norm.weight",   { kH },                     std::vector<float>(kH, 1.0f));
    b.add_f32("layer_fusion_weights",     { 6, kDftLayer },           make_rand(6u * kDftLayer, seed + 18, 0.2f));
    b.add_f32("output_norm.weight",       { kH },                     std::vector<float>(kH, 1.0f));

    for (int32_t i = 0; i < kDftLayer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.add_f32((p + "attn_norm.weight").c_str(),       { kH }, std::vector<float>(kH, 1.0f));
        b.add_f32((p + "ffn_norm.weight").c_str(),        { kH }, std::vector<float>(kH, 1.0f));
        b.add_f32((p + "ctx_inject_proj.weight").c_str(), { kH, kH }, make_rand((size_t) kH * kH, seed + 200u + (uint32_t) i * 20u, 0.04f));
        b.add_f32((p + "ctx_inject_gate").c_str(),        { kH }, std::vector<float>(kH, 0.2f));
        b.add_f32((p + "attn_conv_base").c_str(),         { kH, 2, 2 }, make_rand(4u * kH, seed + 201u + (uint32_t) i * 20u, 0.3f));
        b.add_f32((p + "attn_conv_proj.weight").c_str(),  { kH, conv_d }, make_rand((size_t) kH * conv_d, seed + 202u + (uint32_t) i * 20u, 0.04f));
        b.add_f32((p + "ffn_conv_base").c_str(),          { kH, 2, 2 }, make_rand(4u * kH, seed + 203u + (uint32_t) i * 20u, 0.3f));
        b.add_f32((p + "ffn_conv_proj.weight").c_str(),   { kH, conv_d }, make_rand((size_t) kH * conv_d, seed + 204u + (uint32_t) i * 20u, 0.04f));

        b.add_f32((p + "attn_q.weight").c_str(),      { kH, (int64_t) n_head * n_hd * 2 }, make_rand((size_t) kH * (size_t) n_head * (size_t) n_hd * 2, seed + 205u + (uint32_t) i * 20u, 0.03f));
        b.add_f32((p + "attn_k.weight").c_str(),      { kH, (int64_t) kNHeadKv * n_hd },   make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, seed + 206u + (uint32_t) i * 20u, 0.03f));
        b.add_f32((p + "attn_v.weight").c_str(),      { kH, (int64_t) kNHeadKv * n_hd },   make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, seed + 207u + (uint32_t) i * 20u, 0.03f));
        b.add_f32((p + "attn_output.weight").c_str(), { (int64_t) n_head * n_hd, kH },     make_rand((size_t) n_head * (size_t) n_hd * kH, seed + 208u + (uint32_t) i * 20u, 0.03f));
        b.add_f32((p + "attn_q_norm.weight").c_str(), { n_hd }, std::vector<float>((size_t) n_hd, 1.0f));
        b.add_f32((p + "attn_k_norm.weight").c_str(), { n_hd }, std::vector<float>((size_t) n_hd, 1.0f));
        b.add_f32((p + "attn_sinks.weight").c_str(),  { n_head }, std::vector<float>((size_t) n_head, -1.0f));
        b.add_f32((p + "qsa_q_scale").c_str(),        { n_hd, n_head }, std::vector<float>((size_t) n_hd * (size_t) n_head, 1.0f));
        b.add_f32((p + "qsa_oadapt_down.weight").c_str(), { kH, 256 }, make_rand((size_t) kH * 256, seed + 209u + (uint32_t) i * 20u, 0.03f));
        b.add_f32((p + "qsa_oadapt_up.weight").c_str(),   { 256, kH }, make_rand(256u * kH, seed + 210u + (uint32_t) i * 20u, 0.03f));

        b.add_f32((p + "ffn_gate.weight").c_str(), { kH, kNFf }, make_rand((size_t) kH * kNFf, seed + 211u + (uint32_t) i * 20u, 0.04f));
        b.add_f32((p + "ffn_up.weight").c_str(),   { kH, kNFf }, make_rand((size_t) kH * kNFf, seed + 212u + (uint32_t) i * 20u, 0.04f));
        b.add_f32((p + "ffn_down.weight").c_str(), { kNFf, kH }, make_rand((size_t) kNFf * kH, seed + 213u + (uint32_t) i * 20u, 0.04f));
    }
    b.write(path);
}

void decode_tokens(llama_context * ctx, int32_t start_pos, int32_t n_tok, llama_seq_id seq_id = 0) {
    constexpr int32_t kChunk = 64;
    for (int32_t off = 0; off < n_tok; off += kChunk) {
        const int32_t cur = std::min<int32_t>(kChunk, n_tok - off);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        batch.n_tokens = cur;
        for (int32_t i = 0; i < cur; ++i) {
            batch.token[i]     = (llama_token) ((start_pos + off + i) % kNVocab);
            batch.pos[i]       = start_pos + off + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i]    = (off + i == n_tok - 1) ? 1 : 0;
        }
        CHECK(llama_decode(ctx, batch) == 0);
        llama_batch_free(batch);
    }
}

// Compute analytical Q vector [n_head * n_hd] (after RMSNorm, W_q, and NEOX RoPE at anc_pos)
// using dequantized target weights so we can verify quantized vec_dot parity AND plant exact K targets.
std::vector<float> reference_target_q(
        const llama_model * model_tgt,
        int32_t             tgt_lid,
        const float       * x_in,
        int32_t             anc_pos) {
    const auto & tl = model_tgt->layers[(size_t) tgt_lid];
    const int32_t H = (int32_t) model_tgt->hparams.n_embd;
    const int32_t n_head = (int32_t) model_tgt->hparams.n_head((uint32_t) tgt_lid);
    const int32_t n_hd   = (int32_t) model_tgt->hparams.n_embd_head_k();
    const int32_t n_rot  = (int32_t) model_tgt->hparams.n_rot((uint32_t) tgt_lid);
    const int32_t q_dim  = n_head * n_hd;

    std::vector<float> anorm((size_t) H);
    ggml_backend_tensor_get(tl.attn_norm, anorm.data(), 0, anorm.size() * sizeof(float));

    double ss = 0.0;
    for (int32_t i = 0; i < H; ++i) ss += (double) x_in[i] * (double) x_in[i];
    const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) H) + model_tgt->hparams.f_norm_rms_eps);
    std::vector<float> xn((size_t) H);
    for (int32_t i = 0; i < H; ++i) xn[i] = x_in[i] * inv_rms * anorm[i];

    std::vector<float> wq_f32((size_t) q_dim * (size_t) H);
    if (tl.wq->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tl.wq, wq_f32.data(), 0, wq_f32.size() * sizeof(float));
    } else {
        const size_t rb = ggml_row_size(tl.wq->type, H);
        std::vector<uint8_t> raw((size_t) q_dim * rb);
        ggml_backend_tensor_get(tl.wq, raw.data(), 0, raw.size());
        const auto * tr = ggml_get_type_traits(tl.wq->type);
        CHECK(tr != nullptr && tr->to_float != nullptr);
        for (int32_t r = 0; r < q_dim; ++r) {
            tr->to_float(raw.data() + (size_t) r * rb, wq_f32.data() + (size_t) r * (size_t) H, H);
        }
    }

    std::vector<float> q((size_t) q_dim, 0.0f);
    for (int32_t r = 0; r < q_dim; ++r) {
        double acc = 0.0;
        const float * wr = wq_f32.data() + (size_t) r * (size_t) H;
        for (int32_t c = 0; c < H; ++c) acc += (double) wr[c] * (double) xn[c];
        q[r] = (float) acc;
    }

    const int32_t half_rot = n_rot / 2;
    const float pos_f = (float) std::max<int32_t>(0, anc_pos);
    for (int32_t h = 0; h < n_head; ++h) {
        float * qh = q.data() + (size_t) h * (size_t) n_hd;
        for (int32_t i = 0; i < half_rot; ++i) {
            const float inv_f = std::pow(model_tgt->hparams.rope_freq_base_train, -2.0f * (float) i / (float) n_rot);
            const float ang = pos_f * inv_f;
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float x0 = qh[i];
            const float x1 = qh[i + half_rot];
            qh[i]            = x0 * c - x1 * s;
            qh[i + half_rot] = x0 * s + x1 * c;
        }
    }
    return q;
}

// Write a single F16 KV row into tgt_kv->get_k_raw(tgt_lid) at cell index c.
void write_k_cell_f32(const llama_kv_cache * kv, int32_t tgt_lid, int32_t cell, const std::vector<float> & k_f32) {
    ggml_tensor * k_raw = kv->get_k_raw(tgt_lid);
    CHECK(k_raw != nullptr && (int64_t) k_f32.size() == k_raw->ne[0]);
    if (k_raw->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> k_f16(k_f32.size());
        for (size_t i = 0; i < k_f32.size(); ++i) k_f16[i] = ggml_fp32_to_fp16(k_f32[i]);
        ggml_backend_tensor_set(k_raw, k_f16.data(), (size_t) cell * k_raw->nb[1], k_f16.size() * sizeof(ggml_fp16_t));
    } else if (k_raw->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(k_raw, k_f32.data(), (size_t) cell * k_raw->nb[1], k_f32.size() * sizeof(float));
    } else {
        CHECK(false && "unexpected test KV type");
    }
}

std::vector<float> read_k_cell_f32(const llama_kv_cache * kv, int32_t tgt_lid, int32_t cell) {
    ggml_tensor * k_raw = kv->get_k_raw(tgt_lid);
    CHECK(k_raw != nullptr);
    const int32_t d = (int32_t) k_raw->ne[0];
    std::vector<float> out((size_t) d);
    if (k_raw->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> buf((size_t) d);
        ggml_backend_tensor_get(k_raw, buf.data(), (size_t) cell * k_raw->nb[1], buf.size() * sizeof(ggml_fp16_t));
        for (int32_t i = 0; i < d; ++i) out[i] = ggml_fp16_to_fp32(buf[i]);
    } else if (k_raw->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(k_raw, out.data(), (size_t) cell * k_raw->nb[1], out.size() * sizeof(float));
    } else {
        CHECK(false && "unexpected test KV type");
    }
    return out;
}

// Analytical reference block-mean sparse selector matching dspine_select_block_mean_kv_cells.
std::vector<int32_t> reference_bm_select(
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        int32_t                      tgt_lid,
        const float                * x_in,
        int32_t                      anc_pos,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      w_loc) {
    constexpr int32_t k_blk  = 64;
    constexpr int32_t k_sink = 64;
    const int32_t N = (int32_t) cells_in.size();
    if (N <= k_sel) {
        return cells_in;
    }
    const int32_t mid_lo   = k_sink;
    const int32_t mid_hi   = N - w_loc;
    const int32_t mid_len  = mid_hi - mid_lo;
    const int32_t mid_bud  = k_sel - k_sink - w_loc;
    const int32_t n_full   = mid_len / k_blk;
    const int32_t tail_len = mid_len % k_blk;
    const int32_t n_blocks = n_full + (tail_len > 0 ? 1 : 0);
    const int32_t n_k_dim  = kNHeadKv * kNHd;

    auto mean_range = [&](int32_t i0, int32_t i1) {
        std::vector<float> m((size_t) n_k_dim, 0.0f);
        for (int32_t i = i0; i < i1; ++i) {
            auto r = read_k_cell_f32(tgt_kv, tgt_lid, cells_in[i]);
            for (int32_t d = 0; d < n_k_dim; ++d) m[d] += r[d];
        }
        const float inv = 1.0f / (float) (i1 - i0);
        for (float & v : m) v *= inv;
        return m;
    };

    const auto sink_m = mean_range(0, k_sink);
    const auto loc_m  = mean_range(std::max<int32_t>(0, N - k_blk), N);
    std::vector<std::vector<float>> blk_m((size_t) n_blocks);
    for (int32_t b = 0; b < n_blocks; ++b) {
        const int32_t p0 = mid_lo + b * k_blk;
        const int32_t p1 = std::min<int32_t>(mid_hi, p0 + k_blk);
        blk_m[b] = mean_range(p0, p1);
    }

    const auto q = reference_target_q(model_tgt, tgt_lid, x_in, anc_pos);
    const float kq_scale = 1.0f / std::sqrt((float) kNHd);
    const int32_t gqa_grp = kNHead / kNHeadKv;

    std::vector<float> scores((size_t) n_blocks, 0.0f);
    for (int32_t h = 0; h < kNHead; ++h) {
        const float * qh = q.data() + (size_t) h * kNHd;
        const int32_t kh = std::min<int32_t>(h / gqa_grp, kNHeadKv - 1);
        const size_t koff = (size_t) kh * kNHd;
        auto dot_hd = [&](const std::vector<float> & k) {
            float acc = 0.0f;
            for (int32_t d = 0; d < kNHd; ++d) acc += qh[d] * k[koff + d];
            return acc * kq_scale;
        };
        const float s_sink = dot_hd(sink_m);
        const float s_loc  = dot_hd(loc_m);
        float max_l = std::max(s_sink, s_loc);
        std::vector<float> ls((size_t) n_blocks);
        for (int32_t b = 0; b < n_blocks; ++b) {
            ls[b] = dot_hd(blk_m[b]);
            if (ls[b] > max_l) max_l = ls[b];
        }
        float denom = std::exp(s_sink - max_l) + std::exp(s_loc - max_l);
        for (int32_t b = 0; b < n_blocks; ++b) denom += std::exp(ls[b] - max_l);
        for (int32_t b = 0; b < n_blocks; ++b) scores[b] += std::exp(ls[b] - max_l) / denom;
    }

    std::vector<int32_t> order((size_t) n_blocks);
    for (int32_t b = 0; b < n_blocks; ++b) order[b] = b;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a > b;
    });

    std::vector<std::pair<int32_t, int32_t>> chosen;
    int32_t taken = 0;
    for (int32_t b : order) {
        if (taken >= mid_bud) break;
        const int32_t p0 = mid_lo + b * k_blk;
        const int32_t p1 = std::min<int32_t>(mid_hi, p0 + k_blk);
        const int32_t av = std::min<int32_t>(p1 - p0, mid_bud - taken);
        chosen.emplace_back(b, av);
        taken += av;
    }
    std::sort(chosen.begin(), chosen.end(),
              [](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                  return a.first < b.first;
              });

    std::vector<int32_t> out;
    out.insert(out.end(), cells_in.begin(), cells_in.begin() + k_sink);
    for (const auto & item : chosen) {
        const int32_t p0 = mid_lo + item.first * k_blk;
        out.insert(out.end(), cells_in.begin() + p0, cells_in.begin() + p0 + item.second);
    }
    out.insert(out.end(), cells_in.end() - w_loc, cells_in.end());
    return out;
}

void test_env_config_parsing() {
    auto parse_map = [](const std::map<std::string, std::string> & kv) {
        return llama_dspine_env_config::from_lookup([&](const char * name) -> const char * {
            auto it = kv.find(name);
            return (it != kv.end()) ? it->second.c_str() : nullptr;
        });
    };

    const auto def = parse_map({});
    CHECK(def.loaded);
    CHECK(def.fallback_mode == 0);
    CHECK(def.fallback_wloc == 0);
    CHECK(def.k_sel_ovr == 0);

    for (int m = 0; m <= 3; ++m) {
        const auto cfg = parse_map({
            { "LLAMA_DSPINE_FALLBACK_MODE", std::to_string(m) },
            { "LLAMA_DSPINE_FALLBACK_WLOC", "128" },
            { "LLAMA_DSPINE_K_SEL",         "512" },
        });
        CHECK(cfg.fallback_mode == m);
        CHECK(cfg.fallback_wloc == 128);
        CHECK(cfg.k_sel_ovr == 512);
    }

    const auto bad = parse_map({
        { "LLAMA_DSPINE_FALLBACK_MODE", "not_a_number" },
        { "LLAMA_DSPINE_FALLBACK_WLOC", "" },
    });
    CHECK(bad.fallback_mode == 0);
    CHECK(bad.fallback_wloc == 0);

    // Verify fallback_mode=0/1 helper invariants stay intact
    std::vector<int32_t> cells(400);
    for (int32_t i = 0; i < 400; ++i) cells[i] = i;
    auto c0 = cells;
    llama_dspine_env_config::select_fallback_kv_cells(c0, 256, 64, 0);
    CHECK(c0.size() == 256);
    CHECK(c0.front() == 0 && c0.back() == 399);
    auto c1 = cells;
    llama_dspine_env_config::select_fallback_kv_cells(c1, 256, 64, 1);
    CHECK(c1.size() == 256);
    CHECK(c1.front() == 0 && c1.back() == 399);

    std::printf("[PASS] test_env_config_parsing\n");
}

void test_minicpm5_tail_cap_capture() {
    const std::string tgt_path = make_tmp_path("minicpm5_tail");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_F32, 1001);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model = llama_model_load_from_file(tgt_path.c_str(), mp);
    CHECK(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 256;
    cp.n_batch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;

    // Reference context: full capture (tail_rows = 0)
    llama_context * ctx_full = llama_init_from_model(model, cp);
    CHECK(ctx_full != nullptr);
    llama_set_embeddings_layer_inp(ctx_full, 1, true);
    llama_set_embeddings_layer_inp(ctx_full, 5, true);
    llama_set_embeddings_layer_inp_tail_rows(ctx_full, 0);
    decode_tokens(ctx_full, 0, 20);
    CHECK(llama_get_embeddings_layer_inp_row_offset(ctx_full) == 0);
    const float * full_l1 = llama_get_embeddings_layer_inp(ctx_full, 1);
    const float * full_l5 = llama_get_embeddings_layer_inp(ctx_full, 5);
    CHECK(full_l1 != nullptr && full_l5 != nullptr);
    CHECK(llama_get_embeddings_layer_inp(ctx_full, 2) == nullptr);

    // Tail-capped context: tail_rows = 8 on a 20-token prompt -> captures rows [12..19]
    llama_context * ctx_tail = llama_init_from_model(model, cp);
    CHECK(ctx_tail != nullptr);
    llama_set_embeddings_layer_inp(ctx_tail, 1, true);
    llama_set_embeddings_layer_inp(ctx_tail, 5, true);
    llama_set_embeddings_layer_inp_tail_rows(ctx_tail, 8);
    decode_tokens(ctx_tail, 0, 20);
    CHECK(llama_get_embeddings_layer_inp_row_offset(ctx_tail) == 12);
    const float * tail_l1 = llama_get_embeddings_layer_inp(ctx_tail, 1);
    const float * tail_l5 = llama_get_embeddings_layer_inp(ctx_tail, 5);
    CHECK(tail_l1 != nullptr && tail_l5 != nullptr);
    CHECK(llama_get_embeddings_layer_inp(ctx_tail, 2) == nullptr);

    for (int32_t r = 0; r < 8; ++r) {
        for (int32_t d = 0; d < kH; ++d) {
            const float a1 = full_l1[(size_t) (12 + r) * kH + d];
            const float b1 = tail_l1[(size_t) r * kH + d];
            const float a5 = full_l5[(size_t) (12 + r) * kH + d];
            const float b5 = tail_l5[(size_t) r * kH + d];
            CHECK(std::isfinite(b1) && std::isfinite(b5));
            CHECK(std::fabs(a1 - b1) < 1e-5f);
            CHECK(std::fabs(a5 - b5) < 1e-5f);
        }
    }

    llama_free(ctx_tail);
    llama_free(ctx_full);
    llama_model_free(model);
    std::remove(tgt_path.c_str());
    std::printf("[PASS] test_minicpm5_tail_cap_capture\n");
}

void run_bm_quant_case(const char * label, ggml_type wq_type, bool force_opaque_fallback, uint32_t seed) {
    const std::string tgt_path = make_tmp_path(std::string("tgt_") + label);
    const std::string dft_path = make_tmp_path(std::string("dft_") + label);
    write_minicpm5_target_gguf(tgt_path, wq_type, seed);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, seed + 50);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    // Simulate opaque-repacked W_q on ref layer (5) to test dequant -> Q8_0 fallback path
    void * saved_extra = model_tgt->layers[5].wq->extra;
    int dummy_extra = 1;
    if (force_opaque_fallback) {
        model_tgt->layers[5].wq->extra = &dummy_extra;
    }

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 1024;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 4;
    cp_tgt.n_threads_batch = 4;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 1024;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 4;
    cp_dft.n_threads_batch = 4;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    // Warmup must succeed on pure llama_kv_cache target (0-GDN)
    CHECK(llama_dspine_warmup(ctx_dft));

    // Populate 448 tokens = 64 sink + 5 full mid blocks (320) + 64 local
    constexpr int32_t N = 448;
    decode_tokens(ctx_tgt, 0, N);
    const auto * tgt_kv = dynamic_cast<const llama_kv_cache *>(ctx_tgt->get_memory());
    CHECK(tgt_kv != nullptr);

    std::vector<float> h_prev = make_rand(kH, seed + 500, 0.4f);
    std::vector<float> aux_prev = make_rand(5 * kH, seed + 501, 0.4f);
    const int32_t anc_pos = N - 1;

    // Plant strong positive K direction matching target Q(blk.5) into middle blocks 1 and 3
    // (tap_idx for ref_lid=5 is index 4 in tgt_lids={0,1,2,3,5}).
    const float * x_tap5 = aux_prev.data() + 4 * kH;
    const auto q_ref = reference_target_q(model_tgt, 5, x_tap5, anc_pos);
    std::vector<float> k_peak(kNHeadKv * kNHd, 0.0f);
    std::vector<float> k_neg (kNHeadKv * kNHd, 0.0f);
    for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
        const int32_t gqa = kNHead / kNHeadKv;
        for (int32_t d = 0; d < kNHd; ++d) {
            float s = 0.0f;
            for (int32_t h = kh * gqa; h < (kh + 1) * gqa; ++h) {
                s += q_ref[(size_t) h * kNHd + d];
            }
            k_peak[(size_t) kh * kNHd + d] =  2.0f * s;
            k_neg [(size_t) kh * kNHd + d] = -1.5f * s;
        }
    }
    for (int32_t c = 0; c < N; ++c) {
        const bool in_peak_b1 = (c >= 64 + 1 * 64 && c < 64 + 2 * 64);
        const bool in_peak_b3 = (c >= 64 + 3 * 64 && c < 64 + 4 * 64);
        write_k_cell_f32(tgt_kv, 5, c, (in_peak_b1 || in_peak_b3) ? k_peak : k_neg);
    }

    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 2;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;

    llama_dspine_step_input inp{};
    inp.anc_tok    = 5;
    inp.anc_pos    = anc_pos;
    inp.seq_id     = 0;
    inp.h_prev     = h_prev.data();
    inp.aux_prev   = aux_prev.data();
    inp.valid_prev = true;
    inp.qsa_n_kv   = -1;

    llama_token out_toks[4] = { -1, -1, -1, -1 };
    const int32_t n_out = llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4);
    CHECK(n_out == 4);
    for (int32_t i = 0; i < 4; ++i) {
        CHECK(out_toks[i] >= 0 && out_toks[i] < kNVocab);
    }

    // Verify q_cache metadata & exact RoPE inv_freq parity
    const auto & qc = st.bm_proxy.q_cache[0];
    CHECK(qc.valid);
    CHECK(qc.tgt_lid == 5);
    CHECK(qc.aux_tap_idx == 4);
    if (force_opaque_fallback) {
        CHECK(qc.wq_type == GGML_TYPE_Q8_0);
        CHECK(!qc.wq_raw.empty());
    } else {
        CHECK(qc.wq_type == wq_type);
        CHECK(!qc.wq_raw.empty());
    }
    CHECK((int32_t) qc.inv_freq.size() == kNRot / 2);
    for (int32_t i = 0; i < kNRot / 2; ++i) {
        const float expected = std::pow(kFreqBase, -2.0f * (float) i / (float) kNRot);
        CHECK(std::fabs(qc.inv_freq[i] - expected) < 1e-7f);
    }

    // Verify selected cells match exact analytical F32 reference
    std::vector<int32_t> cells_all(N);
    for (int32_t i = 0; i < N; ++i) cells_all[i] = i;
    const auto ref_sel = reference_bm_select(model_tgt, tgt_kv, 5, x_tap5, anc_pos, cells_all, 256, 64);
    CHECK(ref_sel.size() == 256);
    CHECK(st.qsa_n_kv == 256);
    for (int32_t li = 0; li < kDftLayer; ++li) {
        CHECK(st.qsa_sel_slots[li] == ref_sel);
    }
    // Specifically verify planted blocks 1 [128..191] and 3 [256..319] were selected
    CHECK(st.qsa_sel_slots[0][64]  == 128);
    CHECK(st.qsa_sel_slots[0][127] == 191);
    CHECK(st.qsa_sel_slots[0][128] == 256);
    CHECK(st.qsa_sel_slots[0][191] == 319);
    CHECK(st.qsa_sel_slots[0][192] == 384);
    CHECK(st.qsa_sel_slots[0][255] == 447);

    // Multi-thread determinism check: n_threads = 1 vs 4 vs 8
    const auto baseline_sel = st.qsa_sel_slots[0];
    for (int32_t nthr : { 1, 8 }) {
        llama_context_params cp_t = cp_dft;
        cp_t.n_threads = nthr;
        cp_t.n_threads_batch = nthr;
        llama_context * ctx_t = llama_init_from_model(model_dft, cp_t);
        CHECK(ctx_t != nullptr);
        auto & st_t = ctx_t->dspine_step();
        st_t.env_cfg.loaded        = true;
        st_t.env_cfg.fallback_mode = 2;
        st_t.env_cfg.fallback_wloc = 64;
        st_t.env_cfg.k_sel_ovr     = 256;
        llama_token toks_t[4] = { -1, -1, -1, -1 };
        CHECK(llama_dspine_draft_step(ctx_t, &inp, toks_t, 4) == 4);
        CHECK(st_t.qsa_sel_slots[0] == baseline_sel);
        llama_free(ctx_t);
    }

    model_tgt->layers[5].wq->extra = saved_extra;
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] run_bm_quant_case (%s)\n", label);
}

void test_bm_edge_cases_warm_cache_and_mode3() {
    const std::string tgt_path = make_tmp_path("tgt_edges");
    const std::string dft_path = make_tmp_path("dft_edges");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_Q8_0, 2026);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, 2099);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 1024;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 4;
    cp_tgt.n_threads_batch = 4;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 1024;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 4;
    cp_dft.n_threads_batch = 4;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    const auto * tgt_kv = dynamic_cast<const llama_kv_cache *>(ctx_tgt->get_memory());
    CHECK(tgt_kv != nullptr);

    std::vector<float> h_prev   = make_rand(kH, 701, 0.3f);
    std::vector<float> aux_prev = make_rand(5 * kH, 702, 0.3f);
    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 2;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;

    auto run_step = [&](int32_t anc_pos, bool valid_prev = true) {
        llama_dspine_step_input inp{};
        inp.anc_tok    = 3;
        inp.anc_pos    = anc_pos;
        inp.seq_id     = 0;
        inp.h_prev     = h_prev.data();
        inp.aux_prev   = aux_prev.data();
        inp.valid_prev = valid_prev;
        inp.qsa_n_kv   = -1;
        llama_token out_toks[4] = {};
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4) == 4);
    };

    // 1. Short-context passthrough: N = 100 <= k_sel = 256
    decode_tokens(ctx_tgt, 0, 100);
    run_step(99);
    CHECK(st.qsa_n_kv == 100);
    CHECK((int32_t) st.qsa_sel_slots[0].size() == 100);
    for (int32_t i = 0; i < 100; ++i) CHECK(st.qsa_sel_slots[0][i] == i);

    // 2. Odd / unaligned boundary sizes (including partial tail blocks)
    //    Decode incrementally through N = 257 (mid=129: 2 full + 1 tail), 319 (mid=191: 2 full + 63 tail),
    //    320 (mid=192: 3 full), 385 (mid=257: 4 full + 1 tail).
    int32_t cur_n = 100;
    for (int32_t target_n : { 257, 319, 320, 385 }) {
        decode_tokens(ctx_tgt, cur_n, target_n - cur_n);
        cur_n = target_n;

        // Plant the tail block (if any) as highest-scoring to verify exact k_sel budget & intact w_loc!
        const int32_t anc_pos = cur_n - 1;
        const auto q5 = reference_target_q(model_tgt, 5, aux_prev.data() + 4 * kH, anc_pos);
        std::vector<float> k_hi(kNHeadKv * kNHd, 0.0f);
        std::vector<float> k_lo(kNHeadKv * kNHd, 0.0f);
        for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
            const int32_t gqa = kNHead / kNHeadKv;
            for (int32_t d = 0; d < kNHd; ++d) {
                float s = 0.0f;
                for (int32_t h = kh * gqa; h < (kh + 1) * gqa; ++h) s += q5[(size_t) h * kNHd + d];
                k_hi[(size_t) kh * kNHd + d] =  2.0f * s;
                k_lo[(size_t) kh * kNHd + d] = -1.5f * s;
            }
        }
        const int32_t mid_hi   = cur_n - 64;
        const int32_t n_full   = (mid_hi - 64) / 64;
        const int32_t tail_lo  = 64 + n_full * 64;
        // Force cold rebuild after overwriting K cells in-place
        st.bm_proxy.k_cache[0] = {};
        for (int32_t c = 0; c < cur_n; ++c) {
            const bool is_tail = (tail_lo < mid_hi && c >= tail_lo && c < mid_hi);
            const bool is_blk0 = (c >= 64 && c < 128);
            write_k_cell_f32(tgt_kv, 5, c, (is_tail || is_blk0) ? k_hi : k_lo);
        }

        run_step(anc_pos);
        CHECK(st.qsa_n_kv == 256);
        const auto & sel = st.qsa_sel_slots[0];
        CHECK(sel.size() == 256);
        // Strictly ascending, sink [0..63] intact, local [cur_n-64..cur_n-1] intact
        for (size_t i = 1; i < sel.size(); ++i) CHECK(sel[i] > sel[i - 1]);
        for (int32_t i = 0; i < 64; ++i) CHECK(sel[i] == i);
        for (int32_t i = 0; i < 64; ++i) CHECK(sel[256 - 64 + i] == cur_n - 64 + i);

        // Compare against exact analytical reference
        std::vector<int32_t> cells_all(cur_n);
        for (int32_t i = 0; i < cur_n; ++i) cells_all[i] = i;
        const auto ref = reference_bm_select(model_tgt, tgt_kv, 5, aux_prev.data() + 4 * kH, anc_pos, cells_all, 256, 64);
        CHECK(sel == ref);
    }

    // 3. Deterministic tie-breaking: identical keys across all middle blocks -> higher block indices win
    st.bm_proxy.k_cache[0] = {};
    const std::vector<float> k_const(kNHeadKv * kNHd, 0.25f);
    for (int32_t c = 0; c < cur_n; ++c) write_k_cell_f32(tgt_kv, 5, c, k_const);
    run_step(cur_n - 1);
    {
        std::vector<int32_t> cells_all(cur_n);
        for (int32_t i = 0; i < cur_n; ++i) cells_all[i] = i;
        const auto ref = reference_bm_select(model_tgt, tgt_kv, 5, aux_prev.data() + 4 * kH, cur_n - 1, cells_all, 256, 64);
        CHECK(st.qsa_sel_slots[0] == ref);
        // Last middle token (cur_n - 65) must be included since highest block index wins ties
        CHECK(std::find(st.qsa_sel_slots[0].begin(), st.qsa_sel_slots[0].end(), cur_n - 65) != st.qsa_sel_slots[0].end());
    }

    // 4. Warm-step 2-segment incremental KV DMA parity across multiple steps & block boundary
    st.bm_proxy.k_cache[0] = {};
    // Reset to natural decoded keys via fresh clear + decode of 384 tokens
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    decode_tokens(ctx_tgt, 0, 384);
    cur_n = 384;
    run_step(cur_n - 1); // cold start
    CHECK(st.bm_proxy.k_cache[0].n_full_blocks == 4); // (384 - 64 - 64) / 64 = 4

    // Advance by small steps (+5, +7, +12, +16, +16, +16 = +72 total, crossing a full block boundary)
    for (int32_t delta : { 5, 7, 12, 16, 16, 16 }) {
        decode_tokens(ctx_tgt, cur_n, delta);
        cur_n += delta;
        run_step(cur_n - 1); // warm incremental 2-segment DMA path
    }
    CHECK(st.bm_proxy.k_cache[0].n_full_blocks == 5); // (456 - 128) / 64 = 5
    const auto warm_sel       = st.qsa_sel_slots[0];
    const auto warm_blk_means = st.bm_proxy.k_cache[0].blk_means;
    const auto warm_sink_mean = st.bm_proxy.k_cache[0].sink_mean;

    // Force cold recompute on identical KV state and compare
    st.bm_proxy.k_cache[0] = {};
    run_step(cur_n - 1);
    CHECK(st.qsa_sel_slots[0] == warm_sel);
    CHECK(st.bm_proxy.k_cache[0].blk_means.size() == warm_blk_means.size());
    for (size_t i = 0; i < warm_blk_means.size(); ++i) {
        CHECK(std::fabs(st.bm_proxy.k_cache[0].blk_means[i] - warm_blk_means[i]) < 1e-6f);
    }
    for (size_t i = 0; i < warm_sink_mean.size(); ++i) {
        CHECK(std::fabs(st.bm_proxy.k_cache[0].sink_mean[i] - warm_sink_mean[i]) < 1e-6f);
    }

    // 5. Safe fallback when k_sel <= k_sink or mid_budget < 64
    st.env_cfg.k_sel_ovr     = 32;
    st.env_cfg.fallback_wloc = 16;
    run_step(cur_n - 1);
    CHECK(st.qsa_n_kv == 32);
    CHECK(st.qsa_sel_slots[0].size() == 32);

    st.env_cfg.k_sel_ovr     = 256;
    st.env_cfg.fallback_wloc = 224; // mid_budget = 256 - 64 - 224 < 0 -> clamped w_loc=192, mid_budget=0
    run_step(cur_n - 1);
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.qsa_sel_slots[0].size() == 256);

    // 6. NaN resilience (no crash/UB in partial_sort)
    st.env_cfg.k_sel_ovr     = 256;
    st.env_cfg.fallback_wloc = 64;
    st.bm_proxy.k_cache[0] = {};
    {
        std::vector<float> k_nan(kNHeadKv * kNHd, std::numeric_limits<float>::quiet_NaN());
        write_k_cell_f32(tgt_kv, 5, 130, k_nan);
    }
    run_step(cur_n - 1);
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.qsa_sel_slots[0].size() == 256);

    // 7. Cache invalidation after llama_memory_clear + mode=3 per-layer specialization
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    decode_tokens(ctx_tgt, 0, 448);
    cur_n = 448;
    // Plant distinct peak blocks per draft layer:
    //   draft layer 0 -> tgt_lid=1 (tap_idx=1) -> peak block 0 [64..127] & block 1 [128..191]
    //   draft layer 1 -> tgt_lid=3 (tap_idx=3) -> peak block 2 [192..255] & block 3 [256..319]
    //   draft layer 2 -> tgt_lid=5 (tap_idx=4) -> peak block 0 [64..127] & block 4 [320..383]
    const int32_t l_tgt[3]  = { 1, 3, 5 };
    const int32_t l_tap[3]  = { 1, 3, 4 };
    const int32_t l_pk_a[3] = { 0, 2, 0 };
    const int32_t l_pk_b[3] = { 1, 3, 4 };
    for (int32_t li = 0; li < 3; ++li) {
        const auto ql = reference_target_q(model_tgt, l_tgt[li], aux_prev.data() + (size_t) l_tap[li] * kH, cur_n - 1);
        std::vector<float> kp(kNHeadKv * kNHd, 0.0f);
        std::vector<float> kn(kNHeadKv * kNHd, 0.0f);
        for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
            const int32_t gqa = kNHead / kNHeadKv;
            for (int32_t d = 0; d < kNHd; ++d) {
                float s = 0.0f;
                for (int32_t h = kh * gqa; h < (kh + 1) * gqa; ++h) s += ql[(size_t) h * kNHd + d];
                kp[(size_t) kh * kNHd + d] =  2.0f * s;
                kn[(size_t) kh * kNHd + d] = -1.5f * s;
            }
        }
        for (int32_t c = 0; c < cur_n; ++c) {
            const int32_t blk = (c >= 64 && c < cur_n - 64) ? ((c - 64) / 64) : -1;
            const bool is_pk = (blk == l_pk_a[li] || blk == l_pk_b[li]);
            write_k_cell_f32(tgt_kv, l_tgt[li], c, is_pk ? kp : kn);
        }
    }

    st.env_cfg.fallback_mode = 3;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;
    run_step(cur_n - 1);
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.qsa_sel_slots[0][64]  == 64 + l_pk_a[0] * 64);
    CHECK(st.qsa_sel_slots[0][128] == 64 + l_pk_b[0] * 64);
    CHECK(st.qsa_sel_slots[1][64]  == 64 + l_pk_a[1] * 64);
    CHECK(st.qsa_sel_slots[1][128] == 64 + l_pk_b[1] * 64);
    CHECK(st.qsa_sel_slots[2][64]  == 64 + l_pk_a[2] * 64);
    CHECK(st.qsa_sel_slots[2][128] == 64 + l_pk_b[2] * 64);
    CHECK(st.qsa_sel_slots[0] != st.qsa_sel_slots[1]);
    CHECK(st.qsa_sel_slots[1] != st.qsa_sel_slots[2]);

    // 8. Batched 2-seq draft call falls back cleanly to serial execution under mode>=2 + 0-GDN pure KV
    llama_dspine_step_input batch_inps[2] = {};
    for (int b = 0; b < 2; ++b) {
        batch_inps[b].anc_tok    = 3;
        batch_inps[b].anc_pos    = cur_n - 1;
        batch_inps[b].seq_id     = 0;
        batch_inps[b].h_prev     = h_prev.data();
        batch_inps[b].aux_prev   = aux_prev.data();
        batch_inps[b].valid_prev = true;
        batch_inps[b].qsa_n_kv   = -1;
    }
    llama_token   batch_out0[4]    = {};
    llama_token   batch_out1[4]    = {};
    llama_token * batch_out_ptr[2] = { batch_out0, batch_out1 };
    const int32_t batch_max[2]     = { 4, 4 };
    int32_t       batch_cnt[2]     = {};
    CHECK(llama_dspine_draft_batch(ctx_dft, 2, batch_inps, batch_out_ptr, batch_max, batch_cnt, nullptr) == 2);
    CHECK(batch_cnt[0] == 4 && batch_cnt[1] == 4);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_bm_edge_cases_warm_cache_and_mode3\n");
}

void test_0gdn_speculative_dspine_lifecycle() {
    const std::string tgt_path = make_tmp_path("tgt_spec");
    const std::string dft_path = make_tmp_path("dft_spec");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_Q4_K, 3001);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, 3002);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 512;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 2;
    cp_tgt.n_threads_batch = 2;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 512;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 2;
    cp_dft.n_threads_batch = 2;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    // Enable mode=2 on draft context before speculative init
    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 2;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;

    common_params_speculative sp{};
    sp.types                 = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
    sp.draft.ctx_tgt         = ctx_tgt;
    sp.draft.ctx_dft         = ctx_dft;
    sp.draft.mparams.path    = dft_path;
    sp.draft.n_max           = 4;
    sp.draft.n_max_explicit  = true;
    sp.draft.n_min           = 1;
    sp.draft.p_min           = 0.0f;

    common_speculative * spec = common_speculative_init(sp, /*n_seq=*/ 1);
    CHECK(spec != nullptr);
    CHECK(common_speculative_can_defer_process(spec));

    // Decode a 300-token prompt (> k_sel=256) and process tail batch through speculative-dspine (has_gdn == false)
    llama_tokens prompt(300);
    for (int32_t i = 0; i < 300; ++i) prompt[i] = (llama_token) (i % kNVocab);

    constexpr int32_t kChunk = 64;
    for (int32_t off = 0; off < 300; off += kChunk) {
        const int32_t cur = std::min<int32_t>(kChunk, 300 - off);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        batch.n_tokens = cur;
        for (int32_t i = 0; i < cur; ++i) {
            batch.token[i]     = prompt[off + i];
            batch.pos[i]       = off + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (off + i == 299) ? 1 : 0;
        }
        CHECK(llama_decode(ctx_tgt, batch) == 0);
        if (off + cur == 300) {
            CHECK(common_speculative_process(spec, batch));
        }
        llama_batch_free(batch);
    }

    common_speculative_begin(spec, 0, prompt);
    llama_tokens drafted;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting      = true;
    dp.n_max         = 4;
    dp.n_past        = 300;
    dp.id_last       = prompt.back();
    dp.prompt        = &prompt;
    dp.result        = &drafted;
    dp.deterministic = true;
    common_speculative_draft(spec);
    CHECK(!drafted.empty() && drafted.size() <= 4);
    for (llama_token t : drafted) {
        CHECK(t >= 0 && t < kNVocab);
    }
    // Verify mode=2 ran and trimmed 300 KV cells to exact k_sel=256
    CHECK(ctx_dft->dspine_step().qsa_n_kv == 256);

    common_speculative_free(spec);
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_0gdn_speculative_dspine_lifecycle\n");
}

void test_bm_seq_edit_invalidation_and_tail_rollback() {
    const std::string tgt_path = make_tmp_path("tgt_seq_edit");
    const std::string dft_path = make_tmp_path("dft_seq_edit");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_Q8_0, 4101);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, 4102);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 1024;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 2;
    cp_tgt.n_threads_batch = 2;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 1024;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 2;
    cp_dft.n_threads_batch = 2;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    llama_memory_t mem = llama_get_memory(ctx_tgt);
    const auto * tgt_kv = dynamic_cast<const llama_kv_cache *>(ctx_tgt->get_memory());
    CHECK(tgt_kv != nullptr);

    std::vector<float> h_prev   = make_rand(kH, 4201, 0.35f);
    std::vector<float> aux_prev = make_rand(5 * kH, 4202, 0.35f);
    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 2;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;

    auto run_step = [&](int32_t anc_pos) {
        llama_dspine_step_input inp{};
        inp.anc_tok    = 7;
        inp.anc_pos    = anc_pos;
        inp.seq_id     = 0;
        inp.h_prev     = h_prev.data();
        inp.aux_prev   = aux_prev.data();
        inp.valid_prev = true;
        inp.qsa_n_kv   = -1;
        llama_token out_toks[4] = {};
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4) == 4);
    };

    auto make_k_pair = [&](int32_t anc_pos, std::vector<float> & k_pos, std::vector<float> & k_neg) {
        const auto q5 = reference_target_q(model_tgt, 5, aux_prev.data() + 4 * kH, anc_pos);
        k_pos.assign(kNHeadKv * kNHd, 0.0f);
        k_neg.assign(kNHeadKv * kNHd, 0.0f);
        const int32_t gqa = kNHead / kNHeadKv;
        for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
            for (int32_t d = 0; d < kNHd; ++d) {
                float s = 0.0f;
                for (int32_t h = kh * gqa; h < (kh + 1) * gqa; ++h) s += q5[(size_t) h * kNHd + d];
                k_pos[(size_t) kh * kNHd + d] =  2.0f * s;
                k_neg[(size_t) kh * kNHd + d] = -1.5f * s;
            }
        }
    };

    // 1. Turn 1: N = 448 (sink=64, 5 full mid blocks [64..383], local=64 [384..447])
    //    Plant peak blocks 0 [64..127] and 1 [128..191].
    decode_tokens(ctx_tgt, 0, 448);
    std::vector<float> k_pos, k_neg;
    make_k_pair(447, k_pos, k_neg);
    for (int32_t c = 0; c < 448; ++c) {
        const bool is_pk = (c >= 64 && c < 192);
        write_k_cell_f32(tgt_kv, 5, c, is_pk ? k_pos : k_neg);
    }
    run_step(447);
    CHECK(st.qsa_sel_slots[0][64]  == 64);
    CHECK(st.qsa_sel_slots[0][128] == 128);
    CHECK(st.bm_proxy.k_cache[0].n_full_blocks == 5);
    CHECK(st.bm_proxy.k_cache[0].cached_mid_hi_pos == 383);
    const uint64_t gen_t1      = st.bm_proxy.k_cache[0].edit_gen;
    const auto     blk_means_1 = st.bm_proxy.k_cache[0].blk_means;

    // 2. Tail-only speculative verify rollback: decode +6 (448..453), roll back [451..453]
    //    p0 = 451 > cached_mid_hi_pos = 383 -> warm cache HIT must be preserved!
    decode_tokens(ctx_tgt, 448, 6);
    CHECK(llama_memory_seq_rm(mem, 0, 451, -1));
    CHECK(tgt_kv->get_edit_gen() > gen_t1);
    CHECK(!tgt_kv->has_edit_since(gen_t1, 0, 383));

    // Corrupt cell 70 in k_raw[5] temporarily: a true warm hit will NOT re-read block 0!
    const auto saved_cell70 = read_k_cell_f32(tgt_kv, 5, 70);
    write_k_cell_f32(tgt_kv, 5, 70, std::vector<float>(kNHeadKv * kNHd, 99.0f));
    run_step(450);
    CHECK(st.bm_proxy.k_cache[0].blk_means == blk_means_1); // warm cache hit confirmed!
    write_k_cell_f32(tgt_kv, 5, 70, saved_cell70);

    // 3. Server slot reset via seq_rm(0, -1, -1) followed by N_old + 4 brand-new prompt!
    //    clear_generation() does NOT change, yet edit_gen/ring MUST invalidate k_cache!
    const uint64_t clear_gen_before = tgt_kv->clear_generation();
    const uint64_t edit_gen_before  = st.bm_proxy.k_cache[0].edit_gen;
    CHECK(llama_memory_seq_rm(mem, 0, -1, -1));
    CHECK(tgt_kv->clear_generation() == clear_gen_before);
    CHECK(tgt_kv->has_edit_since(edit_gen_before, 0, st.bm_proxy.k_cache[0].cached_mid_hi_pos));

    // Decode brand-new prompt of length 455 (= previous N 451 + 4 -> anc_pos 454 = prev 450 + 4)
    decode_tokens(ctx_tgt, 0, 455);
    make_k_pair(454, k_pos, k_neg);
    // Plant DIFFERENT peak blocks 3 [256..319] and 4 [320..383] (and negative in 0 & 1)
    for (int32_t c = 0; c < 455; ++c) {
        const bool is_pk = (c >= 256 && c < 384);
        write_k_cell_f32(tgt_kv, 5, c, is_pk ? k_pos : k_neg);
    }
    run_step(454);
    // Must pick NEW peak blocks 3 & 4 (NOT Turn 1's stale blocks 0 & 1)
    CHECK(st.qsa_sel_slots[0][64]  == 256);
    CHECK(st.qsa_sel_slots[0][128] == 320);

    // 4. Context shift via seq_rm(0, 64, 128) + seq_add(0, 128, -1, -64)
    const uint64_t edit_gen_pre_shift = st.bm_proxy.k_cache[0].edit_gen;
    CHECK(llama_memory_seq_rm(mem, 0, 64, 128));
    llama_memory_seq_add(mem, 0, 128, -1, -64);
    CHECK(tgt_kv->has_edit_since(edit_gen_pre_shift, 0, st.bm_proxy.k_cache[0].cached_mid_hi_pos));
    decode_tokens(ctx_tgt, 391, 68); // back up to 459 tokens (prev 455 + 4)
    run_step(458);
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.qsa_sel_slots[0].size() == 256);

    // 5. Ring overflow safety: >64 tail edits without an intervening draft step must return true conservatively
    const uint64_t base_gen = tgt_kv->get_edit_gen();
    for (int i = 0; i < 70; ++i) {
        decode_tokens(ctx_tgt, 459, 1);
        CHECK(llama_memory_seq_rm(mem, 0, 459, -1));
    }
    CHECK(tgt_kv->has_edit_since(base_gen, 0, 383));

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_bm_seq_edit_invalidation_and_tail_rollback\n");
}

void test_bm_hadamard_rotated_kv_fallback() {
    // n_hd = 64 (% 64 == 0) + Q8_0 KV enables Hadamard rotation (attn_rot_k_n == 64 > 0).
    constexpr int32_t kRotNHead = 4;
    constexpr int32_t kRotNHd   = 64;
    constexpr int32_t kRotNRot  = 64;
    constexpr int32_t kRotKDim  = kNHeadKv * kRotNHd; // 128

    const std::string tgt_path = make_tmp_path("tgt_hadamard");
    const std::string dft_path = make_tmp_path("dft_hadamard");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_Q8_0, 5101, kRotNHead, kRotNHd, kRotNRot);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, 5102, kRotNHead, kRotNHd, kRotNRot);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 1024;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 2;
    cp_tgt.n_threads_batch = 2;
    cp_tgt.type_k  = GGML_TYPE_Q8_0;
    cp_tgt.type_v  = GGML_TYPE_Q8_0;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    const auto * tgt_kv = dynamic_cast<const llama_kv_cache *>(ctx_tgt->get_memory());
    CHECK(tgt_kv != nullptr);
    CHECK(tgt_kv->get_attn_rot_k_n() == kRotNHd);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 1024;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 2;
    cp_dft.n_threads_batch = 2;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);
    CHECK(llama_dspine_warmup(ctx_dft));

    constexpr int32_t N = 448;
    decode_tokens(ctx_tgt, 0, N);

    // Plant rotated Q8_0 K rows directly into k_raw[5]:
    // local window [384..447] and planted blocks 1 [128..191] & 3 [256..319] share direction +u,
    // all other blocks have direction -u -> orthogonal-invariant K_loc · K_blk selects blocks 1 & 3.
    ggml_tensor * k_raw = tgt_kv->get_k_raw(5);
    CHECK(k_raw != nullptr && k_raw->type == GGML_TYPE_Q8_0 && k_raw->ne[0] == kRotKDim);
    const auto * q8_tc = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    CHECK(q8_tc != nullptr && q8_tc->from_float != nullptr);

    std::vector<float> u_pos(kRotKDim);
    std::vector<float> u_neg(kRotKDim);
    for (int32_t d = 0; d < kRotKDim; ++d) {
        const float v = (d % 2 == 0) ? 1.0f : -0.5f;
        u_pos[d] =  v;
        u_neg[d] = -v;
    }
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, kRotKDim);
    std::vector<uint8_t> q_pos(row_bytes), q_neg(row_bytes);
    q8_tc->from_float(u_pos.data(), q_pos.data(), kRotKDim);
    q8_tc->from_float(u_neg.data(), q_neg.data(), kRotKDim);
    for (int32_t c = 0; c < N; ++c) {
        const bool is_pos = (c >= 128 && c < 192) || (c >= 256 && c < 320) || (c >= 384);
        ggml_backend_tensor_set(k_raw, is_pos ? q_pos.data() : q_neg.data(), (size_t) c * k_raw->nb[1], row_bytes);
    }

    std::vector<float> h_prev   = make_rand(kH, 5201, 0.35f);
    std::vector<float> aux_prev = make_rand(5 * kH, 5202, 0.35f);
    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 2;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;

    llama_dspine_step_input inp{};
    inp.anc_tok    = 5;
    inp.anc_pos    = N - 1;
    inp.seq_id     = 0;
    inp.h_prev     = h_prev.data();
    inp.aux_prev   = aux_prev.data();
    inp.valid_prev = true;
    inp.qsa_n_kv   = -1;

    llama_token out_toks[4] = {};
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4) == 4);

    // Must bypass unrotated target Q projection when K is Hadamard-rotated
    CHECK(!st.bm_proxy.q_cache[0].valid);
    // Orthogonal-invariant K_loc · K_blk cosine proxy selects blocks 1 & 3 cleanly
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.qsa_sel_slots[0][64]  == 128);
    CHECK(st.qsa_sel_slots[0][127] == 191);
    CHECK(st.qsa_sel_slots[0][128] == 256);
    CHECK(st.qsa_sel_slots[0][191] == 319);
    CHECK(st.qsa_sel_slots[0][192] == 384);
    CHECK(st.qsa_sel_slots[0][255] == 447);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_bm_hadamard_rotated_kv_fallback\n");
}

// ── Test 8: Block-Mean (mode=2) Fragmented Unified-KV Split & Cold-Start Chunking ──

void test_bm_fragmented_kv_and_bounded_dma() {
    // Use n_head=2, n_head_kv=2, n_hd=256 with F32 KV (row_nb = 2048 B) so:
    //   split_gap_rows = 64 (128 KiB), chunk_rows = 192 (384 KiB), max_buf = 512 KiB.
    constexpr int32_t kBigNHd   = 256;
    constexpr int32_t kBigNHead = 2;
    constexpr size_t  kRowNb    = (size_t) kNHeadKv * (size_t) kBigNHd * sizeof(float); // 2048 B

    const std::string tgt_path = make_tmp_path("tgt_bm_frag");
    const std::string dft_path = make_tmp_path("dft_bm_frag");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_F32, 6101, kBigNHead, kBigNHd, kBigNHd);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, 6102, kBigNHead, kBigNHd, kBigNHd);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 1024;
    cp_tgt.n_batch         = 64;
    cp_tgt.n_seq_max       = 2;
    cp_tgt.kv_unified      = true;
    cp_tgt.n_threads       = 4;
    cp_tgt.n_threads_batch = 4;
    cp_tgt.type_k          = GGML_TYPE_F32;
    cp_tgt.type_v          = GGML_TYPE_F32;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx           = 1024;
    cp_dft.n_batch         = 64;
    cp_dft.n_threads       = 4;
    cp_dft.n_threads_batch = 4;
    cp_dft.ctx_other       = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    auto decode_seq = [](llama_context * ctx, llama_seq_id sid, int32_t pos0, int32_t n_tok) {
        int32_t done = 0;
        while (done < n_tok) {
            const int32_t chunk = std::min<int32_t>(64, n_tok - done);
            llama_batch batch = llama_batch_init(chunk, 0, 1);
            batch.n_tokens = chunk;
            for (int32_t i = 0; i < chunk; ++i) {
                batch.token[i]     = (llama_token) ((pos0 + done + i) % (kNVocab - 4) + 3);
                batch.pos[i]       = pos0 + done + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = sid;
                batch.logits[i]    = (done + i + 1 == n_tok) ? 1 : 0;
            }
            CHECK(llama_decode(ctx, batch) == 0);
            llama_batch_free(batch);
            done += chunk;
        }
    };

    // Slot 0 prefills 320 cells [0..319] (> k_sel=256 and > chunk_rows=192),
    // Slot 1 prefills 640 cells [320..959], then Slot 0 decodes at cell 960.
    decode_seq(ctx_tgt, 0, 0, 320);
    decode_seq(ctx_tgt, 1, 0, 640);
    int32_t s0_pos = 320;
    decode_seq(ctx_tgt, 0, s0_pos++, 1);

    const std::vector<float> h_prev   = make_rand(kH, 6201, 0.35f);
    const std::vector<float> aux_prev = make_rand(5 * kH, 6202, 0.35f);
    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 2;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 256;

    auto run_step = [&](int32_t anc_pos) {
        llama_dspine_step_input inp{};
        inp.anc_tok    = 5;
        inp.anc_pos    = anc_pos;
        inp.seq_id     = 0;
        inp.h_prev     = h_prev.data();
        inp.aux_prev   = aux_prev.data();
        inp.valid_prev = true;
        inp.qsa_n_kv   = -1;
        llama_token out_toks[4] = {};
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4) == 4);
    };

    // Cold step: chunked fetch caps bm_proxy.raw_k_buf capacity <= 512 KiB even across 961-cell span!
    run_step(s0_pos - 1);
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.bm_proxy.raw_k_buf.capacity() <= LLAMA_KV_SPAN_MAX_BUF_BYTES);
    CHECK(st.bm_proxy.last_dma_bytes <= 384u * kRowNb);

    // Warm step across Slot 1's 640-cell gap: loc64 splits into 2 runs instead of transferring 704 rows!
    decode_seq(ctx_tgt, 0, s0_pos++, 1);
    run_step(s0_pos - 1);
    CHECK(st.qsa_n_kv == 256);
    CHECK(st.bm_proxy.raw_k_buf.capacity() <= LLAMA_KV_SPAN_MAX_BUF_BYTES);
    CHECK(st.bm_proxy.last_dma_bytes <= 130u * kRowNb);
    CHECK(st.bm_proxy.last_dma_calls <= 4u);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_bm_fragmented_kv_and_bounded_dma\n");
}

} // namespace

int main() {
    llama_backend_init();

    test_env_config_parsing();
    test_minicpm5_tail_cap_capture();
    run_bm_quant_case("F32",           GGML_TYPE_F32,  /*force_opaque_fallback=*/ false, 1101);
    run_bm_quant_case("Q8_0",          GGML_TYPE_Q8_0, /*force_opaque_fallback=*/ false, 1102);
    run_bm_quant_case("Q4_K",          GGML_TYPE_Q4_K, /*force_opaque_fallback=*/ false, 1103);
    run_bm_quant_case("opaque_Q8_fb",  GGML_TYPE_Q4_K, /*force_opaque_fallback=*/ true,  1104);
    test_bm_edge_cases_warm_cache_and_mode3();
    test_0gdn_speculative_dspine_lifecycle();
    test_bm_seq_edit_invalidation_and_tail_rollback();
    test_bm_hadamard_rotated_kv_fallback();
    test_bm_fragmented_kv_and_bounded_dma();

    llama_backend_free();
    std::printf("ALL test-dspine-bm-sparse PASSED\n");
    return 0;
}
