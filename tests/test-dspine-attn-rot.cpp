// Host C++ unit & parity tests for DSpine2 / CLSM-DFlash QSA Hadamard KV rotation.
//
// When the target Qwen4Exp model uses quantized KV cache (e.g. -ctk q8_0 -ctv q8_0
// or q4_0), llama_kv_cache enables Hadamard rotation by default (attn_rot_k = true
// with nrot_k = 256 for head_dim = 256; attn_rot_v = true with nrot_v = 64).
// Target K/V stored in k_raw/v_raw are already rotated (H_k*K_pre, H_v*V_pre).
//
// Verifies:
//   1. Exact numerical parity of live-KV DSpine2 QSA (use_ext_clsm = false) across:
//      - F16/F16 unrotated baseline (attn_rot_k=0, attn_rot_v=0)
//      - Q8_0/Q8_0 rotated (attn_rot_k=1 [n=256], attn_rot_v=1 [n=64])
//      - Q4_0/Q4_0 rotated (attn_rot_k=1 [n=256], attn_rot_v=1 [n=64])
//      - Asymmetric K=Q8_0, V=F16 (attn_rot_k=1 [n=256], attn_rot_v=0)
//      - Asymmetric K=F16, V=Q8_0 (attn_rot_k=0, attn_rot_v=1 [n=64])
//      - Q8_0/Q8_0 with LLAMA_ATTN_ROT_DISABLE=1 (attn_rot_k=0, attn_rot_v=0)
//      - Target v_trans=true (FA disabled on target) with K=Q8_0, V=F16
//   2. Both QSA_FA=2 (FLASH_ATTN_EXT + dual-FA norm-ratio qsa_stats on GDN layers)
//      and QSA_FA=0 (explicit non-FA QSA) match the unrotated reference on BOTH
//      gmode=0 (non-GDN) and gmode=2 (GDN + qsa_stats) layers, with non-uniform
//      qsa_q_scale so rotating before vs after qsa_q_scale is strictly verified.
//   3. Zero extra rotation tensor/buffer allocations when attn_rot_k == false &&
//      attn_rot_v == false.
//   4. Consecutive draft steps reuse the cached graph deterministically.

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../ggml/src/ggml-backend-impl.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model-saver.h"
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

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

struct scoped_env {
    std::string key;
    bool        had_prev = false;
    std::string prev;

    scoped_env(const char * k, const char * v) : key(k) {
        const char * old = std::getenv(k);
        if (old != nullptr) {
            had_prev = true;
            prev = old;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~scoped_env() {
        if (had_prev) {
            setenv(key.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

static std::string make_tmp_path(const std::string & tag) {
    const char * dir = std::getenv("TMPDIR");
    if (!dir || !*dir) {
        dir = "/tmp";
    }
    return std::string(dir) + "/test_dspine_attn_rot_" + std::to_string((long) getpid()) + "_" + tag + ".gguf";
}

static bool silent_progress(float, void *) { return true; }

static void set_qwen4_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    std::normal_distribution<float> dis(0.0f, 3.0e-2f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

static gguf_context_ptr build_synth_qwen4_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_vocab     = 128;
    const uint32_t n_embd      = 2048;
    const uint32_t n_layer     = 8;
    const uint32_t n_head      = 8;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = 256; // triggers nrot_k=256 and nrot_v=64 when quantized!
    const uint32_t n_ff        = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4)); // layers 3, 7 are full-attn QSA
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         uint32_t(64));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    comp_ratios[3] = 4;
    comp_ratios[7] = 4;
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));

    // Match DSpine2 GDN state shape: [128, 128, 32]
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(32));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(4096));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(16));

    return ret;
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

static void write_synth_dspine_gguf(const std::string & path, uint32_t seed) {
    constexpr int32_t n_layer   = 2;
    constexpr int32_t H         = 2048;
    constexpr int32_t n_ff      = 128;
    constexpr int32_t n_head    = 16;
    constexpr int32_t n_head_kv = 2;
    constexpr int32_t n_hd      = 256;
    constexpr int32_t B         = 7;
    constexpr int32_t n_vocab   = 128;
    constexpr int32_t n_sl      = 64;

    const std::vector<int32_t> qsa_layers = { 3, 7 };
    const std::vector<int32_t> gdn_layers = { -1, 6 };
    const std::vector<int32_t> gdn_modes  = { 0, 2 }; // tests BOTH gmode=0 (non-GDN) and gmode=2 (GDN + qsa_stats)

    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "dspine");
    gguf_set_val_str(b.ctx, "general.name", "test-dspine-attn-rot");
    gguf_set_val_u32(b.ctx, "dspine.context_length", 128);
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
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", 128);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", 64);

    const int32_t tgt_lids[5] = { 0, 1, 2, 4, 5 };
    gguf_set_arr_data(b.ctx, "dspine.target_layers", GGUF_TYPE_INT32, tgt_lids, 5);
    gguf_set_arr_data(b.ctx, "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_modes", GGUF_TYPE_INT32, gdn_modes.data(), n_layer);
    add_dummy_vocab(b.ctx, n_vocab);

    std::mt19937 gen(seed);
    auto rvec = [&](int64_t n, float stdv = 0.04f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };

    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = (i * 2) % n_vocab;
    b.add_i32("dspine_shortlist.ids", { n_sl }, sl_ids);
    b.add_f32("output.weight", { H, n_sl }, rvec((int64_t) H * n_sl, 0.08f));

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
    b.add_f32("slot_init_embed",          { H, 6 },       rvec(6LL * H, 0.15f));
    b.add_f32("fc.weight",                { 6 * H, H },   rvec(6LL * H * H));
    b.add_f32("enc.output_norm.weight",   { H },          std::vector<float>(H, 1.0f));
    b.add_f32("layer_fusion_weights",     { 6, n_layer }, rvec(6LL * n_layer, 0.2f));
    b.add_f32("output_norm.weight",       { H },          std::vector<float>(H, 1.0f));

    for (int i = 0; i < n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.add_f32((p + "attn_norm.weight").c_str(),       { H },       std::vector<float>(H, 1.0f));
        b.add_f32((p + "ffn_norm.weight").c_str(),        { H },       std::vector<float>(H, 1.0f));
        b.add_f32((p + "ctx_inject_proj.weight").c_str(), { H, H },    rvec((int64_t) H * H));
        b.add_f32((p + "ctx_inject_gate").c_str(),        { H },       std::vector<float>(H, 0.25f));
        b.add_f32((p + "attn_conv_base").c_str(),         { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "attn_conv_proj.weight").c_str(),  { H, 512 },  rvec((int64_t) H * 512));
        b.add_f32((p + "ffn_conv_base").c_str(),          { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "ffn_conv_proj.weight").c_str(),   { H, 512 },  rvec((int64_t) H * 512));

        // Large enough Q/K/V/O weights so QSA attention strongly dominates the residual stream!
        b.add_f32((p + "attn_q.weight").c_str(),      { H, n_head * n_hd * 2 }, rvec((int64_t) H * n_head * n_hd * 2, 0.04f));
        b.add_f32((p + "attn_k.weight").c_str(),      { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.04f));
        b.add_f32((p + "attn_v.weight").c_str(),      { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.04f));
        b.add_f32((p + "attn_output.weight").c_str(), { n_head * n_hd, H },     rvec((int64_t) n_head * n_hd * H, 0.04f));
        b.add_f32((p + "attn_q_norm.weight").c_str(), { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_k_norm.weight").c_str(), { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_sinks.weight").c_str(),  { n_head }, std::vector<float>(n_head, -1.5f));

        // Non-uniform qsa_q_scale so rotating Q before vs after qsa_q_scale produces a large diff.
        auto qs = rvec(n_hd * n_head, 0.4f);
        for (float & x : qs) x += 1.0f;
        b.add_f32((p + "qsa_q_scale").c_str(), { n_hd, n_head }, qs);

        b.add_f32((p + "qsa_oadapt_down.weight").c_str(), { H, 256 }, rvec((int64_t) H * 256));
        b.add_f32((p + "qsa_oadapt_up.weight").c_str(),   { 256, H }, rvec(256LL * H));
        b.add_f32((p + "ffn_gate.weight").c_str(),        { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_up.weight").c_str(),          { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_down.weight").c_str(),        { n_ff, H }, rvec((int64_t) n_ff * H));

        if (gdn_modes[i] > 0) {
            b.add_f32((p + "gdn_q_proj.weight").c_str(),    { H, 2048 }, rvec((int64_t) H * 2048, 0.02f));
            b.add_f32((p + "gdn_conv_q").c_str(),           { 4, 2048 }, rvec(4LL * 2048, 0.2f));
            b.add_f32((p + "gdn_in_proj_z.weight").c_str(), { H, 4096 }, rvec((int64_t) H * 4096, 0.02f));
            b.add_f32((p + "gdn_norm.weight").c_str(),      { 128 },     std::vector<float>(128, 1.0f));
            b.add_f32((p + "gdn_out_proj.weight").c_str(),  { 4096, H }, rvec(4096LL * H, 0.02f));
            b.add_f32((p + "gdn_kv_proj.weight").c_str(),   { H, 6144 }, rvec((int64_t) H * 6144, 0.02f));
            b.add_f32((p + "gdn_conv_kv").c_str(),          { 4, 6144 }, rvec(4LL * 6144, 0.2f));
            b.add_f32((p + "gdn_in_proj_a.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
            b.add_f32((p + "gdn_in_proj_b.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
            b.add_f32((p + "gdn_dt_bias").c_str(),          { 32 },      std::vector<float>(32, 0.0f));
            b.add_f32((p + "gdn_a").c_str(),                { 32 },      std::vector<float>(32, -0.5f));
            b.add_f32((p + "clsm_base_scale").c_str(),      { H },       std::vector<float>(H, 0.25f));
            b.add_f32((p + "clsm_h_down.weight").c_str(),   { H, 128 },  rvec((int64_t) H * 128));
            b.add_f32((p + "clsm_s_down.weight").c_str(),   { 32, 128 }, rvec(32LL * 128, 0.25f));
            b.add_f32((p + "clsm_s_down.bias").c_str(),     { 128 },     std::vector<float>(128, 0.0f));
            b.add_f32((p + "clsm_gate_up.weight").c_str(),  { 128, H },  rvec(128LL * H, 0.15f));
        }
    }
    b.write(path);
}

struct run_result {
    std::vector<llama_token> tokens;
    std::vector<float>       h_raw;
    std::vector<float>       p1_logits;
    int32_t                  rot_k_n = 0;
    int32_t                  rot_v_n = 0;
    bool                     has_rot_buf = false;
    bool                     v_trans = false;
};

static run_result run_case(
        const llama_model * model_tgt,
        const llama_model * model_dft,
        ggml_type           type_k,
        ggml_type           type_v,
        bool                tgt_fa,
        int                 qsa_fa_mode,
        bool                disable_attn_rot,
        const std::vector<float> & h_prev,
        const std::vector<float> & aux_prev,
        const std::vector<float> & bnd34,
        const std::vector<float> & bnd38) {
    scoped_env env_rot("LLAMA_ATTN_ROT_DISABLE", disable_attn_rot ? "1" : nullptr);
    const std::string fa_str = std::to_string(qsa_fa_mode);
    scoped_env env_fa("LLAMA_DSPINE_QSA_FA", fa_str.c_str());

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx           = 128;
    ct_p.n_batch         = 32;
    ct_p.n_ubatch        = 32;
    ct_p.n_threads       = 2;
    ct_p.n_threads_batch = 2;
    ct_p.type_k          = type_k;
    ct_p.type_v          = type_v;
    ct_p.flash_attn_type = tgt_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
    CHECK(ctx_tgt != nullptr);

    // Prefill 12 tokens into target KV cache (populates rotated or unrotated K/V + GDN state)
    const std::vector<llama_token> prompt = { 3, 7, 11, 19, 23, 29, 31, 37, 41, 43, 47, 53 };
    llama_batch batch = llama_batch_init((int32_t) prompt.size(), 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    CHECK(llama_decode(ctx_tgt.get(), batch) == 0);
    llama_batch_free(batch);

    auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(ctx_tgt->get_memory());
    CHECK(mem_hyb != nullptr && mem_hyb->get_mem_attn() != nullptr);
    const llama_kv_cache * tgt_kv = mem_hyb->get_mem_attn();

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx           = 128;
    cd_p.n_batch         = 16;
    cd_p.n_ubatch        = 16;
    cd_p.n_threads       = 2;
    cd_p.n_threads_batch = 2;
    cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cd_p.ctx_other       = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
    CHECK(ctx_dft != nullptr);
    CHECK(llama_dspine_warmup(ctx_dft.get()));

    llama_dspine_step_input inp = {};
    inp.anc_tok        = prompt.back();
    inp.anc_pos        = (int32_t) prompt.size();
    inp.seq_id         = 0;
    inp.valid_prev     = true;
    inp.h_prev         = h_prev.data();
    inp.aux_prev       = aux_prev.data();
    inp.gdn_bnd_34     = bnd34.data();
    inp.gdn_bnd_38     = bnd38.data();
    inp.gdn_bnd_valid[0] = inp.gdn_bnd_valid[1] = inp.gdn_bnd_valid[2] = 1;
    inp.use_ext_clsm   = false;
    inp.qsa_n_kv       = -1; // read all live target KV cells
    inp.no_selector    = true;
    inp.capture_debug  = true;

    run_result r;
    r.tokens.assign(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft.get(), &inp, r.tokens.data(), 7) == 7);

    size_t n_h = 0, n_l = 0;
    const float * h_raw = llama_dspine_get_debug_h_raw(ctx_dft.get(), &n_h);
    const float * p1_l  = llama_dspine_get_debug_p1_logits(ctx_dft.get(), &n_l);
    CHECK(h_raw != nullptr && n_h == 7u * 2048u);
    CHECK(p1_l  != nullptr && n_l == 7u * 64u);
    r.h_raw.assign(h_raw, h_raw + n_h);
    r.p1_logits.assign(p1_l, p1_l + n_l);

    const auto & st = ctx_dft->dspine_step();
    r.rot_k_n     = st.qsa_rot_k_n;
    r.rot_v_n     = st.qsa_rot_v_n;
    r.has_rot_buf = (st.qsa_rot_buf != nullptr);
    r.v_trans     = tgt_kv->get_v_trans();

    // Verify graph reuse determinism on a second identical step
    std::vector<llama_token> toks2(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft.get(), &inp, toks2.data(), 7) == 7);
    const float * h_raw2 = llama_dspine_get_debug_h_raw(ctx_dft.get(), &n_h);
    const float * p1_l2  = llama_dspine_get_debug_p1_logits(ctx_dft.get(), &n_l);
    CHECK(toks2 == r.tokens);
    for (size_t i = 0; i < r.h_raw.size(); ++i) {
        CHECK(r.h_raw[i] == h_raw2[i]);
    }
    for (size_t i = 0; i < r.p1_logits.size(); ++i) {
        CHECK(r.p1_logits[i] == p1_l2[i]);
    }

    return r;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static const char * mock_htp0_dev_name(ggml_backend_dev_t) { return "HTP0"; }

// Verify dspine-graph.cpp preserves native K/V dtypes independently on HTP (without executing
// CPU compute on quantized ggml_concat) while keeping non-HTP and v_trans=true on F16.
static void verify_htp_native_kv_graph_types(
        const llama_model * model_tgt,
        const llama_model * model_dft,
        ggml_type           type_k,
        ggml_type           type_v,
        bool                tgt_fa,
        bool                mock_htp,
        ggml_type           exp_k,
        ggml_type           exp_v) {
    scoped_env env_fa("LLAMA_DSPINE_QSA_FA", "2");

    llama_context_params ct_p = llama_context_default_params();
    ct_p.n_ctx           = 128;
    ct_p.n_batch         = 32;
    ct_p.n_ubatch        = 32;
    ct_p.n_threads       = 2;
    ct_p.n_threads_batch = 2;
    ct_p.type_k          = type_k;
    ct_p.type_v          = type_v;
    ct_p.flash_attn_type = tgt_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
    CHECK(ctx_tgt != nullptr);

    llama_context_params cd_p = llama_context_default_params();
    cd_p.n_ctx           = 128;
    cd_p.n_batch         = 16;
    cd_p.n_ubatch        = 16;
    cd_p.n_threads       = 2;
    cd_p.n_threads_batch = 2;
    cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cd_p.ctx_other       = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
    CHECK(ctx_dft != nullptr);
    CHECK(llama_dspine_warmup(ctx_dft.get()));

    auto & st = ctx_dft->dspine_step();
    st.active        = true;
    st.n_seq         = 1;
    st.use_ext_clsm  = false;
    st.has_gdn_state = true;
    st.qsa_fa_mode   = 2;
    st.qsa_n_kv      = 12;
    st.qsa_n_kv_cap  = 57;
    st.n_prop_active = 7;

    llama_token    dummy_tok     = 3;
    llama_pos      dummy_pos     = 12;
    int32_t        dummy_nseq    = 1;
    llama_seq_id   dummy_sid     = 0;
    llama_seq_id * dummy_sid_ptr = &dummy_sid;
    int8_t         dummy_out     = 1;

    llama_ubatch ubatch = {};
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.token        = &dummy_tok;
    ubatch.pos          = &dummy_pos;
    ubatch.n_seq_id     = &dummy_nseq;
    ubatch.seq_id       = &dummy_sid_ptr;
    ubatch.seq_id_unq   = &dummy_sid;
    ubatch.output       = &dummy_out;

    llm_graph_result res(ctx_dft->graph_max_nodes(1));
    llm_graph_params gparams = {};
    gparams.arch                 = model_dft->arch;
    gparams.ctx                  = ctx_dft.get();
    gparams.hparams              = model_dft->hparams;
    gparams.cparams              = ctx_dft->get_cparams();
    gparams.ubatch               = ubatch;
    gparams.gtype                = LLM_GRAPH_TYPE_DECODER;
    gparams.dspine_active        = true;
    gparams.dspine_n_seq         = 1;
    gparams.dspine_n_prop_active = 7;
    gparams.dspine_qsa_n_kv      = 57;
    gparams.dspine_use_ext_clsm  = false;
    gparams.dspine_has_gdn_state = true;
    gparams.dspine_qsa_fa_mode   = 2;
    gparams.dspine_qsa_rot_k_n   = st.qsa_rot_k_n;
    gparams.dspine_qsa_rot_v_n   = st.qsa_rot_v_n;
    gparams.n_outputs            = 1;
    gparams.res                  = &res;

    auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(ctx_tgt->get_memory());
    CHECK(mem_hyb != nullptr && mem_hyb->get_mem_attn() != nullptr);
    const llama_kv_cache * tgt_kv = mem_hyb->get_mem_attn();
    ggml_tensor * k_raw0 = tgt_kv->get_k_raw(3);
    CHECK(k_raw0 != nullptr && k_raw0->buffer != nullptr);

    ggml_backend_device mock_dev = {};
    mock_dev.iface.get_name = mock_htp0_dev_name;
    ggml_backend_buffer_type_t wq_buft = model_dft->layers[0].wq->buffer->buft;
    ggml_backend_buffer_type_t kv_buft = k_raw0->buffer->buft;
    ggml_backend_dev_t saved_wq_dev = wq_buft->device;
    ggml_backend_dev_t saved_kv_dev = kv_buft->device;
    if (mock_htp) {
        wq_buft->device = &mock_dev;
        kv_buft->device = &mock_dev;
    }

    ggml_cgraph * gf = model_dft->build_graph(gparams);

    wq_buft->device = saved_wq_dev;
    kv_buft->device = saved_kv_dev;
    st.active       = false;

    CHECK(gf != nullptr);
    int n_fa = 0;
    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            CHECK(n->src[1] != nullptr && n->src[2] != nullptr);
            CHECK(n->src[1]->type == exp_k);
            CHECK(n->src[2]->type == exp_v);
            if (mock_htp) {
                CHECK(n->src[1]->op == GGML_OP_CONCAT && n->src[2]->op == GGML_OP_CONCAT);
                CHECK(n->src[1]->src[0]->type == exp_k && n->src[1]->src[1]->type == exp_k);
                CHECK(n->src[2]->src[0]->type == exp_v && n->src[2]->src[1]->type == exp_v);
            }
            ++n_fa;
        }
    }
    // 2 layers: L0 (gmode=0, 1 FA) + L1 (gmode=2, 2 FA) = 3 FA nodes
    CHECK(n_fa == 3);
}

} // namespace

int main() {
    llama_backend_init();

    // Build synthetic target Qwen4Exp model in memory (CPU-only for host test)
    auto gguf_tgt = build_synth_qwen4_gguf();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mp.devices = devs;
    size_t seed = 1337;
    llama_model_ptr model_tgt(llama_model_init_from_user(gguf_tgt.get(), set_qwen4_tensor_data, &seed, mp));
    CHECK(model_tgt != nullptr);

    const std::string dft_path = make_tmp_path("dft");
    write_synth_dspine_gguf(dft_path, 4242);
    llama_model_ptr model_dft(llama_model_load_from_file(dft_path.c_str(), mp));
    CHECK(model_dft != nullptr);
    CHECK(llama_model_is_dspine(model_dft.get()));

    constexpr int64_t H = 2048;
    std::mt19937 gen(777);
    auto rvec = [&](int64_t n, float stdv = 0.35f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };
    const auto h_prev   = rvec(H);
    const auto aux_prev = rvec(5 * H);
    const auto bnd34    = rvec(3 * H);
    const auto bnd38    = rvec(3 * H);

    // 1. Unrotated F16/F16 reference (both QSA_FA=2 and QSA_FA=0)
    const auto ref_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_F16, GGML_TYPE_F16, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto ref_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_F16, GGML_TYPE_F16, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(ref_fa2.rot_k_n == 0 && ref_fa2.rot_v_n == 0 && !ref_fa2.has_rot_buf);
    CHECK(ref_fa0.rot_k_n == 0 && ref_fa0.rot_v_n == 0 && !ref_fa0.has_rot_buf);
    std::printf("[F16/F16] FA2 vs FA0: max_dh=%.6f cos_h=%.6f max_dl=%.6f cos_l=%.6f\n",
            max_abs_diff(ref_fa2.h_raw, ref_fa0.h_raw),
            cosine_sim(ref_fa2.h_raw, ref_fa0.h_raw),
            max_abs_diff(ref_fa2.p1_logits, ref_fa0.p1_logits),
            cosine_sim(ref_fa2.p1_logits, ref_fa0.p1_logits));
    CHECK(cosine_sim(ref_fa2.h_raw, ref_fa0.h_raw) > 0.9999);
    CHECK(cosine_sim(ref_fa2.p1_logits, ref_fa0.p1_logits) > 0.9999);

    // 2. Default Q8_0/Q8_0 (attn_rot_k=256, attn_rot_v=64) - both QSA_FA=2 and QSA_FA=0
    const auto q8_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto q8_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(q8_fa2.rot_k_n == 256 && q8_fa2.rot_v_n == 64 && q8_fa2.has_rot_buf);
    CHECK(q8_fa0.rot_k_n == 256 && q8_fa0.rot_v_n == 64 && q8_fa0.has_rot_buf);
    std::printf("[Q8_0/Q8_0 rot] FA2 vs F16: max_dh=%.6f cos_h=%.6f max_dl=%.6f cos_l=%.6f\n",
            max_abs_diff(q8_fa2.h_raw, ref_fa2.h_raw),
            cosine_sim(q8_fa2.h_raw, ref_fa2.h_raw),
            max_abs_diff(q8_fa2.p1_logits, ref_fa2.p1_logits),
            cosine_sim(q8_fa2.p1_logits, ref_fa2.p1_logits));
    std::printf("[Q8_0/Q8_0 rot] FA0 vs F16: max_dh=%.6f cos_h=%.6f max_dl=%.6f cos_l=%.6f\n",
            max_abs_diff(q8_fa0.h_raw, ref_fa0.h_raw),
            cosine_sim(q8_fa0.h_raw, ref_fa0.h_raw),
            max_abs_diff(q8_fa0.p1_logits, ref_fa0.p1_logits),
            cosine_sim(q8_fa0.p1_logits, ref_fa0.p1_logits));
    std::printf("[Q8_0/Q8_0 rot] FA2 vs FA0: max_dh=%.6f cos_h=%.6f max_dl=%.6f cos_l=%.6f\n",
            max_abs_diff(q8_fa2.h_raw, q8_fa0.h_raw),
            cosine_sim(q8_fa2.h_raw, q8_fa0.h_raw),
            max_abs_diff(q8_fa2.p1_logits, q8_fa0.p1_logits),
            cosine_sim(q8_fa2.p1_logits, q8_fa0.p1_logits));
    CHECK(cosine_sim(q8_fa2.h_raw, ref_fa2.h_raw) > 0.999);
    CHECK(cosine_sim(q8_fa2.p1_logits, ref_fa2.p1_logits) > 0.999);
    CHECK(cosine_sim(q8_fa0.h_raw, ref_fa0.h_raw) > 0.999);
    CHECK(cosine_sim(q8_fa0.p1_logits, ref_fa0.p1_logits) > 0.999);
    CHECK(cosine_sim(q8_fa2.h_raw, q8_fa0.h_raw) > 0.9999);
    CHECK(cosine_sim(q8_fa2.p1_logits, q8_fa0.p1_logits) > 0.9999);
    CHECK(q8_fa2.tokens == ref_fa2.tokens);
    CHECK(q8_fa0.tokens == ref_fa0.tokens);

    // 3. Asymmetric K=Q8_0 (rot_k=256), V=F16 (rot_v=0)
    const auto kq8_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0, GGML_TYPE_F16, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto kq8_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0, GGML_TYPE_F16, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(kq8_fa2.rot_k_n == 256 && kq8_fa2.rot_v_n == 0 && kq8_fa2.has_rot_buf);
    CHECK(kq8_fa0.rot_k_n == 256 && kq8_fa0.rot_v_n == 0 && kq8_fa0.has_rot_buf);
    std::printf("[Q8_0/F16  rot] FA2 vs F16: cos_h=%.6f cos_l=%.6f | FA0 vs F16: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(kq8_fa2.h_raw, ref_fa2.h_raw), cosine_sim(kq8_fa2.p1_logits, ref_fa2.p1_logits),
            cosine_sim(kq8_fa0.h_raw, ref_fa0.h_raw), cosine_sim(kq8_fa0.p1_logits, ref_fa0.p1_logits));
    CHECK(cosine_sim(kq8_fa2.h_raw, ref_fa2.h_raw) > 0.999);
    CHECK(cosine_sim(kq8_fa0.h_raw, ref_fa0.h_raw) > 0.999);
    CHECK(kq8_fa2.tokens == ref_fa2.tokens);
    CHECK(kq8_fa0.tokens == ref_fa0.tokens);

    // 4. Asymmetric K=F16 (rot_k=0), V=Q8_0 (rot_v=64)
    const auto vq8_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_F16, GGML_TYPE_Q8_0, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto vq8_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_F16, GGML_TYPE_Q8_0, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(vq8_fa2.rot_k_n == 0 && vq8_fa2.rot_v_n == 64 && vq8_fa2.has_rot_buf);
    CHECK(vq8_fa0.rot_k_n == 0 && vq8_fa0.rot_v_n == 64 && vq8_fa0.has_rot_buf);
    std::printf("[F16/Q8_0  rot] FA2 vs F16: cos_h=%.6f cos_l=%.6f | FA0 vs F16: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(vq8_fa2.h_raw, ref_fa2.h_raw), cosine_sim(vq8_fa2.p1_logits, ref_fa2.p1_logits),
            cosine_sim(vq8_fa0.h_raw, ref_fa0.h_raw), cosine_sim(vq8_fa0.p1_logits, ref_fa0.p1_logits));
    CHECK(cosine_sim(vq8_fa2.h_raw, ref_fa2.h_raw) > 0.999);
    CHECK(cosine_sim(vq8_fa0.h_raw, ref_fa0.h_raw) > 0.999);
    CHECK(vq8_fa2.tokens == ref_fa2.tokens);
    CHECK(vq8_fa0.tokens == ref_fa0.tokens);

    // 5. Q4_0/Q4_0 rotated (attn_rot_k=256, attn_rot_v=64)
    const auto q4_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto q4_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(q4_fa2.rot_k_n == 256 && q4_fa2.rot_v_n == 64 && q4_fa2.has_rot_buf);
    CHECK(q4_fa0.rot_k_n == 256 && q4_fa0.rot_v_n == 64 && q4_fa0.has_rot_buf);
    std::printf("[Q4_0/Q4_0 rot] FA2 vs F16: cos_h=%.6f cos_l=%.6f | FA2 vs FA0: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(q4_fa2.h_raw, ref_fa2.h_raw), cosine_sim(q4_fa2.p1_logits, ref_fa2.p1_logits),
            cosine_sim(q4_fa2.h_raw, q4_fa0.h_raw), cosine_sim(q4_fa2.p1_logits, q4_fa0.p1_logits));
    CHECK(cosine_sim(q4_fa2.h_raw, ref_fa2.h_raw) > 0.99);
    CHECK(cosine_sim(q4_fa2.h_raw, q4_fa0.h_raw) > 0.9999);
    CHECK(cosine_sim(q4_fa2.p1_logits, q4_fa0.p1_logits) > 0.9999);

    // 6. LLAMA_ATTN_ROT_DISABLE=1 on Q8_0/Q8_0 -> zero rotation tensors/buffers allocated
    const auto q8_norot = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true, 2, true, h_prev, aux_prev, bnd34, bnd38);
    CHECK(q8_norot.rot_k_n == 0 && q8_norot.rot_v_n == 0 && !q8_norot.has_rot_buf);
    std::printf("[Q8_0/Q8_0 off] FA2 vs F16: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(q8_norot.h_raw, ref_fa2.h_raw), cosine_sim(q8_norot.p1_logits, ref_fa2.p1_logits));
    CHECK(cosine_sim(q8_norot.h_raw, ref_fa2.h_raw) > 0.999);
    CHECK(q8_norot.tokens == ref_fa2.tokens);

    // 7. Target v_trans=true (FA disabled on target) with K=Q8_0, V=F16
    const auto vtr_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0, GGML_TYPE_F16, false, 2, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(vtr_fa2.v_trans);
    CHECK(vtr_fa2.rot_k_n == 256 && vtr_fa2.rot_v_n == 0 && vtr_fa2.has_rot_buf);
    std::printf("[Q8_0/F16 vtr ] FA2 vs F16: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(vtr_fa2.h_raw, ref_fa2.h_raw), cosine_sim(vtr_fa2.p1_logits, ref_fa2.p1_logits));
    CHECK(cosine_sim(vtr_fa2.h_raw, ref_fa2.h_raw) > 0.999);
    CHECK(vtr_fa2.tokens == ref_fa2.tokens);

    // 8. TurboQuant TQ4_0/TQ4_0, TQ3_0/TQ3_0, and asymmetric Q8_0/Q4_0, TQ4_0/TQ3_0 rotated parity
    const auto tq4_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto tq4_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(tq4_fa2.rot_k_n == 256 && tq4_fa2.rot_v_n == 64 && tq4_fa2.has_rot_buf);
    std::printf("[TQ4_0/TQ4_0  ] FA2 vs F16: cos_h=%.6f | FA2 vs FA0: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(tq4_fa2.h_raw, ref_fa2.h_raw),
            cosine_sim(tq4_fa2.h_raw, tq4_fa0.h_raw), cosine_sim(tq4_fa2.p1_logits, tq4_fa0.p1_logits));
    CHECK(cosine_sim(tq4_fa2.h_raw, ref_fa2.h_raw) > 0.99);
    CHECK(cosine_sim(tq4_fa2.h_raw, tq4_fa0.h_raw) > 0.9999);
    CHECK(cosine_sim(tq4_fa2.p1_logits, tq4_fa0.p1_logits) > 0.9999);

    const auto tq3_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto tq3_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(tq3_fa2.rot_k_n == 256 && tq3_fa2.rot_v_n == 64 && tq3_fa2.has_rot_buf);
    std::printf("[TQ3_0/TQ3_0  ] FA2 vs F16: cos_h=%.6f | FA2 vs FA0: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(tq3_fa2.h_raw, ref_fa2.h_raw),
            cosine_sim(tq3_fa2.h_raw, tq3_fa0.h_raw), cosine_sim(tq3_fa2.p1_logits, tq3_fa0.p1_logits));
    CHECK(cosine_sim(tq3_fa2.h_raw, ref_fa2.h_raw) > 0.98);
    CHECK(cosine_sim(tq3_fa2.h_raw, tq3_fa0.h_raw) > 0.9999);
    CHECK(cosine_sim(tq3_fa2.p1_logits, tq3_fa0.p1_logits) > 0.9999);

    const auto asym_fa2 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, true, 2, false, h_prev, aux_prev, bnd34, bnd38);
    const auto asym_fa0 = run_case(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, true, 0, false, h_prev, aux_prev, bnd34, bnd38);
    CHECK(asym_fa2.rot_k_n == 256 && asym_fa2.rot_v_n == 64 && asym_fa2.has_rot_buf);
    std::printf("[TQ4_0/TQ3_0  ] FA2 vs F16: cos_h=%.6f | FA2 vs FA0: cos_h=%.6f cos_l=%.6f\n",
            cosine_sim(asym_fa2.h_raw, ref_fa2.h_raw),
            cosine_sim(asym_fa2.h_raw, asym_fa0.h_raw), cosine_sim(asym_fa2.p1_logits, asym_fa0.p1_logits));
    CHECK(cosine_sim(asym_fa2.h_raw, ref_fa2.h_raw) > 0.98);
    CHECK(cosine_sim(asym_fa2.h_raw, asym_fa0.h_raw) > 0.9999);
    CHECK(cosine_sim(asym_fa2.p1_logits, asym_fa0.p1_logits) > 0.9999);

    // 9. HTP native K/V dtype preservation contract in dspine-graph.cpp (symmetric, asymmetric, v_trans, non-HTP)
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_F16,   GGML_TYPE_F16,   true,  true,  GGML_TYPE_F16,   GGML_TYPE_F16);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  true,  true,  GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0,  true,  true,  GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0, true,  true,  GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0, true,  true,  GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0,  GGML_TYPE_Q4_0,  true,  true,  GGML_TYPE_Q8_0,  GGML_TYPE_Q4_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0,  GGML_TYPE_TQ4_0, true,  true,  GGML_TYPE_Q8_0,  GGML_TYPE_TQ4_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, true,  true,  GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0,  GGML_TYPE_F16,   true,  true,  GGML_TYPE_Q8_0,  GGML_TYPE_F16);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_F16,   GGML_TYPE_Q8_0,  true,  true,  GGML_TYPE_F16,   GGML_TYPE_Q8_0);
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q8_0,  GGML_TYPE_F16,   false, true,  GGML_TYPE_Q8_0,  GGML_TYPE_F16); // v_trans=true keeps V=F16
    verify_htp_native_kv_graph_types(model_tgt.get(), model_dft.get(), GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0,  true,  false, GGML_TYPE_F16,   GGML_TYPE_F16); // non-HTP stays F16
    std::printf("[HTP graph KV ] 12/12 native & fallback KV graph dtype checks: PASS\n");

    std::remove(dft_path.c_str());
    llama_backend_free();
    std::printf("test-dspine-attn-rot: ALL PASS\n");
    return 0;
}
