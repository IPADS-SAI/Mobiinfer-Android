// Host C++ unit tests for DSpark Shortlist Draft Head:
//   1. Full-permutation equivalence (n_sl == n_vocab, shuffled IDs):
//      shortlist DSpark matches full-vocab DSpark tokens, winning logits, and
//      confidence head outputs across single-block and multi-block decodes.
//   2. True shortlist subset (n_sl < n_vocab) with anchor OUTSIDE shortlist:
//      verifies full-vocab markov_w1 anchor lookup, local->global ID mapping at
//      every Markov step, exact numerical parity against reference restricted
//      chain, confidence parity, common_sampler_sample compatibility, non-prefix
//      batch.logits extraction, and A4 guard (llama_model_dflash_a4_supported == false).
//   3. Malicious / corrupted GGUF boundary validation:
//      out-of-range shortlist IDs (negative and >= n_vocab), wrong dtype (F32),
//      mismatched markov_w2 dim, and missing sliced output.weight all fail
//      cleanly at load time without OOB access or crash.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "sampling.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

namespace {

constexpr uint32_t kNVocab     = 64;
constexpr uint32_t kNEmbd      = 32;
constexpr uint32_t kNFf        = 64;
constexpr uint32_t kNHead      = 2;
constexpr uint32_t kNHeadKv    = 2;
constexpr uint32_t kNHeadDim   = 16;
constexpr uint32_t kRank       = 16;
constexpr uint32_t kBlockSize  = 6;
constexpr uint32_t kNTargetLay = 2;

static std::vector<ggml_backend_dev_t> cpu_only_devs() {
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

static std::vector<float> make_det_f32(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

static std::vector<float> make_ones_f32(size_t n) {
    return std::vector<float>(n, 1.0f);
}

struct gguf_builder {
    gguf_context * ctx = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = {
            /*.mem_size   =*/ 64 * 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (gctx) {
            ggml_free(gctx);
        }
        if (ctx) {
            gguf_free(ctx);
        }
    }

    void add_f32(const char * name, const std::vector<int64_t> & ne, const std::vector<float> & vals) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) {
            t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne[0]);
        } else if (ne.size() == 2) {
            t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne[0], ne[1]);
        } else {
            GGML_ABORT("unsupported tensor rank");
        }
        GGML_ASSERT((size_t) ggml_nelements(t) == vals.size());
        ggml_set_name(t, name);
        storage.emplace_back(vals.size() * sizeof(float));
        std::memcpy(storage.back().data(), vals.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_i32(const char * name, const std::vector<int64_t> & ne, const std::vector<int32_t> & vals) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) {
            t = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, ne[0]);
        } else {
            GGML_ABORT("unsupported i32 tensor rank");
        }
        GGML_ASSERT((size_t) ggml_nelements(t) == vals.size());
        ggml_set_name(t, name);
        storage.emplace_back(vals.size() * sizeof(int32_t));
        std::memcpy(storage.back().data(), vals.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::string & path) {
        return gguf_write_to_file(ctx, path.c_str(), false);
    }
};

struct dspark_weights {
    std::vector<float> tok_embd;      // [kNEmbd, kNVocab]
    std::vector<float> output_full;   // [kNEmbd, kNVocab]
    std::vector<float> fc;            // [kNTargetLay*kNEmbd, kNEmbd]
    std::vector<float> enc_norm;      // [kNEmbd]
    std::vector<float> out_norm;      // [kNEmbd]
    std::vector<float> attn_norm;     // [kNEmbd]
    std::vector<float> wq, wk, wv, wo;// [kNEmbd, kNEmbd]
    std::vector<float> q_norm, k_norm;// [kNHeadDim]
    std::vector<float> ffn_norm;      // [kNEmbd]
    std::vector<float> ffn_gate;      // [kNEmbd, kNFf]
    std::vector<float> ffn_up;        // [kNEmbd, kNFf]
    std::vector<float> ffn_down;      // [kNFf, kNEmbd]
    std::vector<float> markov_w1;     // [kRank, kNVocab]
    std::vector<float> markov_w2;     // [kRank, kNVocab]
    std::vector<float> conf_proj;     // [kNEmbd + kRank]
    std::vector<float> conf_proj_b;   // [1]
};

static dspark_weights make_weights() {
    dspark_weights w;
    w.tok_embd    = make_det_f32(kNEmbd * kNVocab, 101, 0.35f);
    w.output_full = make_det_f32(kNEmbd * kNVocab, 102, 0.40f);
    w.fc          = make_det_f32(kNTargetLay * kNEmbd * kNEmbd, 103, 0.20f);
    w.enc_norm    = make_ones_f32(kNEmbd);
    w.out_norm    = make_ones_f32(kNEmbd);
    w.attn_norm   = make_ones_f32(kNEmbd);
    w.wq          = make_det_f32(kNEmbd * kNEmbd, 104, 0.20f);
    w.wk          = make_det_f32(kNEmbd * kNEmbd, 105, 0.20f);
    w.wv          = make_det_f32(kNEmbd * kNEmbd, 106, 0.20f);
    w.wo          = make_det_f32(kNEmbd * kNEmbd, 107, 0.20f);
    w.q_norm      = make_ones_f32(kNHeadDim);
    w.k_norm      = make_ones_f32(kNHeadDim);
    w.ffn_norm    = make_ones_f32(kNEmbd);
    w.ffn_gate    = make_det_f32(kNEmbd * kNFf, 108, 0.20f);
    w.ffn_up      = make_det_f32(kNEmbd * kNFf, 109, 0.20f);
    w.ffn_down    = make_det_f32(kNFf * kNEmbd, 110, 0.20f);
    // Give Markov weights strong variance so the chain conditioning visibly changes argmax across steps.
    w.markov_w1   = make_det_f32(kRank * kNVocab, 111, 0.85f);
    w.markov_w2   = make_det_f32(kRank * kNVocab, 112, 0.85f);
    w.conf_proj   = make_det_f32(kNEmbd + kRank,  113, 0.30f);
    w.conf_proj_b = { 0.15f };
    return w;
}

static std::vector<float> slice_rows(const std::vector<float> & mat, int64_t row_dim, const std::vector<int32_t> & ids) {
    std::vector<float> out((size_t) row_dim * ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t r = ids[i];
        GGML_ASSERT(r >= 0 && (size_t) ((r + 1) * row_dim) <= mat.size());
        std::memcpy(out.data() + i * (size_t) row_dim,
                    mat.data() + (size_t) r * (size_t) row_dim,
                    (size_t) row_dim * sizeof(float));
    }
    return out;
}

static bool write_target_llama_gguf(const std::string & path, const dspark_weights & w) {
    gguf_builder b;
    llama_model_saver ms(LLM_ARCH_LLAMA, b.ctx);
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        "llama");
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  kNVocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            kNEmbd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         kNFf);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        kNHead);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     kNHeadKv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        kNHeadDim);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      kNHeadDim);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        kNHeadDim);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    b.add_f32("token_embd.weight",     { kNEmbd, kNVocab }, w.tok_embd);
    b.add_f32("output_norm.weight",    { kNEmbd },          w.out_norm);
    b.add_f32("output.weight",         { kNEmbd, kNVocab }, w.output_full);
    b.add_f32("blk.0.attn_norm.weight",{ kNEmbd },          w.attn_norm);
    b.add_f32("blk.0.attn_q.weight",   { kNEmbd, kNEmbd },  w.wq);
    b.add_f32("blk.0.attn_k.weight",   { kNEmbd, kNEmbd },  w.wk);
    b.add_f32("blk.0.attn_v.weight",   { kNEmbd, kNEmbd },  w.wv);
    b.add_f32("blk.0.attn_output.weight", { kNEmbd, kNEmbd }, w.wo);
    b.add_f32("blk.0.ffn_norm.weight", { kNEmbd },          w.ffn_norm);
    b.add_f32("blk.0.ffn_gate.weight", { kNEmbd, kNFf },    w.ffn_gate);
    b.add_f32("blk.0.ffn_up.weight",   { kNEmbd, kNFf },    w.ffn_up);
    b.add_f32("blk.0.ffn_down.weight", { kNFf, kNEmbd },    w.ffn_down);
    return b.write(path);
}

struct dspark_gguf_opts {
    bool                 with_shortlist    = false;
    std::vector<int32_t> shortlist_ids;
    bool                 shortlist_as_f32  = false;
    bool                 omit_output       = false;
    bool                 wrong_w2_full_dim = false;
    bool                 dedicated_full_output = false;
};

static bool write_dspark_gguf(const std::string & path, const dspark_weights & w, const dspark_gguf_opts & opt) {
    gguf_builder b;
    llama_model_saver ms(LLM_ARCH_DFLASH, b.ctx);
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        "dflash");
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  kNVocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            kNEmbd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         kNFf);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        kNHead);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     kNHeadKv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        kNHeadDim);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      kNHeadDim);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        kNHeadDim);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,           kBlockSize);
    const int32_t target_layers[kNTargetLay] = { 0, 1 };
    gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, kNTargetLay);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    b.add_f32("fc.weight",               { kNTargetLay * kNEmbd, kNEmbd }, w.fc);
    b.add_f32("enc.output_norm.weight",  { kNEmbd },                       w.enc_norm);
    b.add_f32("output_norm.weight",      { kNEmbd },                       w.out_norm);
    b.add_f32("blk.0.attn_norm.weight",  { kNEmbd },                       w.attn_norm);
    b.add_f32("blk.0.attn_q.weight",     { kNEmbd, kNEmbd },               w.wq);
    b.add_f32("blk.0.attn_k.weight",     { kNEmbd, kNEmbd },               w.wk);
    b.add_f32("blk.0.attn_v.weight",     { kNEmbd, kNEmbd },               w.wv);
    b.add_f32("blk.0.attn_output.weight",{ kNEmbd, kNEmbd },               w.wo);
    b.add_f32("blk.0.attn_q_norm.weight",{ kNHeadDim },                    w.q_norm);
    b.add_f32("blk.0.attn_k_norm.weight",{ kNHeadDim },                    w.k_norm);
    b.add_f32("blk.0.ffn_norm.weight",   { kNEmbd },                       w.ffn_norm);
    b.add_f32("blk.0.ffn_gate.weight",   { kNEmbd, kNFf },                 w.ffn_gate);
    b.add_f32("blk.0.ffn_up.weight",     { kNEmbd, kNFf },                 w.ffn_up);
    b.add_f32("blk.0.ffn_down.weight",   { kNFf, kNEmbd },                 w.ffn_down);

    b.add_f32("markov_w1.weight", { kRank, kNVocab }, w.markov_w1);
    b.add_f32("conf_proj.weight", { kNEmbd + kRank, 1 }, w.conf_proj);
    b.add_f32("conf_proj.bias",   { 1 }, w.conf_proj_b);

    if (opt.with_shortlist) {
        const int64_t n_sl = (int64_t) opt.shortlist_ids.size();
        if (opt.shortlist_as_f32) {
            std::vector<float> sl_f32((size_t) n_sl);
            for (int64_t i = 0; i < n_sl; ++i) {
                sl_f32[(size_t) i] = (float) opt.shortlist_ids[(size_t) i];
            }
            b.add_f32("dflash_shortlist.ids", { n_sl }, sl_f32);
        } else {
            b.add_i32("dflash_shortlist.ids", { n_sl }, opt.shortlist_ids);
        }

        // For corrupted-ID tests, clamp slice source indices so file writing succeeds.
        std::vector<int32_t> safe_ids(opt.shortlist_ids.size());
        for (size_t i = 0; i < safe_ids.size(); ++i) {
            safe_ids[i] = std::clamp<int32_t>(opt.shortlist_ids[i], 0, (int32_t) kNVocab - 1);
        }
        if (!opt.omit_output) {
            b.add_f32("output.weight", { kNEmbd, n_sl }, slice_rows(w.output_full, kNEmbd, safe_ids));
        }
        if (opt.wrong_w2_full_dim) {
            b.add_f32("markov_w2.weight", { kRank, kNVocab }, w.markov_w2);
        } else {
            b.add_f32("markov_w2.weight", { kRank, n_sl }, slice_rows(w.markov_w2, kRank, safe_ids));
        }
    } else {
        b.add_f32("markov_w2.weight", { kRank, kNVocab }, w.markov_w2);
        if (opt.dedicated_full_output) {
            b.add_f32("output.weight", { kNEmbd, kNVocab }, w.output_full);
        }
    }

    return b.write(path);
}

static llama_model * load_cpu_model(const std::string & path, std::vector<ggml_backend_dev_t> & devs) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.devices      = devs.data();
    mp.use_mmap     = false;
    return llama_model_load_from_file(path.c_str(), mp);
}

static llama_context * init_draft_ctx(llama_model * model_dft, llama_context * ctx_tgt, uint32_t n_seq_max = 2) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx       = 128;
    cp.n_batch     = 64;
    cp.n_ubatch    = 64;
    cp.n_seq_max   = n_seq_max;
    cp.n_threads   = 2;
    cp.n_threads_batch = 2;
    cp.ctx_other   = ctx_tgt;
    cp.embeddings  = true; // lets test read post-norm hidden rows if needed
    llama_context * ctx = llama_init_from_model(model_dft, cp);
    if (ctx) {
        llama_set_embeddings_pre_norm(ctx, true, /*masked=*/ true);
        llama_set_causal_attn(ctx, false);
        llama_sched_reserve(ctx);
    }
    return ctx;
}

static void inject_target_context(llama_context * ctx_dft, int32_t n_ctx_tok, llama_seq_id seq_id, const std::vector<float> & feats) {
    llama_batch b = llama_batch_init(n_ctx_tok, (int32_t) kNEmbd, 1);
    b.n_tokens = n_ctx_tok;
    std::memcpy(b.embd, feats.data(), (size_t) n_ctx_tok * kNEmbd * sizeof(float));
    for (int32_t i = 0; i < n_ctx_tok; ++i) {
        b.pos[i]       = i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seq_id;
        b.logits[i]    = 0;
    }
    const int rc = llama_decode(ctx_dft, b);
    llama_batch_free(b);
    CHECK(rc == 0, "KV injection decode failed (rc=%d)", rc);
}

static float dot_f32(const float * a, const float * b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

} // namespace

int main() {
    llama_backend_init();

    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string tmp_dir = (std::filesystem::temp_directory_path() /
            ("test-dspark-shortlist-" + std::to_string((long long) ts))).string();
    std::filesystem::create_directories(tmp_dir);

    auto devs = cpu_only_devs();
    const dspark_weights w = make_weights();

    const std::string tgt_path      = tmp_dir + "/target.gguf";
    const std::string full_path     = tmp_dir + "/dspark_full.gguf";
    const std::string perm_path     = tmp_dir + "/dspark_sl_perm64.gguf";
    const std::string subset_path   = tmp_dir + "/dspark_sl_sub20.gguf";

    CHECK(write_target_llama_gguf(tgt_path, w), "write target GGUF");

    // 1. Full-vocab DSpark (shares target output.weight)
    {
        dspark_gguf_opts opt;
        CHECK(write_dspark_gguf(full_path, w, opt), "write full-vocab DSpark GGUF");
    }

    // 2. Full-permutation shortlist (n_sl == n_vocab, shuffled non-identity order)
    std::vector<int32_t> perm_ids(kNVocab);
    std::iota(perm_ids.begin(), perm_ids.end(), 0);
    std::mt19937 shuf_rng(20261214);
    std::shuffle(perm_ids.begin(), perm_ids.end(), shuf_rng);
    {
        dspark_gguf_opts opt;
        opt.with_shortlist = true;
        opt.shortlist_ids  = perm_ids;
        CHECK(write_dspark_gguf(perm_path, w, opt), "write full-permutation shortlist GGUF");
    }

    // 3. True subset shortlist (n_sl = 20, non-sorted global IDs; anchor 59 & 63 excluded!)
    const std::vector<int32_t> subset_ids = {
        42, 7, 55, 0, 31, 18, 62, 3, 27, 11,
        49, 14, 5, 38, 22, 60, 9, 44, 1, 33
    };
    {
        dspark_gguf_opts opt;
        opt.with_shortlist = true;
        opt.shortlist_ids  = subset_ids;
        CHECK(write_dspark_gguf(subset_path, w, opt), "write subset shortlist GGUF");
    }

    llama_model * m_tgt  = load_cpu_model(tgt_path, devs);
    llama_model * m_full = load_cpu_model(full_path, devs);
    llama_model * m_perm = load_cpu_model(perm_path, devs);
    llama_model * m_sub  = load_cpu_model(subset_path, devs);
    CHECK(m_tgt  != nullptr, "load target model");
    CHECK(m_full != nullptr, "load full DSpark model");
    CHECK(m_perm != nullptr, "load perm shortlist DSpark model");
    CHECK(m_sub  != nullptr, "load subset shortlist DSpark model");

    if (m_tgt && m_full && m_perm && m_sub) {
        // A4 support guard: full-vocab supports A4, shortlist models must NOT claim A4 support
        CHECK( llama_model_dflash_a4_supported(m_full), "full-vocab DSpark supports A4");
        CHECK(!llama_model_dflash_a4_supported(m_perm), "perm shortlist DSpark rejects A4");
        CHECK(!llama_model_dflash_a4_supported(m_sub),  "subset shortlist DSpark rejects A4");

        llama_context_params cp_tgt = llama_context_default_params();
        cp_tgt.n_ctx = 128;
        cp_tgt.n_batch = 32;
        cp_tgt.n_threads = 2;
        llama_context * ctx_tgt  = llama_init_from_model(m_tgt, cp_tgt);
        llama_context * ctx_full = init_draft_ctx(m_full, ctx_tgt, 2);
        llama_context * ctx_perm = init_draft_ctx(m_perm, ctx_tgt, 2);
        llama_context * ctx_sub  = init_draft_ctx(m_sub,  ctx_tgt, 2);
        CHECK(ctx_tgt && ctx_full && ctx_perm && ctx_sub, "init target and draft contexts");

        // Shared injected target context features (4 prefix tokens for seq 0 and seq 1)
        const int32_t n_pref = 4;
        const auto feats_s0 = make_det_f32((size_t) n_pref * kNEmbd, 501, 0.5f);
        const auto feats_s1 = make_det_f32((size_t) n_pref * kNEmbd, 502, 0.5f);

        for (llama_context * c : { ctx_full, ctx_perm, ctx_sub }) {
            inject_target_context(c, n_pref, 0, feats_s0);
            inject_target_context(c, n_pref, 1, feats_s1);
        }

        // -------------------------------------------------------------------
        // Test 1: Full-permutation (n_sl == n_vocab) vs full-vocab DSpark
        //         Single-block (n_blocks=1, block_drafts=5) AND multi-block (n_blocks=2, block_drafts=4)
        // -------------------------------------------------------------------
        {
            std::printf("[Test 1] Full-permutation shortlist vs full-vocab DSpark (1-block & 2-block)...\n");
            const int32_t block_drafts = 5;
            const llama_token anchor = 59; // arbitrary anchor
            const llama_token mask_id = 2;

            auto make_single_batch = [&]() {
                llama_batch b = llama_batch_init(block_drafts, 0, 1);
                b.n_tokens = block_drafts;
                for (int32_t i = 0; i < block_drafts; ++i) {
                    b.token[i]     = (i == 0) ? anchor : mask_id;
                    b.pos[i]       = n_pref + i;
                    b.n_seq_id[i]  = 1;
                    b.seq_id[i][0] = 0;
                    b.logits[i]    = 1;
                }
                return b;
            };

            llama_batch bf = make_single_batch();
            llama_batch bp = make_single_batch();
            CHECK(llama_decode(ctx_full, bf) == 0, "full-vocab single-block decode");
            CHECK(llama_decode(ctx_perm, bp) == 0, "perm shortlist single-block decode");
            llama_batch_free(bf);
            llama_batch_free(bp);

            // Legacy full-vocab must NOT set sampled token channel
            CHECK(llama_get_sampled_token_ith(ctx_full, 0) == LLAMA_TOKEN_NULL,
                  "full-vocab DSpark keeps sampled_token == NULL");

            // Exact sampler used by common/speculative.cpp for DSpark
            common_params_sampling sparams;
            sparams.top_k    = 1;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            common_sampler * smpl_full = common_sampler_init(m_full, sparams);
            common_sampler * smpl_perm = common_sampler_init(m_perm, sparams);

            const float * conf_full = llama_get_embeddings_pre_norm(ctx_full);
            const float * conf_perm = llama_get_embeddings_pre_norm(ctx_perm);
            CHECK(conf_full != nullptr && conf_perm != nullptr, "confidence channels present");

            for (int32_t i = 0; i < block_drafts; ++i) {
                const float * logits_f = llama_get_logits_ith(ctx_full, i);
                CHECK(logits_f != nullptr, "full-vocab logits_ith(%d) valid", i);

                int32_t ref_tok = 0;
                float   ref_val = logits_f[0];
                for (int32_t v = 1; v < (int32_t) kNVocab; ++v) {
                    if (logits_f[v] > ref_val) {
                        ref_val = logits_f[v];
                        ref_tok = v;
                    }
                }

                common_sampler_sample(smpl_full, ctx_full, i, true);
                const auto * cf = common_sampler_get_candidates(smpl_full, true);

                common_sampler_sample(smpl_perm, ctx_perm, i, true);
                const auto * cp = common_sampler_get_candidates(smpl_perm, true);

                CHECK(cf->size >= 1 && cp->size == 1, "pos %d candidate count (full=%zu, perm=%zu)", i, cf->size, cp->size);
                CHECK(cf->data[0].id == ref_tok, "pos %d full sampler matches argmax (%d vs %d)", i, cf->data[0].id, ref_tok);
                CHECK(cp->data[0].id == ref_tok, "pos %d perm shortlist token matches full-vocab (%d vs %d)", i, cp->data[0].id, ref_tok);
                CHECK(std::fabs(cp->data[0].logit - ref_val) < 1e-4f,
                      "pos %d perm shortlist logit matches full-vocab (%.6f vs %.6f)", i, cp->data[0].logit, ref_val);
                CHECK(std::fabs(cp->data[0].p - 1.0f) < 1e-6f, "pos %d perm shortlist prob == 1.0", i);

                const float c_f = conf_full[(size_t) i * kNEmbd];
                const float c_p = conf_perm[(size_t) i * kNEmbd];
                CHECK(std::fabs(c_f - c_p) < 1e-4f,
                      "pos %d confidence matches full-vocab (%.6f vs %.6f)", i, c_p, c_f);
            }

            common_sampler_free(smpl_full);
            common_sampler_free(smpl_perm);

            // Clear noise-block KV rows (matching common/speculative.cpp) before the 2-block decode
            llama_memory_seq_rm(llama_get_memory(ctx_full), 0, n_pref, -1);
            llama_memory_seq_rm(llama_get_memory(ctx_perm), 0, n_pref, -1);

            // Multi-block (n_blocks = 2, block_drafts = 4) parity
            const int32_t mb_drafts = 4;
            const llama_token anchors[2] = { 59, 63 };
            auto make_multi_batch = [&]() {
                llama_batch b = llama_batch_init(2 * mb_drafts, 0, 1);
                b.n_tokens = 2 * mb_drafts;
                for (int32_t s = 0; s < 2; ++s) {
                    for (int32_t i = 0; i < mb_drafts; ++i) {
                        const int32_t idx = s * mb_drafts + i;
                        b.token[idx]     = (i == 0) ? anchors[s] : mask_id;
                        b.pos[idx]       = n_pref + i;
                        b.n_seq_id[idx]  = 1;
                        b.seq_id[idx][0] = s;
                        b.logits[idx]    = 1;
                    }
                }
                return b;
            };

            llama_batch mbf = make_multi_batch();
            llama_batch mbp = make_multi_batch();
            CHECK(llama_decode(ctx_full, mbf) == 0, "full-vocab 2-block decode");
            CHECK(llama_decode(ctx_perm, mbp) == 0, "perm shortlist 2-block decode");
            llama_batch_free(mbf);
            llama_batch_free(mbp);

            for (int32_t idx = 0; idx < 2 * mb_drafts; ++idx) {
                const float * lf = llama_get_logits_ith(ctx_full, idx);
                CHECK(lf != nullptr, "2-block full logits_ith(%d) non-null", idx);
                if (!lf) {
                    continue;
                }
                int32_t ref_tok = 0;
                float   ref_val = lf[0];
                for (int32_t v = 1; v < (int32_t) kNVocab; ++v) {
                    if (lf[v] > ref_val) {
                        ref_val = lf[v];
                        ref_tok = v;
                    }
                }
                const llama_token got_tok = llama_get_sampled_token_ith(ctx_perm, idx);
                const float * got_log = llama_get_sampled_logits_ith(ctx_perm, idx);
                CHECK(got_tok == ref_tok, "2-block idx=%d token match (%d vs %d)", idx, got_tok, ref_tok);
                CHECK(got_log != nullptr && std::fabs(*got_log - ref_val) < 1e-4f,
                      "2-block idx=%d logit match (%.6f vs %.6f)", idx, got_log ? *got_log : -999.0f, ref_val);
            }
        }

        // -------------------------------------------------------------------
        // Test 2: True subset shortlist (n_sl = 20) with anchors OUTSIDE shortlist
        //         Verify exact step-by-step numerical parity against reference CPU chain
        // -------------------------------------------------------------------
        {
            std::printf("[Test 2] Subset shortlist (n_sl=20, anchor outside shortlist) numerical parity...\n");
            const int32_t mb_drafts = 5;
            const llama_token anchors[2] = { 59, 63 }; // neither 59 nor 63 is in subset_ids!
            const llama_token mask_id = 2;

            for (int32_t s = 0; s < 2; ++s) {
                const bool in_sl = std::find(subset_ids.begin(), subset_ids.end(), anchors[s]) != subset_ids.end();
                CHECK(!in_sl, "anchor %d intentionally outside shortlist", anchors[s]);
            }

            llama_batch b = llama_batch_init(2 * mb_drafts, 0, 1);
            b.n_tokens = 2 * mb_drafts;
            for (int32_t s = 0; s < 2; ++s) {
                for (int32_t i = 0; i < mb_drafts; ++i) {
                    const int32_t idx = s * mb_drafts + i;
                    b.token[idx]     = (i == 0) ? anchors[s] : mask_id;
                    b.pos[idx]       = n_pref + i;
                    b.n_seq_id[idx]  = 1;
                    b.seq_id[idx][0] = s;
                    b.logits[idx]    = 1;
                }
            }
            CHECK(llama_decode(ctx_sub, b) == 0, "subset shortlist 2-block decode");
            llama_batch_free(b);

            const float * h_all    = llama_get_embeddings(ctx_sub);
            const float * conf_all = llama_get_embeddings_pre_norm(ctx_sub);
            CHECK(h_all != nullptr && conf_all != nullptr, "subset embeddings and conf channels present");

            common_params_sampling sparams;
            sparams.top_k    = 1;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            common_sampler * smpl_sub = common_sampler_init(m_sub, sparams);

            for (int32_t s = 0; s < 2; ++s) {
                int32_t prev_gid = anchors[s];
                for (int32_t i = 0; i < mb_drafts; ++i) {
                    const int32_t idx = s * mb_drafts + i;
                    const float * h_i = h_all + (size_t) idx * kNEmbd;
                    const float * w1_prev = w.markov_w1.data() + (size_t) prev_gid * kRank;

                    // Exact reference restricted-shortlist argmax over subset_ids
                    int32_t ref_gid = -1;
                    float   ref_val = -1e30f;
                    for (int32_t gid : subset_ids) {
                        const float * out_row = w.output_full.data() + (size_t) gid * kNEmbd;
                        const float * w2_row  = w.markov_w2.data()   + (size_t) gid * kRank;
                        const float score = dot_f32(out_row, h_i, kNEmbd) + dot_f32(w2_row, w1_prev, kRank);
                        if (score > ref_val) {
                            ref_val = score;
                            ref_gid = gid;
                        }
                    }

                    // Reference confidence
                    float conf_dot = w.conf_proj_b[0];
                    conf_dot += dot_f32(w.conf_proj.data(),          h_i,     kNEmbd);
                    conf_dot += dot_f32(w.conf_proj.data() + kNEmbd, w1_prev, kRank);
                    const float ref_conf = sigmoid_f32(conf_dot);

                    common_sampler_sample(smpl_sub, ctx_sub, idx, true);
                    const auto * cur_p = common_sampler_get_candidates(smpl_sub, true);
                    CHECK(cur_p->size == 1, "subset s=%d i=%d cur_p size == 1", s, i);
                    CHECK(cur_p->data[0].id == ref_gid,
                          "subset s=%d i=%d global token ID match (%d vs %d)", s, i, cur_p->data[0].id, ref_gid);
                    CHECK(std::fabs(cur_p->data[0].logit - ref_val) < 1e-4f,
                          "subset s=%d i=%d logit match (%.6f vs %.6f)", s, i, cur_p->data[0].logit, ref_val);
                    CHECK(std::fabs(conf_all[(size_t) idx * kNEmbd] - ref_conf) < 1e-4f,
                          "subset s=%d i=%d conf match (%.6f vs %.6f)", s, i, conf_all[(size_t) idx * kNEmbd], ref_conf);

                    prev_gid = ref_gid;
                }
            }
            common_sampler_free(smpl_sub);

            // Clear noise-block KV rows before sparse batch.logits check
            llama_memory_seq_rm(llama_get_memory(ctx_sub), 0, n_pref, -1);

            // Non-prefix batch.logits mask check (only rows 1 and 3 request output)
            llama_batch b_sparse = llama_batch_init(4, 0, 1);
            b_sparse.n_tokens = 4;
            for (int32_t i = 0; i < 4; ++i) {
                b_sparse.token[i]     = (i == 0) ? 59 : mask_id;
                b_sparse.pos[i]       = n_pref + i;
                b_sparse.n_seq_id[i]  = 1;
                b_sparse.seq_id[i][0] = 0;
                b_sparse.logits[i]    = (i == 1 || i == 3) ? 1 : 0;
            }
            CHECK(llama_decode(ctx_sub, b_sparse) == 0, "subset sparse batch.logits decode");
            llama_batch_free(b_sparse);

            const llama_token t1 = llama_get_sampled_token_ith(ctx_sub, 1);
            const llama_token t3 = llama_get_sampled_token_ith(ctx_sub, 3);
            CHECK(std::find(subset_ids.begin(), subset_ids.end(), t1) != subset_ids.end(),
                  "sparse output row 1 token %d is valid shortlist member", t1);
            CHECK(std::find(subset_ids.begin(), subset_ids.end(), t3) != subset_ids.end(),
                  "sparse output row 3 token %d is valid shortlist member", t3);
        }

        llama_free(ctx_sub);
        llama_free(ctx_perm);
        llama_free(ctx_full);
        llama_free(ctx_tgt);
    }

    if (m_sub)  llama_model_free(m_sub);
    if (m_perm) llama_model_free(m_perm);
    if (m_full) llama_model_free(m_full);
    if (m_tgt)  llama_model_free(m_tgt);

    // -----------------------------------------------------------------------
    // Test 3: Corrupted / malicious GGUF boundary rejection tests
    // -----------------------------------------------------------------------
    std::printf("[Test 3] Corrupted / malicious GGUF boundary validation...\n");
    {
        // 3a. Out-of-range shortlist ID == n_vocab
        dspark_gguf_opts opt;
        opt.with_shortlist = true;
        opt.shortlist_ids  = { 0, 1, (int32_t) kNVocab, 5 };
        const std::string p = tmp_dir + "/bad_oob_hi.gguf";
        CHECK(write_dspark_gguf(p, w, opt), "write bad_oob_hi GGUF");
        llama_model * m = load_cpu_model(p, devs);
        CHECK(m == nullptr, "reject shortlist ID >= n_vocab");
        if (m) llama_model_free(m);
    }
    {
        // 3b. Negative shortlist ID == -1
        dspark_gguf_opts opt;
        opt.with_shortlist = true;
        opt.shortlist_ids  = { 0, -1, 3, 5 };
        const std::string p = tmp_dir + "/bad_oob_neg.gguf";
        CHECK(write_dspark_gguf(p, w, opt), "write bad_oob_neg GGUF");
        llama_model * m = load_cpu_model(p, devs);
        CHECK(m == nullptr, "reject negative shortlist ID");
        if (m) llama_model_free(m);
    }
    {
        // 3c. Wrong dtype for dflash_shortlist.ids (F32 instead of I32)
        dspark_gguf_opts opt;
        opt.with_shortlist   = true;
        opt.shortlist_ids    = { 0, 1, 2, 3 };
        opt.shortlist_as_f32 = true;
        const std::string p = tmp_dir + "/bad_dtype.gguf";
        CHECK(write_dspark_gguf(p, w, opt), "write bad_dtype GGUF");
        llama_model * m = load_cpu_model(p, devs);
        CHECK(m == nullptr, "reject F32 dflash_shortlist.ids");
        if (m) llama_model_free(m);
    }
    {
        // 3d. Mismatched markov_w2 vocab dim (full n_vocab instead of n_sl)
        dspark_gguf_opts opt;
        opt.with_shortlist    = true;
        opt.shortlist_ids     = { 0, 1, 2, 3 };
        opt.wrong_w2_full_dim = true;
        const std::string p = tmp_dir + "/bad_w2_dim.gguf";
        CHECK(write_dspark_gguf(p, w, opt), "write bad_w2_dim GGUF");
        llama_model * m = load_cpu_model(p, devs);
        CHECK(m == nullptr, "reject mismatched markov_w2 dim");
        if (m) llama_model_free(m);
    }
    {
        // 3e. Missing sliced output.weight when dflash_shortlist.ids is present
        dspark_gguf_opts opt;
        opt.with_shortlist = true;
        opt.shortlist_ids  = { 0, 1, 2, 3 };
        opt.omit_output    = true;
        const std::string p = tmp_dir + "/bad_no_out.gguf";
        CHECK(write_dspark_gguf(p, w, opt), "write bad_no_out GGUF");
        llama_model * m = load_cpu_model(p, devs);
        CHECK(m == nullptr, "reject missing sliced output.weight");
        if (m) llama_model_free(m);
    }
    {
        // 3f. Shortlist larger than n_vocab (n_sl = kNVocab + 1)
        dspark_gguf_opts opt;
        opt.with_shortlist = true;
        opt.shortlist_ids.resize(kNVocab + 1, 0);
        const std::string p = tmp_dir + "/bad_oversize.gguf";
        CHECK(write_dspark_gguf(p, w, opt), "write bad_oversize GGUF");
        llama_model * m = load_cpu_model(p, devs);
        CHECK(m == nullptr, "reject n_sl > n_vocab");
        if (m) llama_model_free(m);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    llama_backend_free();

    std::printf("\ntest-dspark-shortlist: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
