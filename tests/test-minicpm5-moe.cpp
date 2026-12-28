// Self-contained host unit tests for MiniCPM5 MoE (`minicpm5_moe`):
//   1. Synthetic 2-layer GGUF (1 leading dense block + 1 MoE block, GQA 4/2 heads,
//      gated attention via attn_gate, sigmoid+norm+scale=3.66 F32 router,
//      exp_probs_b, shared expert, split gate/up/down): verifies model load,
//      NEOX RoPE, prefill + multi-step decode, finite non-degenerate logits,
//      and exact cross-context determinism on CPU.
//   2. Fused gate_up_exps + per-layer expert_feed_forward_length array +
//      optional trained prefetch-routing weights (ffn_gate_inp_pred[_prev]):
//      verifies load, numerical parity vs split expert weights, and DSpark
//      layer-input extraction (llama_set_embeddings_layer_inp).

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

constexpr uint32_t kNVocab      = 64;
constexpr uint32_t kNLayer      = 2;
constexpr uint32_t kNDenseLead  = 1;
constexpr uint32_t kNEmbd       = 64;
constexpr uint32_t kNHead       = 4;
constexpr uint32_t kNHeadKv     = 2;
constexpr uint32_t kNHeadDim    = 16;
constexpr uint32_t kNFfDense    = 96;
constexpr uint32_t kNFfExp      = 32;
constexpr uint32_t kNExpert     = 8;
constexpr uint32_t kNExpertUsed = 4;
constexpr uint32_t kNShared     = 1;
constexpr float    kExpScale    = 3.66f;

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

std::vector<float> make_det_f32(size_t n, uint32_t seed, float scale = 0.15f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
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

    void add_f32(const std::string & name, const std::vector<int64_t> & ne, const std::vector<float> & vals) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) {
            t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne[0]);
        } else if (ne.size() == 2) {
            t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne[0], ne[1]);
        } else if (ne.size() == 3) {
            t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        } else {
            GGML_ABORT("unsupported tensor rank");
        }
        GGML_ASSERT((size_t) ggml_nelements(t) == vals.size());
        ggml_set_name(t, name.c_str());
        storage.emplace_back(vals.size() * sizeof(float));
        std::memcpy(storage.back().data(), vals.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::string & path) {
        return gguf_write_to_file(ctx, path.c_str(), false);
    }
};

struct synthetic_weights {
    std::vector<float> tok_embd;
    std::vector<float> output_norm;
    std::vector<float> output;

    struct layer_w {
        std::vector<float> attn_norm, wq, wk, wv, wo, attn_gate;
        std::vector<float> ffn_norm;
        // Dense layer
        std::vector<float> ffn_gate, ffn_up, ffn_down;
        // MoE layer
        std::vector<float> ffn_gate_inp, exp_probs_b;
        std::vector<float> ffn_gate_inp_pred, ffn_gate_inp_pred_prev;
        std::vector<float> ffn_gate_exps, ffn_up_exps, ffn_down_exps;
        std::vector<float> ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    };
    layer_w layers[kNLayer];

    synthetic_weights() {
        const size_t q_dim  = kNHead * kNHeadDim;
        const size_t kv_dim = kNHeadKv * kNHeadDim;
        tok_embd    = make_det_f32((size_t) kNEmbd * kNVocab, 100);
        output_norm = std::vector<float>(kNEmbd, 1.0f);
        output      = make_det_f32((size_t) kNEmbd * kNVocab, 101);

        for (uint32_t i = 0; i < kNLayer; ++i) {
            auto & l = layers[i];
            const uint32_t base = 200 + i * 50;
            l.attn_norm = std::vector<float>(kNEmbd, 1.0f);
            l.wq        = make_det_f32((size_t) kNEmbd * q_dim,  base + 1);
            l.wk        = make_det_f32((size_t) kNEmbd * kv_dim, base + 2);
            l.wv        = make_det_f32((size_t) kNEmbd * kv_dim, base + 3);
            l.wo        = make_det_f32(q_dim * kNEmbd,           base + 4);
            l.attn_gate = make_det_f32((size_t) kNEmbd * q_dim,  base + 5);
            l.ffn_norm  = std::vector<float>(kNEmbd, 1.0f);

            if (i < kNDenseLead) {
                l.ffn_gate = make_det_f32((size_t) kNEmbd * kNFfDense, base + 10);
                l.ffn_up   = make_det_f32((size_t) kNEmbd * kNFfDense, base + 11);
                l.ffn_down = make_det_f32((size_t) kNFfDense * kNEmbd, base + 12);
            } else {
                l.ffn_gate_inp           = make_det_f32((size_t) kNEmbd * kNExpert, base + 20);
                l.exp_probs_b            = make_det_f32(kNExpert,                   base + 21, 0.05f);
                l.ffn_gate_inp_pred      = make_det_f32((size_t) kNEmbd * kNExpert, base + 22);
                l.ffn_gate_inp_pred_prev = make_det_f32((size_t) kNEmbd * kNExpert, base + 23);
                l.ffn_gate_exps          = make_det_f32((size_t) kNEmbd * kNFfExp * kNExpert, base + 24);
                l.ffn_up_exps            = make_det_f32((size_t) kNEmbd * kNFfExp * kNExpert, base + 25);
                l.ffn_down_exps          = make_det_f32((size_t) kNFfExp * kNEmbd * kNExpert, base + 26);
                const size_t sh = (size_t) kNFfExp * kNShared;
                l.ffn_gate_shexp         = make_det_f32((size_t) kNEmbd * sh, base + 27);
                l.ffn_up_shexp           = make_det_f32((size_t) kNEmbd * sh, base + 28);
                l.ffn_down_shexp         = make_det_f32(sh * kNEmbd,          base + 29);
            }
        }
    }
};

bool write_minicpm5_gguf(
        const std::string & path,
        const synthetic_weights & w,
        bool fused_gate_up,
        bool per_layer_ff_exp_arr,
        bool include_pred_tensors) {
    gguf_builder b;
    gguf_context * ctx = b.ctx;

    gguf_set_val_str(ctx, "general.architecture", "minicpm5_moe");
    gguf_set_val_str(ctx, "general.name", "synthetic-minicpm5-moe");
    gguf_set_val_u32(ctx, "general.file_type", 0);

    gguf_set_val_u32(ctx, "minicpm5_moe.context_length", 128);
    gguf_set_val_u32(ctx, "minicpm5_moe.embedding_length", kNEmbd);
    gguf_set_val_u32(ctx, "minicpm5_moe.block_count", kNLayer);
    gguf_set_val_u32(ctx, "minicpm5_moe.leading_dense_block_count", kNDenseLead);
    gguf_set_val_u32(ctx, "minicpm5_moe.feed_forward_length", kNFfDense);
    if (per_layer_ff_exp_arr) {
        const uint32_t ff_arr[kNLayer] = { kNFfExp, kNFfExp };
        gguf_set_arr_data(ctx, "minicpm5_moe.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, kNLayer);
    } else {
        gguf_set_val_u32(ctx, "minicpm5_moe.expert_feed_forward_length", kNFfExp);
    }
    gguf_set_val_u32(ctx, "minicpm5_moe.attention.head_count", kNHead);
    gguf_set_val_u32(ctx, "minicpm5_moe.attention.head_count_kv", kNHeadKv);
    gguf_set_val_u32(ctx, "minicpm5_moe.attention.key_length", kNHeadDim);
    gguf_set_val_u32(ctx, "minicpm5_moe.attention.value_length", kNHeadDim);
    gguf_set_val_f32(ctx, "minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(ctx, "minicpm5_moe.rope.dimension_count", kNHeadDim);
    gguf_set_val_f32(ctx, "minicpm5_moe.rope.freq_base", 1000000.0f);
    gguf_set_val_u32(ctx, "minicpm5_moe.expert_count", kNExpert);
    gguf_set_val_u32(ctx, "minicpm5_moe.expert_used_count", kNExpertUsed);
    gguf_set_val_u32(ctx, "minicpm5_moe.expert_shared_count", kNShared);
    gguf_set_val_f32(ctx, "minicpm5_moe.expert_weights_scale", kExpScale);
    gguf_set_val_bool(ctx, "minicpm5_moe.expert_weights_norm", true);

    // Minimal BPE tokenizer metadata
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "minicpm5");
    std::vector<std::string> tok_strs(kNVocab);
    std::vector<const char *> tok_ptrs(kNVocab);
    std::vector<int32_t> tok_types(kNVocab, 1);
    for (uint32_t i = 0; i < kNVocab; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), kNVocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), kNVocab);
    const char * merges[1] = { "t 0" };
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 2);

    b.add_f32("token_embd.weight",  { kNEmbd, kNVocab }, w.tok_embd);
    b.add_f32("output_norm.weight", { kNEmbd },          w.output_norm);
    b.add_f32("output.weight",      { kNEmbd, kNVocab }, w.output);

    const int64_t q_dim  = (int64_t) kNHead * kNHeadDim;
    const int64_t kv_dim = (int64_t) kNHeadKv * kNHeadDim;

    for (uint32_t i = 0; i < kNLayer; ++i) {
        const auto & l = w.layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        b.add_f32(p + "attn_norm.weight",   { kNEmbd },         l.attn_norm);
        b.add_f32(p + "attn_q.weight",      { kNEmbd, q_dim },  l.wq);
        b.add_f32(p + "attn_k.weight",      { kNEmbd, kv_dim }, l.wk);
        b.add_f32(p + "attn_v.weight",      { kNEmbd, kv_dim }, l.wv);
        b.add_f32(p + "attn_output.weight", { q_dim, kNEmbd },  l.wo);
        b.add_f32(p + "attn_gate.weight",   { kNEmbd, q_dim },  l.attn_gate);
        b.add_f32(p + "ffn_norm.weight",    { kNEmbd },         l.ffn_norm);

        if (i < kNDenseLead) {
            b.add_f32(p + "ffn_gate.weight", { kNEmbd, kNFfDense }, l.ffn_gate);
            b.add_f32(p + "ffn_up.weight",   { kNEmbd, kNFfDense }, l.ffn_up);
            b.add_f32(p + "ffn_down.weight", { kNFfDense, kNEmbd }, l.ffn_down);
        } else {
            b.add_f32(p + "ffn_gate_inp.weight", { kNEmbd, kNExpert }, l.ffn_gate_inp);
            b.add_f32(p + "exp_probs_b.bias",    { kNExpert },         l.exp_probs_b);
            if (include_pred_tensors) {
                b.add_f32(p + "ffn_gate_inp_pred.weight",      { kNEmbd, kNExpert }, l.ffn_gate_inp_pred);
                b.add_f32(p + "ffn_gate_inp_pred_prev.weight", { kNEmbd, kNExpert }, l.ffn_gate_inp_pred_prev);
            }
            if (fused_gate_up) {
                // Pack [n_embd, n_ff_exp * 2, n_expert]: for each expert, gate rows followed by up rows
                const size_t exp_elems = (size_t) kNEmbd * kNFfExp;
                std::vector<float> fused(exp_elems * 2 * kNExpert);
                for (uint32_t e = 0; e < kNExpert; ++e) {
                    std::memcpy(fused.data() + e * (exp_elems * 2),
                                l.ffn_gate_exps.data() + e * exp_elems,
                                exp_elems * sizeof(float));
                    std::memcpy(fused.data() + e * (exp_elems * 2) + exp_elems,
                                l.ffn_up_exps.data() + e * exp_elems,
                                exp_elems * sizeof(float));
                }
                b.add_f32(p + "ffn_gate_up_exps.weight", { kNEmbd, kNFfExp * 2, kNExpert }, fused);
            } else {
                b.add_f32(p + "ffn_gate_exps.weight", { kNEmbd, kNFfExp, kNExpert }, l.ffn_gate_exps);
                b.add_f32(p + "ffn_up_exps.weight",   { kNEmbd, kNFfExp, kNExpert }, l.ffn_up_exps);
            }
            b.add_f32(p + "ffn_down_exps.weight", { kNFfExp, kNEmbd, kNExpert }, l.ffn_down_exps);

            const int64_t sh = (int64_t) kNFfExp * kNShared;
            b.add_f32(p + "ffn_gate_shexp.weight", { kNEmbd, sh }, l.ffn_gate_shexp);
            b.add_f32(p + "ffn_up_shexp.weight",   { kNEmbd, sh }, l.ffn_up_shexp);
            b.add_f32(p + "ffn_down_shexp.weight", { sh, kNEmbd }, l.ffn_down_shexp);
        }
    }

    return b.write(path);
}

std::vector<float> run_prefill_and_decode(
        llama_model * model,
        bool extract_dspark_layer,
        std::vector<float> * extracted_layer_inp = nullptr) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 64;
    cparams.n_batch   = 16;
    cparams.n_ubatch  = 16;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * ctx = llama_init_from_model(model, cparams);
    CHECK(ctx != nullptr, "llama_init_from_model succeeded");
    if (!ctx) {
        return {};
    }

    if (extract_dspark_layer) {
        llama_set_embeddings_layer_inp(ctx, 1, true);
    }

    // Prefill 4 tokens
    llama_batch b_pf = llama_batch_init(4, 0, 1);
    const llama_token prompt[4] = { 1, 5, 11, 17 };
    for (int i = 0; i < 4; ++i) {
        b_pf.token[i]     = prompt[i];
        b_pf.pos[i]       = i;
        b_pf.n_seq_id[i]  = 1;
        b_pf.seq_id[i][0] = 0;
        b_pf.logits[i]    = (i == 3);
    }
    b_pf.n_tokens = 4;
    CHECK(llama_decode(ctx, b_pf) == 0, "prefill llama_decode succeeded");
    llama_batch_free(b_pf);

    // 2 decode steps
    std::vector<float> all_logits;
    const llama_token dec_toks[2] = { 23, 31 };
    for (int step = 0; step < 2; ++step) {
        llama_batch b_dec = llama_batch_init(1, 0, 1);
        b_dec.token[0]     = dec_toks[step];
        b_dec.pos[0]       = 4 + step;
        b_dec.n_seq_id[0]  = 1;
        b_dec.seq_id[0][0] = 0;
        b_dec.logits[0]    = 1;
        b_dec.n_tokens     = 1;
        CHECK(llama_decode(ctx, b_dec) == 0, "decode step %d succeeded", step);
        llama_batch_free(b_dec);

        const float * lg = llama_get_logits_ith(ctx, 0);
        CHECK(lg != nullptr, "logits pointer non-null at step %d", step);
        if (lg) {
            all_logits.insert(all_logits.end(), lg, lg + kNVocab);
        }
        if (extract_dspark_layer && step == 1 && extracted_layer_inp) {
            CHECK(llama_get_embeddings_layer_inp(ctx, 0) == nullptr, "disabled layer has no input embeddings");
            CHECK(llama_get_embeddings_layer_inp(ctx, kNLayer) == nullptr, "out-of-range layer has no input embeddings");
            const float * linp = llama_get_embeddings_layer_inp(ctx, 1);
            CHECK(linp != nullptr, "DSpark layer-1 input embeddings extracted");
            if (linp) {
                extracted_layer_inp->assign(linp, linp + kNEmbd);
            }
        }
    }

    llama_free(ctx);
    return all_logits;
}

} // namespace

int main() {
    llama_backend_init();

    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string path_split = (tmp_dir / ("test-minicpm5-split-" + std::to_string(now_ns) + ".gguf")).string();
    const std::string path_fused = (tmp_dir / ("test-minicpm5-fused-" + std::to_string(now_ns) + ".gguf")).string();

    struct file_cleanup {
        std::string a, b;
        ~file_cleanup() {
            std::error_code ec;
            std::filesystem::remove(a, ec);
            std::filesystem::remove(b, ec);
        }
    } cleanup{path_split, path_fused};

    const synthetic_weights w;
    CHECK(write_minicpm5_gguf(path_split, w, /*fused_gate_up=*/false, /*per_layer_ff_exp_arr=*/false, /*include_pred_tensors=*/false),
          "wrote split minicpm5_moe GGUF");
    CHECK(write_minicpm5_gguf(path_fused, w, /*fused_gate_up=*/true,  /*per_layer_ff_exp_arr=*/true,  /*include_pred_tensors=*/true),
          "wrote fused+pred minicpm5_moe GGUF");

    auto devs = cpu_only_devs();
    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = devs.data();
    mparams.n_gpu_layers = 0;

    // 1. Load & run split GGUF (twice for determinism)
    llama_model * model_split = llama_model_load_from_file(path_split.c_str(), mparams);
    CHECK(model_split != nullptr, "loaded split minicpm5_moe model");
    if (model_split) {
        CHECK(llama_model_rope_type(model_split) == LLAMA_ROPE_TYPE_NEOX, "minicpm5_moe uses NEOX RoPE");
        CHECK(llama_model_n_layer(model_split) == (int32_t) kNLayer, "n_layer == 2");
        CHECK(llama_model_n_embd(model_split) == (int32_t) kNEmbd, "n_embd == 64");

        const auto lg_a = run_prefill_and_decode(model_split, false);
        const auto lg_b = run_prefill_and_decode(model_split, false);
        CHECK(lg_a.size() == 2 * kNVocab && lg_b.size() == 2 * kNVocab, "got expected logit count");

        bool all_finite = true;
        float lo = 1e30f, hi = -1e30f;
        for (size_t i = 0; i < lg_a.size(); ++i) {
            if (!std::isfinite(lg_a[i])) {
                all_finite = false;
            }
            lo = std::min(lo, lg_a[i]);
            hi = std::max(hi, lg_a[i]);
            if (lg_a[i] != lg_b[i]) {
                CHECK(false, "non-deterministic logit at index %zu: %.8f vs %.8f", i, lg_a[i], lg_b[i]);
                break;
            }
        }
        CHECK(all_finite, "all split logits finite");
        CHECK(hi - lo > 1e-4f, "logits are non-degenerate (span=%.6f)", (double) (hi - lo));

        // 2. Load & run fused gate_up + per-layer array + optional pred tensors + DSpark layer extraction
        llama_model * model_fused = llama_model_load_from_file(path_fused.c_str(), mparams);
        CHECK(model_fused != nullptr, "loaded fused+pred minicpm5_moe model");
        if (model_fused) {
            std::vector<float> dspark_inp;
            const auto lg_fused = run_prefill_and_decode(model_fused, true, &dspark_inp);
            CHECK(lg_fused.size() == lg_a.size(), "fused logit count matches split");

            float max_diff = 0.0f;
            bool fused_finite = true;
            for (size_t i = 0; i < std::min(lg_a.size(), lg_fused.size()); ++i) {
                if (!std::isfinite(lg_fused[i])) {
                    fused_finite = false;
                }
                max_diff = std::max(max_diff, std::fabs(lg_a[i] - lg_fused[i]));
            }
            CHECK(fused_finite, "all fused logits finite");
            CHECK(max_diff < 1e-4f, "split vs fused gate_up_exps parity (max_diff=%.6e)", (double) max_diff);

            CHECK(dspark_inp.size() == kNEmbd, "extracted DSpark layer input has n_embd floats");
            bool inp_finite = !dspark_inp.empty();
            for (float v : dspark_inp) {
                if (!std::isfinite(v)) {
                    inp_finite = false;
                }
            }
            CHECK(inp_finite, "extracted DSpark layer input values are finite");

            llama_model_free(model_fused);
        }

        llama_model_free(model_split);
    }

    llama_backend_free();

    std::printf("test-minicpm5-moe: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
