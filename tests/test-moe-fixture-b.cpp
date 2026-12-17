// Independent host verification for fixture B:
// full-width router, latent no-gate Up -> ReLU^2 -> Down, up-projection,
// gated/shared-style additive branch, full GGUF vs independent C++ reference,
// and pre-allocation rejection of an external no-gate pack.

#include "moe-fixture-common.h"

#include "ggml-backend.h"
#include "llama-cpp.h"
#include "../src/llama-arch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace moe_fixture;

namespace {

constexpr int64_t kNVocab    = 32;
constexpr int64_t kNEmbd     = 16;
constexpr int64_t kNHead     = 2;
constexpr int64_t kHeadDim   = kNEmbd / kNHead;
constexpr int64_t kNLayer    = 2;
constexpr int64_t kNFFDense  = 24;
constexpr int64_t kNFFExp    = 12;
constexpr int64_t kNFFShared = 8;
constexpr int64_t kNExpert   = 4;
constexpr int64_t kK          = 2;
constexpr int64_t kLatent     = 8;
constexpr int64_t kNCtx       = 64;
constexpr float   kEps        = 1e-5f;

int failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        ++failures; \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
    } \
} while (0)

std::string tn(int il, const char * suffix) {
    return "blk." + std::to_string(il) + "." + suffix + ".weight";
}

bool build_fixture_b_gguf(const std::string & path) {
    GgufBuilder b;
    LLM_KV kv(LLM_ARCH_NEMOTRON_H_MOE);

    b.set_str(kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(), "nemotron_h_moe");
    b.set_str(kv(LLM_KV_GENERAL_NAME).c_str(), "moe-fixture-b");
    b.set_u32(kv(LLM_KV_VOCAB_SIZE).c_str(), (uint32_t) kNVocab);
    b.set_u32(kv(LLM_KV_CONTEXT_LENGTH).c_str(), (uint32_t) kNCtx);
    b.set_u32(kv(LLM_KV_EMBEDDING_LENGTH).c_str(), (uint32_t) kNEmbd);
    b.set_u32(kv(LLM_KV_BLOCK_COUNT).c_str(), (uint32_t) kNLayer);
    b.set_u32_arr(kv(LLM_KV_FEED_FORWARD_LENGTH).c_str(), { 0u, (uint32_t) kNFFDense });
    b.set_u32(kv(LLM_KV_ATTENTION_HEAD_COUNT).c_str(), (uint32_t) kNHead);
    b.set_u32(kv(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(), (uint32_t) kNHead);
    b.set_f32(kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), kEps);
    b.set_f32(kv(LLM_KV_ROPE_FREQ_BASE).c_str(), 10000.0f);
    b.set_u32(kv(LLM_KV_EXPERT_COUNT).c_str(), (uint32_t) kNExpert);
    b.set_u32(kv(LLM_KV_EXPERT_USED_COUNT).c_str(), (uint32_t) kK);
    b.set_u32(kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), (uint32_t) kNFFExp);
    b.set_u32(kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH).c_str(), (uint32_t) kNFFShared);
    b.set_u32(kv(LLM_KV_MOE_LATENT_SIZE).c_str(), (uint32_t) kLatent);
    b.set_f32(kv(LLM_KV_EXPERT_WEIGHTS_SCALE).c_str(), 1.0f);
    b.set_bool(kv(LLM_KV_EXPERT_WEIGHTS_NORM).c_str(), false);
    b.set_u32(kv(LLM_KV_SSM_CONV_KERNEL).c_str(), 2);
    b.set_u32(kv(LLM_KV_SSM_INNER_SIZE).c_str(), (uint32_t) kNEmbd);
    b.set_u32(kv(LLM_KV_SSM_STATE_SIZE).c_str(), 8);
    b.set_u32(kv(LLM_KV_SSM_TIME_STEP_RANK).c_str(), (uint32_t) kNHead);
    b.set_u32(kv(LLM_KV_SSM_GROUP_COUNT).c_str(), 1);
    b.set_str("tokenizer.ggml.model", "no_vocab");

    bool ok = true;
    const std::string emb = "token_embd.weight";
    ok &= b.add_f32(emb.c_str(), {kNEmbd, kNVocab}, gen_matrix(emb, kNEmbd, kNVocab));
    const std::string onorm = "output_norm.weight";
    ok &= b.add_f32(onorm.c_str(), {kNEmbd}, gen_norm(onorm, kNEmbd));
    const std::string oweight = "output.weight";
    ok &= b.add_f32(oweight.c_str(), {kNEmbd, kNVocab}, gen_matrix(oweight, kNEmbd, kNVocab));

    // layer 0: full-width attention (single full-attention layer for causal KV).
    {
        const std::string norm = tn(0, "attn_norm");
        ok &= b.add_f32(norm.c_str(), {kNEmbd}, gen_norm(norm, kNEmbd));
        const std::string wq = tn(0, "attn_q");
        const std::string wk = tn(0, "attn_k");
        const std::string wv = tn(0, "attn_v");
        const std::string wo = tn(0, "attn_output");
        ok &= b.add_f32(wq.c_str(), {kNEmbd, kNEmbd}, gen_matrix(wq, kNEmbd, kNEmbd));
        ok &= b.add_f32(wk.c_str(), {kNEmbd, kNEmbd}, gen_matrix(wk, kNEmbd, kNEmbd));
        ok &= b.add_f32(wv.c_str(), {kNEmbd, kNEmbd}, gen_matrix(wv, kNEmbd, kNEmbd));
        ok &= b.add_f32(wo.c_str(), {kNEmbd, kNEmbd}, gen_matrix(wo, kNEmbd, kNEmbd));
    }

    // layer 1: MoE FFN with latent up/down projection and shared branch.
    {
        const std::string norm = tn(1, "attn_norm");
        ok &= b.add_f32(norm.c_str(), {kNEmbd}, gen_norm(norm, kNEmbd));
        const std::string gate_inp = tn(1, "ffn_gate_inp");
        ok &= b.add_f32(gate_inp.c_str(), {kNEmbd, kNExpert}, gen_matrix(gate_inp, kNEmbd, kNExpert));
        const std::string probs_b = "blk.1.exp_probs_b.bias";
        ok &= b.add_f32(probs_b.c_str(), {kNExpert}, gen_matrix(probs_b, kNExpert, 1));
        const std::string ld = tn(1, "ffn_latent_down");
        const std::string lu = tn(1, "ffn_latent_up");
        ok &= b.add_f32(ld.c_str(), {kNEmbd, kLatent}, gen_matrix(ld, kNEmbd, kLatent));
        ok &= b.add_f32(lu.c_str(), {kLatent, kNEmbd}, gen_matrix(lu, kLatent, kNEmbd));
        const std::string upx = tn(1, "ffn_up_exps");
        const std::string dnx = tn(1, "ffn_down_exps");
        ok &= b.add_f32(upx.c_str(), {kLatent, kNFFExp, kNExpert},
                        gen_matrix(upx, kLatent, kNFFExp, kNExpert));
        ok &= b.add_f32(dnx.c_str(), {kNFFExp, kLatent, kNExpert},
                        gen_matrix(dnx, kNFFExp, kLatent, kNExpert));
        const std::string ups = tn(1, "ffn_up_shexp");
        const std::string dns = tn(1, "ffn_down_shexp");
        ok &= b.add_f32(ups.c_str(), {kNEmbd, kNFFShared}, gen_matrix(ups, kNEmbd, kNFFShared));
        ok &= b.add_f32(dns.c_str(), {kNFFShared, kNEmbd}, gen_matrix(dns, kNFFShared, kNEmbd));
    }

    if (!ok) {
        std::fprintf(stderr, "fixture B: failed to build fixture GGUF tensors\n");
        return false;
    }
    return b.write(path);
}

struct Matrix {
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t ne2 = 1;
    std::vector<float> data;

    float at(int64_t e, int64_t row, int64_t col) const {
        return data[(size_t) ((e * ne1 + row) * ne0 + col)];
    }

    std::vector<double> mul(const std::vector<double> & x, int64_t e = 0) const {
        std::vector<double> y((size_t) ne1, 0.0);
        for (int64_t r = 0; r < ne1; ++r) {
            double s = 0.0;
            for (int64_t c = 0; c < ne0; ++c) {
                s += (double) at(e, r, c) * x[(size_t) c];
            }
            y[(size_t) r] = s;
        }
        return y;
    }
};

Matrix make_matrix(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
    Matrix m;
    m.ne0 = ne0;
    m.ne1 = ne1;
    m.ne2 = ne2;
    m.data = gen_matrix(name, ne0, ne1, ne2);
    return m;
}

std::vector<double> rms_norm(const std::vector<double> & x, const std::vector<float> & w, double eps) {
    double sum = 0.0;
    for (double v : x) {
        sum += v * v;
    }
    const double scale = 1.0 / std::sqrt(sum / (double) x.size() + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] * scale * (double) w[i];
    }
    return y;
}

std::vector<float> compute_reference_b(const std::vector<llama_token> & tokens) {
    // canonical embedding table / output head / attention norm
    const Matrix emb      = make_matrix("token_embd.weight", kNEmbd, kNVocab);
    Matrix out_norm;
    out_norm.ne0 = kNEmbd;
    out_norm.ne1 = 1;
    out_norm.data = gen_norm("output_norm.weight", kNEmbd);
    const Matrix out_w    = make_matrix("output.weight", kNEmbd, kNVocab);
    const auto n0_w       = gen_norm(tn(0, "attn_norm"), kNEmbd);
    const Matrix wq       = make_matrix(tn(0, "attn_q"), kNEmbd, kNEmbd);
    const Matrix wk       = make_matrix(tn(0, "attn_k"), kNEmbd, kNEmbd);
    const Matrix wv       = make_matrix(tn(0, "attn_v"), kNEmbd, kNEmbd);
    const Matrix wo       = make_matrix(tn(0, "attn_output"), kNEmbd, kNEmbd);
    const auto n1_w       = gen_norm(tn(1, "attn_norm"), kNEmbd);
    const Matrix router   = make_matrix(tn(1, "ffn_gate_inp"), kNEmbd, kNExpert);
    const Matrix probs_b  = make_matrix("blk.1.exp_probs_b.bias", kNExpert, 1);
    const Matrix lat_dn   = make_matrix(tn(1, "ffn_latent_down"), kNEmbd, kLatent);
    const Matrix lat_up   = make_matrix(tn(1, "ffn_latent_up"), kLatent, kNEmbd);
    const Matrix up_exps  = make_matrix(tn(1, "ffn_up_exps"), kLatent, kNFFExp, kNExpert);
    const Matrix dn_exps  = make_matrix(tn(1, "ffn_down_exps"), kNFFExp, kLatent, kNExpert);
    const Matrix up_sh    = make_matrix(tn(1, "ffn_up_shexp"), kNEmbd, kNFFShared);
    const Matrix dn_sh    = make_matrix(tn(1, "ffn_down_shexp"), kNFFShared, kNEmbd);

    const size_t n = tokens.size();
    std::vector<std::vector<double>> x(n);
    for (size_t t = 0; t < n; ++t) {
        x[t].resize((size_t) kNEmbd);
        for (int64_t i = 0; i < kNEmbd; ++i) {
            x[t][(size_t) i] = (double) emb.at(0, (int64_t) tokens[t], i);
        }
    }

    // layer 0: causal full attention
    {
        std::vector<std::vector<double>> q(n), k(n), v(n);
        for (size_t t = 0; t < n; ++t) {
            const auto h = rms_norm(x[t], n0_w, kEps);
            q[t] = wq.mul(h);
            k[t] = wk.mul(h);
            v[t] = wv.mul(h);
        }
        const double scale = 1.0 / std::sqrt((double) kHeadDim);
        for (size_t t = 0; t < n; ++t) {
            std::vector<double> attn((size_t) kNEmbd, 0.0);
            for (int64_t hd = 0; hd < kNHead; ++hd) {
                std::vector<double> scores(t + 1, 0.0);
                double mx = -1e300;
                for (size_t s = 0; s <= t; ++s) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        dot += q[t][(size_t) (hd * kHeadDim + d)] * k[s][(size_t) (hd * kHeadDim + d)];
                    }
                    scores[s] = dot * scale;
                    mx = std::max(mx, scores[s]);
                }
                double sum = 0.0;
                for (size_t s = 0; s <= t; ++s) {
                    scores[s] = std::exp(scores[s] - mx);
                    sum += scores[s];
                }
                for (size_t s = 0; s <= t; ++s) {
                    const double p = scores[s] / sum;
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        attn[(size_t) (hd * kHeadDim + d)] +=
                            p * v[s][(size_t) (hd * kHeadDim + d)];
                    }
                }
            }
            const auto out = wo.mul(attn);
            for (int64_t i = 0; i < kNEmbd; ++i) {
                x[t][(size_t) i] += out[(size_t) i];
            }
        }
    }

    // layer 1: latent no-gate experts + shared branch
    for (size_t t = 0; t < n; ++t) {
        const auto h = rms_norm(x[t], n1_w, kEps);
        const auto latent = lat_dn.mul(h);
        const auto rl = router.mul(h);
        std::vector<double> probs((size_t) kNExpert), sel((size_t) kNExpert);
        for (int64_t e = 0; e < kNExpert; ++e) {
            probs[(size_t) e] = 1.0 / (1.0 + std::exp(-rl[(size_t) e]));
            sel[(size_t) e] = probs[(size_t) e] + (double) probs_b.at(0, 0, e);
        }
        std::vector<int64_t> idx((size_t) kNExpert);
        for (int64_t e = 0; e < kNExpert; ++e) idx[(size_t) e] = e;
        std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
            if (sel[(size_t) a] != sel[(size_t) b]) return sel[(size_t) a] > sel[(size_t) b];
            return a < b;
        });

        std::vector<double> moe_lat((size_t) kLatent, 0.0);
        for (int64_t k = 0; k < kK; ++k) {
            const int64_t e = idx[(size_t) k];
            const auto up = up_exps.mul(latent, e);
            std::vector<double> act(up.size());
            for (size_t i = 0; i < up.size(); ++i) {
                const double r = std::max(0.0, up[i]);
                act[i] = r * r;
            }
            const auto down = dn_exps.mul(act, e);
            for (int64_t i = 0; i < kLatent; ++i) {
                moe_lat[(size_t) i] += probs[(size_t) e] * down[(size_t) i];
            }
        }
        const auto moe_out = lat_up.mul(moe_lat);

        const auto sh_up = up_sh.mul(h);
        std::vector<double> sh_act(sh_up.size());
        for (size_t i = 0; i < sh_up.size(); ++i) {
            const double r = std::max(0.0, sh_up[i]);
            sh_act[i] = r * r;
        }
        const auto sh_out = dn_sh.mul(sh_act);
        for (int64_t i = 0; i < kNEmbd; ++i) {
            x[t][(size_t) i] += moe_out[(size_t) i] + sh_out[(size_t) i];
        }
    }

    std::vector<float> logits((size_t) n * (size_t) kNVocab, 0.0f);
    for (size_t t = 0; t < n; ++t) {
        const auto h = rms_norm(x[t], out_norm.data, kEps);
        const auto l = out_w.mul(h);
        for (int64_t v = 0; v < kNVocab; ++v) {
            logits[t * (size_t) kNVocab + (size_t) v] = (float) l[(size_t) v];
        }
    }
    return logits;
}

struct LogCapture {
    std::string text;
    ggml_log_callback original = nullptr;
    void * original_ud = nullptr;

    LogCapture() {
        llama_log_get(&original, &original_ud);
        llama_log_set([](ggml_log_level, const char * msg, void * user_data) {
            auto * self = static_cast<LogCapture *>(user_data);
            if (msg) self->text += msg;
        }, this);
    }

    ~LogCapture() {
        llama_log_set(original, original_ud);
    }
};

bool contains(const std::string & hay, const char * needle) {
    return hay.find(needle) != std::string::npos;
}

void write_no_gate_pack(const std::string & dir) {
    std::filesystem::create_directories(dir);
    const std::string shard = "layer_001.bin";
    std::vector<uint8_t> bytes((size_t) (kLatent * kNFFExp + kNFFExp * kLatent) * (size_t) kNExpert * 4, 0);
    write_file((std::filesystem::path(dir) / shard).string(), bytes.data(), bytes.size());
    const std::string manifest =
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"experts_kind\": \"omni_moe_gguf\",\n"
        "  \"layout\": \"layer_major_expert\",\n"
        "  \"model\": {\"arch\": \"nemotron_h_moe\", \"expert_count\": 4, \"expert_used_count\": 2},\n"
        "  \"entries\": [\n"
        "    {\"layer\":1,\"tensor_family\":\"ffn_up_exps\",\"tensor_name\":\"blk.1.ffn_up_exps.weight\","
        "\"quant_type\":\"F32\",\"exact_byte_length\":1536,\"bytes_per_expert\":384,"
        "\"repacked_file\":\"layer_001.bin\",\"repacked_offset\":0,\"expert_stride\":768,\"shape\":[8,12,4]},\n"
        "    {\"layer\":1,\"tensor_family\":\"ffn_down_exps\",\"tensor_name\":\"blk.1.ffn_down_exps.weight\","
        "\"quant_type\":\"F32\",\"exact_byte_length\":1536,\"bytes_per_expert\":384,"
        "\"repacked_file\":\"layer_001.bin\",\"repacked_offset\":384,\"expert_stride\":768,\"shape\":[12,8,4]}\n"
        "  ]\n"
        "}\n";
    write_text((std::filesystem::path(dir) / "manifest.json").string(), manifest);
}

void write_valid_split_pack(const std::string & dir) {
    std::filesystem::create_directories(dir);
    const size_t per = 384; // 8*12*4
    const size_t stride = 3 * per;
    std::vector<uint8_t> bytes(stride * (size_t) kNExpert, 0);
    write_file((std::filesystem::path(dir) / "layer_001.bin").string(), bytes.data(), bytes.size());
    const std::string manifest =
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"experts_kind\": \"omni_moe_gguf\",\n"
        "  \"layout\": \"layer_major_expert\",\n"
        "  \"model\": {\"arch\": \"nemotron_h_moe\", \"expert_count\": 4, \"expert_used_count\": 2},\n"
        "  \"entries\": [\n"
        "    {\"layer\":1,\"tensor_family\":\"ffn_gate_exps\",\"tensor_name\":\"blk.1.ffn_gate_exps.weight\","
        "\"quant_type\":\"F32\",\"exact_byte_length\":1536,\"bytes_per_expert\":384,"
        "\"repacked_file\":\"layer_001.bin\",\"repacked_offset\":0,\"expert_stride\":1152,\"shape\":[8,12,4]},\n"
        "    {\"layer\":1,\"tensor_family\":\"ffn_up_exps\",\"tensor_name\":\"blk.1.ffn_up_exps.weight\","
        "\"quant_type\":\"F32\",\"exact_byte_length\":1536,\"bytes_per_expert\":384,"
        "\"repacked_file\":\"layer_001.bin\",\"repacked_offset\":384,\"expert_stride\":1152,\"shape\":[8,12,4]},\n"
        "    {\"layer\":1,\"tensor_family\":\"ffn_down_exps\",\"tensor_name\":\"blk.1.ffn_down_exps.weight\","
        "\"quant_type\":\"F32\",\"exact_byte_length\":1536,\"bytes_per_expert\":384,"
        "\"repacked_file\":\"layer_001.bin\",\"repacked_offset\":768,\"expert_stride\":1152,\"shape\":[12,8,4]}\n"
        "  ]\n"
        "}\n";
    write_text((std::filesystem::path(dir) / "manifest.json").string(), manifest);
}

bool build_metadata_only_b(GgufBuilder & b) {
    LLM_KV kv(LLM_ARCH_NEMOTRON_H_MOE);
    b.set_str(kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(), "nemotron_h_moe");
    b.set_u32(kv(LLM_KV_VOCAB_SIZE).c_str(), (uint32_t) kNVocab);
    b.set_u32(kv(LLM_KV_CONTEXT_LENGTH).c_str(), (uint32_t) kNCtx);
    b.set_u32(kv(LLM_KV_EMBEDDING_LENGTH).c_str(), (uint32_t) kNEmbd);
    b.set_u32(kv(LLM_KV_BLOCK_COUNT).c_str(), (uint32_t) kNLayer);
    b.set_u32_arr(kv(LLM_KV_FEED_FORWARD_LENGTH).c_str(), { 0u, (uint32_t) kNFFDense });
    b.set_u32(kv(LLM_KV_ATTENTION_HEAD_COUNT).c_str(), (uint32_t) kNHead);
    b.set_u32(kv(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(), (uint32_t) kNHead);
    b.set_f32(kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), kEps);
    b.set_u32(kv(LLM_KV_EXPERT_COUNT).c_str(), (uint32_t) kNExpert);
    b.set_u32(kv(LLM_KV_EXPERT_USED_COUNT).c_str(), (uint32_t) kK);
    b.set_u32(kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), (uint32_t) kNFFExp);
    b.set_u32(kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH).c_str(), (uint32_t) kNFFShared);
    b.set_u32(kv(LLM_KV_MOE_LATENT_SIZE).c_str(), (uint32_t) kLatent);
    b.set_u32(kv(LLM_KV_SSM_CONV_KERNEL).c_str(), 2);
    b.set_u32(kv(LLM_KV_SSM_INNER_SIZE).c_str(), (uint32_t) kNEmbd);
    b.set_u32(kv(LLM_KV_SSM_STATE_SIZE).c_str(), 8);
    b.set_u32(kv(LLM_KV_SSM_TIME_STEP_RANK).c_str(), (uint32_t) kNHead);
    b.set_u32(kv(LLM_KV_SSM_GROUP_COUNT).c_str(), 1);
    b.set_str("tokenizer.ggml.model", "no_vocab");
    return true;
}

void test_full_gguf_reference(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers   = 0;
    mp.load_mode      = LLAMA_LOAD_MODE_NONE;
    mp.use_mmap       = false;
    mp.use_extra_bufts = false;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    CHECK(model != nullptr, "failed to load fixture B GGUF");
    if (!model) return;

    llama_context_params cp = llama_context_default_params();
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.n_ctx           = 16;
    cp.n_batch         = 8;
    cp.n_ubatch        = 8;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv     = false;
    cp.op_offload      = false;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx != nullptr, "failed to create fixture B context");
    if (!ctx) return;

    const std::vector<llama_token> tokens = { 3, 17, 9 };
    std::vector<float> logits;
    std::string err;
    CHECK(decode_all_logits(ctx.get(), model.get(), tokens, 0, logits, err), "%s", err.c_str());
    const auto ref = compute_reference_b(tokens);
    CHECK(logits.size() == ref.size(), "logits size mismatch %zu vs %zu", logits.size(), ref.size());
    const double max_abs = max_abs_diff(logits, ref);
    const double max_rel = max_rel_diff(logits, ref, 1e-2);
    CHECK(max_abs < 2e-3 && max_rel < 2e-3,
          "fixture B native GGUF vs reference mismatch: max_abs=%.6g max_rel=%.6g", max_abs, max_rel);

    // Outputs must be stable across another context (same full GGUF weights).
    llama_context_ptr ctx2(llama_init_from_model(model.get(), cp));
    CHECK(ctx2 != nullptr, "failed to create second fixture B context");
    if (ctx2) {
        std::vector<float> logits2;
        std::string err2;
        CHECK(decode_all_logits(ctx2.get(), model.get(), tokens, 0, logits2, err2), "%s", err2.c_str());
        CHECK(max_abs_diff(logits, logits2) < 1e-6, "fixture B full GGUF replay changed");
    }
    std::printf("ok   fixture B native GGUF vs reference (max_abs=%.3g max_rel=%.3g)\n", max_abs, max_rel);
}

void test_external_rejections(const TempDir & tmp) {
    const std::string manifest_dir = tmp.file("no_gate");
    write_no_gate_pack(manifest_dir);

    GgufBuilder meta;
    build_metadata_only_b(meta);
    size_t callback_calls = 0;
    auto set_data = [](ggml_tensor *, void * ud) {
        ++*static_cast<size_t *>(ud);
    };

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers      = 0;
    mp.load_mode         = LLAMA_LOAD_MODE_NONE;
    mp.use_mmap          = false;
    mp.use_extra_bufts   = false;
    mp.moe_experts_path  = manifest_dir.c_str();
    mp.moe_slot_bank     = (int32_t) kK;

    {
        LogCapture log;
        llama_model_ptr model(llama_model_init_from_user(meta.ctx, set_data, &callback_calls, mp));
        CHECK(model == nullptr, "no-gate external pack for fixture B must be rejected");
        CHECK(callback_calls == 0, "no-gate pack must be rejected before tensor allocation (calls=%zu)", callback_calls);
        CHECK(contains(log.text, "MoE experts currently supports") ||
              (contains(log.text, "layer 1") && contains(log.text, "gate")),
              "no-gate rejection reason must explain arch admission or missing gate, log='%s'", log.text.c_str());
        std::printf("ok   fixture B no-gate external rejected before allocation\n");
    }

    const std::string split_dir = tmp.file("valid_split");
    write_valid_split_pack(split_dir);
    llama_model_params mp2 = mp;
    mp2.moe_experts_path = split_dir.c_str();
    callback_calls = 0;
    {
        LogCapture log;
        llama_model_ptr model(llama_model_init_from_user(meta.ctx, set_data, &callback_calls, mp2));
        CHECK(model == nullptr, "fixture B valid split manifest must still be rejected by model admission");
        CHECK(callback_calls == 0, "fixture B admission rejection must precede tensor allocation");
        std::printf("ok   fixture B external split still rejected by admission (no whitelist)\n");
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    TempDir tmp("moe-fixture-b");
    const std::string path = tmp.file("fixture-b.gguf");
    if (!build_fixture_b_gguf(path)) {
        std::fprintf(stderr, "failed to write fixture B GGUF\n");
        llama_backend_free();
        return 1;
    }
    test_full_gguf_reference(path);
    test_external_rejections(tmp);

    llama_backend_free();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok   moe-fixture-b\n");
    return 0;
}
