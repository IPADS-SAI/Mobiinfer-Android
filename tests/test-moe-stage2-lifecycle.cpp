// Host regression for Stage-2 DSP slot-map graph/step lifecycle parity:
//   1. Default policy keeps automatic Stage-2 selection OFF (unset env emits 0
//      ffn_moe_slots_dsp2 ops even on a 24/32 = 75% decode window).
//   2. Explicit Stage-2 (24/32 window, max_rows=1 and max_rows=4, streak=0):
//      - Single-token decode control reaches all 3 Stage-2 layers and matches
//        the Stage-2 OFF reference logits.
//      - Cropped 2-token ubatch requesting only the last logit (where the last
//        layer is cropped to 1 row after inp_out_ids) MUST NOT emit
//        ffn_moe_slots_dsp2 (n_tokens != ubatch.n_tokens), avoiding a mismatch
//        with begin_stage2_step(ubatch.n_tokens), and MUST match reference logits.
//   3. Multi-row decode (ubatch.n_tokens=2, all logits requested) with
//      explicit Stage-2 + lookahead prefetch active keeps lookahead functional
//      when n_rows exceeds the Stage-2 row limit, and matches reference logits.

#include "moe-fixture-common.h"

#include "ggml-backend.h"
#include "llama-cpp.h"
#include "../src/llama-arch.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace moe_fixture;

namespace {

constexpr int64_t kNVocab  = 32;
constexpr int64_t kNEmbd   = 16;
constexpr int64_t kNHead   = 2;
constexpr int64_t kHeadDim = kNEmbd / kNHead;
constexpr int64_t kNLayer  = 3;
constexpr int64_t kNFFExp  = 8;
constexpr int64_t kNExpert = 32;
constexpr int64_t kK       = 2;
constexpr int64_t kNCtx    = 64;
constexpr float   kEps     = 1e-5f;

int g_failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        ++g_failures; \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
    } \
} while (0)

struct ScopedEnv {
    std::string key;
    bool        had_old = false;
    std::string old_val;

    ScopedEnv(const char * k, const char * v) : key(k) {
        if (const char * prev = std::getenv(k)) {
            had_old = true;
            old_val = prev;
        }
#ifdef _WIN32
        if (v) {
            _putenv_s(k, v);
        } else {
            _putenv_s(k, "");
        }
#else
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
#endif
    }

    ~ScopedEnv() {
#ifdef _WIN32
        if (had_old) {
            _putenv_s(key.c_str(), old_val.c_str());
        } else {
            _putenv_s(key.c_str(), "");
        }
#else
        if (had_old) {
            setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
#endif
    }
};

std::string tn(int il, const char * suffix) {
    return "blk." + std::to_string(il) + "." + suffix + ".weight";
}

bool build_tiny_qwen3moe_fixture(const TempDir & tmp, std::string & model_path, std::string & experts_dir) {
    GgufBuilder b;
    LLM_KV kv(LLM_ARCH_QWEN3MOE);

    b.set_str(kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(), "qwen3moe");
    b.set_str(kv(LLM_KV_GENERAL_NAME).c_str(), "tiny-qwen3moe-stage2-lifecycle");
    b.set_str("tokenizer.ggml.model", "no_vocab");
    b.set_u32(kv(LLM_KV_VOCAB_SIZE).c_str(), (uint32_t) kNVocab);
    b.set_u32(kv(LLM_KV_CONTEXT_LENGTH).c_str(), (uint32_t) kNCtx);
    b.set_u32(kv(LLM_KV_EMBEDDING_LENGTH).c_str(), (uint32_t) kNEmbd);
    b.set_u32(kv(LLM_KV_BLOCK_COUNT).c_str(), (uint32_t) kNLayer);
    b.set_u32(kv(LLM_KV_FEED_FORWARD_LENGTH).c_str(), (uint32_t) (kNFFExp * kK));
    b.set_u32(kv(LLM_KV_ATTENTION_HEAD_COUNT).c_str(), (uint32_t) kNHead);
    b.set_u32(kv(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(), (uint32_t) kNHead);
    b.set_u32(kv(LLM_KV_ATTENTION_KEY_LENGTH).c_str(), (uint32_t) kHeadDim);
    b.set_u32(kv(LLM_KV_ATTENTION_VALUE_LENGTH).c_str(), (uint32_t) kHeadDim);
    b.set_f32(kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), kEps);
    b.set_f32(kv(LLM_KV_ROPE_FREQ_BASE).c_str(), 10000.0f);
    b.set_u32(kv(LLM_KV_EXPERT_COUNT).c_str(), (uint32_t) kNExpert);
    b.set_u32(kv(LLM_KV_EXPERT_USED_COUNT).c_str(), (uint32_t) kK);
    b.set_u32(kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), (uint32_t) kNFFExp);

    bool ok = true;
    ok &= b.add_f32("token_embd.weight",  {kNEmbd, kNVocab}, gen_matrix("token_embd.weight",  kNEmbd, kNVocab));
    ok &= b.add_f32("output_norm.weight", {kNEmbd},          gen_norm("output_norm.weight",   kNEmbd));
    ok &= b.add_f32("output.weight",      {kNEmbd, kNVocab}, gen_matrix("output.weight",      kNEmbd, kNVocab));

    nlohmann::json doc = {
        {"schema_version", 1},
        {"experts_kind", "omni_moe_gguf"},
        {"layout", "layer_major_expert"},
        {"model", {{"arch", "qwen3moe"}, {"expert_count", kNExpert}, {"expert_used_count", kK}}},
    };
    std::vector<int> order((size_t) kNExpert);
    for (int i = 0; i < kNExpert; ++i) {
        order[(size_t) i] = (i + 5) % (int) kNExpert;
    }
    doc["expert_order"]["direction"] = "position_to_logical";

    for (int il = 0; il < kNLayer; ++il) {
        ok &= b.add_f32(tn(il, "attn_norm").c_str(),   {kNEmbd},          gen_norm(tn(il, "attn_norm"), kNEmbd));
        ok &= b.add_f32(tn(il, "attn_q").c_str(),      {kNEmbd, kNEmbd},  gen_matrix(tn(il, "attn_q"), kNEmbd, kNEmbd));
        ok &= b.add_f32(tn(il, "attn_k").c_str(),      {kNEmbd, kNEmbd},  gen_matrix(tn(il, "attn_k"), kNEmbd, kNEmbd));
        ok &= b.add_f32(tn(il, "attn_v").c_str(),      {kNEmbd, kNEmbd},  gen_matrix(tn(il, "attn_v"), kNEmbd, kNEmbd));
        ok &= b.add_f32(tn(il, "attn_output").c_str(), {kNEmbd, kNEmbd},  gen_matrix(tn(il, "attn_output"), kNEmbd, kNEmbd));
        ok &= b.add_f32(tn(il, "attn_q_norm").c_str(), {kHeadDim},        gen_norm(tn(il, "attn_q_norm"), kHeadDim));
        ok &= b.add_f32(tn(il, "attn_k_norm").c_str(), {kHeadDim},        gen_norm(tn(il, "attn_k_norm"), kHeadDim));
        ok &= b.add_f32(tn(il, "ffn_norm").c_str(),    {kNEmbd},          gen_norm(tn(il, "ffn_norm"), kNEmbd));
        ok &= b.add_f32(tn(il, "ffn_gate_inp").c_str(), {kNEmbd, kNExpert}, gen_matrix(tn(il, "ffn_gate_inp"), kNEmbd, kNExpert));

        const auto gate = gen_matrix(tn(il, "ffn_gate_exps"), kNEmbd, kNFFExp, kNExpert);
        const auto up   = gen_matrix(tn(il, "ffn_up_exps"),   kNEmbd, kNFFExp, kNExpert);
        const auto down = gen_matrix(tn(il, "ffn_down_exps"), kNFFExp, kNEmbd, kNExpert);

        const std::string shard = "expert" + std::to_string(il) + ".bin";
        const size_t stride = (size_t) (3 * kNEmbd * kNFFExp);
        std::vector<float> data((size_t) kNExpert * stride);

        auto add_role = [&](const char * family, const char * suffix, int64_t a, int64_t c, size_t off, const std::vector<float> & w) {
            const std::string tname = tn(il, suffix);
            // Poison embedded placeholder so fallback without slot mapping fails loudly.
            ok &= b.add_f32(tname.c_str(), {a, c, kNExpert}, std::vector<float>(w.size(), -99.0f));
            for (int pos = 0; pos < kNExpert; ++pos) {
                const int logical = order[(size_t) pos];
                std::copy_n(w.data() + (size_t) logical * (size_t) (a * c),
                            (size_t) (a * c),
                            data.data() + (size_t) pos * stride + off);
            }
            doc["entries"].push_back({
                {"layer", il},
                {"tensor_family", family},
                {"tensor_name", tname},
                {"quant_type", "F32"},
                {"shape", {a, c, kNExpert}},
                {"exact_byte_length", (size_t) (kNExpert * a * c * 4)},
                {"bytes_per_expert", (size_t) (a * c * 4)},
                {"repacked_file", shard},
                {"repacked_offset", off * 4},
                {"expert_stride", stride * 4},
            });
        };

        add_role("ffn_gate_exps", "ffn_gate_exps", kNEmbd,  kNFFExp, 0,                             gate);
        add_role("ffn_up_exps",   "ffn_up_exps",   kNEmbd,  kNFFExp, (size_t) (kNEmbd * kNFFExp),   up);
        add_role("ffn_down_exps", "ffn_down_exps", kNFFExp, kNEmbd,  (size_t) (2 * kNEmbd * kNFFExp), down);

        doc["expert_order"]["orders"][std::to_string(il)] = order;
        ok &= write_file(tmp.file(shard.c_str()), data.data(), data.size() * sizeof(float));
    }

    ok &= write_text(tmp.file("manifest.json"), doc.dump());
    model_path  = tmp.file("tiny-qwen3moe.gguf");
    experts_dir = tmp.path.string();
    ok &= b.write(model_path);
    return ok;
}

struct EvalProbe {
    int dsp2_count = 0;
    int cpu_slot_count = 0;
    int dsp2_layers_mask = 0;
    int lookahead_count = 0;

    void reset() {
        dsp2_count = 0;
        cpu_slot_count = 0;
        dsp2_layers_mask = 0;
        lookahead_count = 0;
    }
};

bool eval_probe_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        return true;
    }
    auto * p = static_cast<EvalProbe *>(user_data);
    const char * name = ggml_get_name(t);
    if (!name) {
        return true;
    }
    if (std::strncmp(name, "ffn_moe_slots_dsp2-", 19) == 0) {
        ++p->dsp2_count;
        const int il = std::atoi(name + 19);
        if (il >= 0 && il < 30) {
            p->dsp2_layers_mask |= (1 << il);
        }
    } else if (std::strncmp(name, "ffn_moe_slots-", 14) == 0) {
        ++p->cpu_slot_count;
    } else if (std::strncmp(name, "prefetch_router_logits-", 23) == 0) {
        ++p->lookahead_count;
    }
    return true;
}

struct DecodeOutcome {
    int                dsp2_on_single = 0;
    int                dsp2_mask_on_single = 0;
    int                lookahead_on_single = 0;
    int                dsp2_on_cropped2 = 0;
    int                dsp2_mask_on_cropped2 = 0;
    int                dsp2_on_full2 = 0;
    std::vector<float> logits_single;
    std::vector<float> logits_cropped2;
    std::vector<float> logits_full2_last;
};

bool run_sequence(
        const std::string & model_path,
        const std::string & experts_dir,
        const char *        stage2_env,      // nullptr = unset (auto), "0" or "1"
        const char *        max_rows_env,    // "1" or "4"
        const char *        lookahead_env,   // "0" or "1"
        DecodeOutcome &     out) {
    ScopedEnv e_win("LLAMA_MOE_DECODE_WINDOW", "24");
    ScopedEnv e_mr("LLAMA_MOE_WINDOW_MAX_ROWS", max_rows_env);
    ScopedEnv e_s2("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", stage2_env);
    ScopedEnv e_st("LLAMA_MOE_DSP_STAGE2_STREAK", "0");
    ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", lookahead_env);
    ScopedEnv e_lad("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "2");
    ScopedEnv e_pfq("LLAMA_MOE_PREFETCH_QUEUE", "0");
    ScopedEnv e_io("LLAMA_MOE_IO_THREADS", "2");
    ScopedEnv e_sh("LLAMA_MOE_SHARED_DECODE", "0");
    ScopedEnv e_fp("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = 0;
    mparams.use_mmap           = false;
    mparams.moe_experts_path   = experts_dir.c_str();
    mparams.moe_slot_bank      = 32;

    llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
    if (!model) {
        std::fprintf(stderr, "Failed to load tiny qwen3moe model\n");
        return false;
    }

    EvalProbe probe;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) kNCtx;
    cparams.n_batch         = 16;
    cparams.n_ubatch        = 16;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.cb_eval         = eval_probe_cb;
    cparams.cb_eval_user_data = &probe;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        std::fprintf(stderr, "Failed to init context\n");
        return false;
    }

    auto decode_one = [&](llama_token tok, llama_pos pos) -> bool {
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch.n_tokens     = 1;
        batch.token[0]     = tok;
        batch.pos[0]       = pos;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        const int rc = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        return rc == 0;
    };

    // 1. Two 1-token warmup decodes (exact @yydhYYDH reproducer sequence).
    if (!decode_one(1, 0)) { return false; }
    probe.reset();
    if (!decode_one(2, 1)) { return false; }
    out.dsp2_on_single      = probe.dsp2_count;
    out.dsp2_mask_on_single = probe.dsp2_layers_mask;
    out.lookahead_on_single = probe.lookahead_count;
    const float * l1 = llama_get_logits_ith(ctx.get(), 0);
    if (!l1) { return false; }
    out.logits_single.assign(l1, l1 + kNVocab);

    // 2. Cropped 2-token ubatch requesting ONLY the last logit (logits={0, 1}).
    //    The last layer sees cur->ne[1] == 1 after inp_out_ids while ubatch.n_tokens == 2.
    probe.reset();
    {
        llama_batch batch = llama_batch_init(2, 0, 1);
        batch.n_tokens     = 2;
        batch.token[0]     = 3; batch.pos[0] = 2; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 0;
        batch.token[1]     = 4; batch.pos[1] = 3; batch.n_seq_id[1] = 1; batch.seq_id[1][0] = 0; batch.logits[1] = 1;
        const int rc = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        if (rc != 0) { return false; }
    }
    out.dsp2_on_cropped2      = probe.dsp2_count;
    out.dsp2_mask_on_cropped2 = probe.dsp2_layers_mask;
    const float * l2 = llama_get_logits_ith(ctx.get(), 1);
    if (!l2) { return false; }
    out.logits_cropped2.assign(l2, l2 + kNVocab);

    // 3. Uncropped 2-token ubatch requesting BOTH logits (logits={1, 1}).
    probe.reset();
    {
        llama_batch batch = llama_batch_init(2, 0, 1);
        batch.n_tokens     = 2;
        batch.token[0]     = 5; batch.pos[0] = 4; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
        batch.token[1]     = 6; batch.pos[1] = 5; batch.n_seq_id[1] = 1; batch.seq_id[1][0] = 0; batch.logits[1] = 1;
        const int rc = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        if (rc != 0) { return false; }
    }
    out.dsp2_on_full2 = probe.dsp2_count;
    const float * l3 = llama_get_logits_ith(ctx.get(), 1);
    if (!l3) { return false; }
    out.logits_full2_last.assign(l3, l3 + kNVocab);

    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    TempDir tmp("moe-stage2-lifecycle");
    std::string model_path, experts_dir;
    CHECK(build_tiny_qwen3moe_fixture(tmp, model_path, experts_dir), "build tiny qwen3moe fixture");
    if (g_failures != 0) {
        llama_backend_free();
        return 1;
    }

    // Reference: Stage-2 explicitly OFF, max_rows=1.
    DecodeOutcome ref_mr1;
    CHECK(run_sequence(model_path, experts_dir, "0", "1", "0", ref_mr1), "ref STAGE2=0 max_rows=1");
    CHECK(ref_mr1.dsp2_on_single == 0 && ref_mr1.dsp2_on_cropped2 == 0 && ref_mr1.dsp2_on_full2 == 0,
          "STAGE2=0 emits 0 dsp2 ops (got %d/%d/%d)",
          ref_mr1.dsp2_on_single, ref_mr1.dsp2_on_cropped2, ref_mr1.dsp2_on_full2);

    // Case 1: Default auto policy (LLAMA_MOE_DSP_SLOT_MAP_STAGE2 unset) on 24/32 (75%) window.
    // Must stay OFF by default per maintainer policy until step/backend/residency checks agree.
    DecodeOutcome auto_mr1;
    CHECK(run_sequence(model_path, experts_dir, nullptr, "1", "0", auto_mr1), "auto (unset) max_rows=1");
    CHECK(auto_mr1.dsp2_on_single == 0 && auto_mr1.dsp2_on_cropped2 == 0 && auto_mr1.dsp2_on_full2 == 0,
          "auto Stage-2 stays OFF by default (got single=%d cropped2=%d full2=%d)",
          auto_mr1.dsp2_on_single, auto_mr1.dsp2_on_cropped2, auto_mr1.dsp2_on_full2);
    CHECK(max_abs_diff(auto_mr1.logits_cropped2, ref_mr1.logits_cropped2) < 1e-4f,
          "auto cropped2 logits match ref");

    // Case 2: Explicit Stage-2 ON, 24/32 window, max_rows=1, streak=0 (exact @yydhYYDH reproducer).
    DecodeOutcome exp_mr1;
    CHECK(run_sequence(model_path, experts_dir, "1", "1", "0", exp_mr1), "explicit STAGE2=1 max_rows=1");
    CHECK(exp_mr1.dsp2_on_single == (int) kNLayer && exp_mr1.dsp2_mask_on_single == ((1 << kNLayer) - 1),
          "explicit max_rows=1 single-token control reaches all 3 Stage-2 layers (got count=%d mask=0x%x)",
          exp_mr1.dsp2_on_single, exp_mr1.dsp2_mask_on_single);
    CHECK(exp_mr1.dsp2_on_cropped2 == 0,
          "explicit max_rows=1 cropped 2-token ubatch must NOT emit ffn_moe_slots_dsp2 (got count=%d mask=0x%x)",
          exp_mr1.dsp2_on_cropped2, exp_mr1.dsp2_mask_on_cropped2);
    CHECK(exp_mr1.dsp2_on_full2 == 0,
          "explicit max_rows=1 uncropped 2-token ubatch exceeds max_rows=1 (got %d)", exp_mr1.dsp2_on_full2);
    CHECK(max_abs_diff(exp_mr1.logits_single, ref_mr1.logits_single) < 1e-4f,
          "explicit max_rows=1 single-token logits match ref (diff=%g)",
          max_abs_diff(exp_mr1.logits_single, ref_mr1.logits_single));
    CHECK(max_abs_diff(exp_mr1.logits_cropped2, ref_mr1.logits_cropped2) < 1e-4f,
          "explicit max_rows=1 cropped 2-token logits match ref (diff=%g)",
          max_abs_diff(exp_mr1.logits_cropped2, ref_mr1.logits_cropped2));
    CHECK(max_abs_diff(exp_mr1.logits_full2_last, ref_mr1.logits_full2_last) < 1e-4f,
          "explicit max_rows=1 full 2-token logits match ref (diff=%g)",
          max_abs_diff(exp_mr1.logits_full2_last, ref_mr1.logits_full2_last));

    // Case 3: Explicit Stage-2 ON, max_rows=4 (multi-row window):
    // Even when max_rows >= 2, the cropped last layer (cur->ne[1]=1 != ubatch.n_tokens=2)
    // must NOT emit ffn_moe_slots_dsp2 (layers 0 & 1 have 2==2 so they may, while layer 2 is skipped),
    // and uncropped 2-token decode reaches all 3 Stage-2 layers cleanly.
    DecodeOutcome ref_mr4;
    CHECK(run_sequence(model_path, experts_dir, "0", "4", "1", ref_mr4), "ref STAGE2=0 max_rows=4 lookahead=1");
    CHECK(ref_mr4.lookahead_on_single > 0,
          "STAGE2=0 with lookahead=1 emits prefetch_router_logits (got %d)", ref_mr4.lookahead_on_single);
    DecodeOutcome auto_mr4;
    CHECK(run_sequence(model_path, experts_dir, nullptr, "4", "1", auto_mr4), "auto (unset) max_rows=4 lookahead=1");
    CHECK(auto_mr4.dsp2_on_single == 0 && auto_mr4.lookahead_on_single == ref_mr4.lookahead_on_single,
          "auto Stage-2 OFF preserves lookahead on single-token decode (dsp2=%d lookahead=%d vs ref=%d)",
          auto_mr4.dsp2_on_single, auto_mr4.lookahead_on_single, ref_mr4.lookahead_on_single);
    DecodeOutcome exp_mr4;
    CHECK(run_sequence(model_path, experts_dir, "1", "4", "1", exp_mr4), "explicit STAGE2=1 max_rows=4 lookahead=1");
    CHECK(exp_mr4.dsp2_on_single == (int) kNLayer,
          "explicit max_rows=4 single-token reaches all 3 Stage-2 layers (got %d)", exp_mr4.dsp2_on_single);
    CHECK(exp_mr4.lookahead_on_single == 0,
          "explicit max_rows=4 Stage-2 skips redundant lookahead on single-token decode (got %d)",
          exp_mr4.lookahead_on_single);
    CHECK((exp_mr4.dsp2_mask_on_cropped2 & (1 << (kNLayer - 1))) == 0,
          "explicit max_rows=4 cropped last layer (n_tokens=1 != ubatch.n_tokens=2) must NOT emit dsp2 (mask=0x%x)",
          exp_mr4.dsp2_mask_on_cropped2);
    CHECK(exp_mr4.dsp2_on_full2 == (int) kNLayer,
          "explicit max_rows=4 uncropped 2-token reaches all 3 Stage-2 layers (got %d)", exp_mr4.dsp2_on_full2);
    CHECK(max_abs_diff(exp_mr4.logits_single, ref_mr4.logits_single) < 1e-4f,
          "explicit max_rows=4 single logits match ref");
    CHECK(max_abs_diff(exp_mr4.logits_cropped2, ref_mr4.logits_cropped2) < 1e-4f,
          "explicit max_rows=4 cropped2 logits match ref");
    CHECK(max_abs_diff(exp_mr4.logits_full2_last, ref_mr4.logits_full2_last) < 1e-4f,
          "explicit max_rows=4 full2 logits match ref");

    // Case 4: OMNI_DSP_SLOT_MAP_STAGE2=0 kill-switch disables Stage-2 even when
    // LLAMA_MOE_DSP_SLOT_MAP_STAGE2=1 and LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW=0.
    {
        ScopedEnv e_fw("LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0");
        ScopedEnv e_omni_kill("OMNI_DSP_SLOT_MAP_STAGE2", "0");
        DecodeOutcome kill_mr1;
        CHECK(run_sequence(model_path, experts_dir, "1", "1", "0", kill_mr1),
              "OMNI_DSP_SLOT_MAP_STAGE2=0 kill-switch run");
        CHECK(kill_mr1.dsp2_on_single == 0 && kill_mr1.dsp2_on_cropped2 == 0 && kill_mr1.dsp2_on_full2 == 0,
              "OMNI_DSP_SLOT_MAP_STAGE2=0 must emit 0 dsp2 ops (got %d/%d/%d)",
              kill_mr1.dsp2_on_single, kill_mr1.dsp2_on_cropped2, kill_mr1.dsp2_on_full2);
        CHECK(max_abs_diff(kill_mr1.logits_single, ref_mr1.logits_single) < 1e-4f,
              "kill-switch single logits match ref");
    }

    // Case 5: Adaptive Stage-2 (FIXED_WINDOW=0, STREAK=1) alongside
    // LLAMA_MOE_DECODE_SPLIT_OVERLAP=1 must not let decode_split intercept
    // single-token warmup steps, allowing hot layers to graduate cleanly to
    // Stage-2 with reference-matching logits.
    {
        ScopedEnv e_win("LLAMA_MOE_DECODE_WINDOW", "24");
        ScopedEnv e_mr("LLAMA_MOE_WINDOW_MAX_ROWS", "4");
        ScopedEnv e_fw("LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0");
        ScopedEnv e_s2("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "1");
        ScopedEnv e_st("LLAMA_MOE_DSP_STAGE2_STREAK", "1");
        ScopedEnv e_ds("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "1");
        ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        ScopedEnv e_pfq("LLAMA_MOE_PREFETCH_QUEUE", "0");
        ScopedEnv e_io("LLAMA_MOE_IO_THREADS", "2");
        ScopedEnv e_sh("LLAMA_MOE_SHARED_DECODE", "0");
        ScopedEnv e_fp("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers       = 0;
        mparams.use_mmap           = false;
        mparams.moe_experts_path   = experts_dir.c_str();
        mparams.moe_slot_bank      = 32;

        llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
        CHECK(model != nullptr, "Case 5 model load");
        if (model) {
            EvalProbe probe;
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = (uint32_t) kNCtx;
            cparams.n_batch         = 16;
            cparams.n_ubatch        = 16;
            cparams.n_threads       = 2;
            cparams.n_threads_batch = 2;
            cparams.cb_eval         = eval_probe_cb;
            cparams.cb_eval_user_data = &probe;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            CHECK(ctx != nullptr, "Case 5 ctx init");
            if (ctx) {
                int max_dsp2_seen = 0;
                // Run enough single-token steps on repeated tokens so all 3 layers hit
                // streak>=1 and cross the graduation interval (step 16 / >=4 grads).
                for (int step = 0; step < 20; ++step) {
                    probe.reset();
                    llama_batch batch = llama_batch_init(1, 0, 1);
                    batch.n_tokens     = 1;
                    batch.token[0]     = (llama_token) (1 + (step % 2));
                    batch.pos[0]       = (llama_pos) step;
                    batch.n_seq_id[0]  = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0]    = 1;
                    const int rc = llama_decode(ctx.get(), batch);
                    llama_batch_free(batch);
                    CHECK(rc == 0, "Case 5 decode step %d failed", step);
                    if (step == 1) {
                        const float * l = llama_get_logits_ith(ctx.get(), 0);
                        CHECK(l != nullptr, "Case 5 logits null at step 1");
                        if (l) {
                            std::vector<float> got(l, l + kNVocab);
                            CHECK(max_abs_diff(got, ref_mr1.logits_single) < 1e-4f,
                                  "Case 5 step 1 logits match ref (diff=%g)",
                                  max_abs_diff(got, ref_mr1.logits_single));
                        }
                    }
                    if (probe.dsp2_count > max_dsp2_seen) {
                        max_dsp2_seen = probe.dsp2_count;
                    }
                }
                CHECK(max_dsp2_seen > 0,
                      "Case 5 adaptive Stage-2 with DECODE_SPLIT_OVERLAP=1 must graduate (max_dsp2=%d)",
                      max_dsp2_seen);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Case 6: Alternating B=1 <-> multi-row (n_tokens=2) verify with active
    //         lookahead prefetch (merge_prefetch=1 and =2) + fixed-window
    //         Stage-2 + decode-split overlap.
    //         Verifies that re-entering Stage-2 after a non-Stage-2 step drains
    //         in-flight lookahead workers, merged prefetch respects the Stage-2
    //         bypass guard, and logits match the Stage-2-off reference.
    // -----------------------------------------------------------------------
    {
        auto run_alt = [&](bool stage2_on, const char * merge_pf,
                           std::vector<float> & out_logits, int & out_b1_dsp2, int & out_mr_dsp2) {
            out_logits.clear();
            out_b1_dsp2 = 0;
            out_mr_dsp2 = 0;
            ScopedEnv e_win("LLAMA_MOE_DECODE_WINDOW", "16");
            ScopedEnv e_mr("LLAMA_MOE_WINDOW_MAX_ROWS", "4");
            ScopedEnv e_fw("LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "1");
            ScopedEnv e_s2("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", stage2_on ? "1" : "0");
            ScopedEnv e_st("LLAMA_MOE_DSP_STAGE2_STREAK", "2");
            ScopedEnv e_ds("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "1");
            ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1");
            ScopedEnv e_lh("LLAMA_MOE_LOOKAHEAD_HORIZON", "2");
            ScopedEnv e_pfq("LLAMA_MOE_PREFETCH_QUEUE", "4");
            ScopedEnv e_mpf("LLAMA_MOE_MERGE_PREFETCH", merge_pf);
            ScopedEnv e_io("LLAMA_MOE_IO_THREADS", "2");
            ScopedEnv e_sh("LLAMA_MOE_SHARED_DECODE", "0");
            ScopedEnv e_fp("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");

            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers       = 0;
            mparams.use_mmap           = false;
            mparams.moe_experts_path   = experts_dir.c_str();
            mparams.moe_slot_bank      = 32;

            llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
            CHECK(model != nullptr, "Case 6 model load (s2=%d mp=%s)", stage2_on ? 1 : 0, merge_pf);
            if (!model) return;

            EvalProbe probe;
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx             = (uint32_t) kNCtx;
            cparams.n_batch           = 16;
            cparams.n_ubatch          = 16;
            cparams.n_threads         = 2;
            cparams.n_threads_batch   = 2;
            cparams.cb_eval           = eval_probe_cb;
            cparams.cb_eval_user_data = &probe;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            CHECK(ctx != nullptr, "Case 6 ctx init (s2=%d mp=%s)", stage2_on ? 1 : 0, merge_pf);
            if (!ctx) return;

            llama_pos pos = 0;
            for (int step = 0; step < 12; ++step) {
                probe.reset();
                llama_batch batch = llama_batch_init(1, 0, 1);
                batch.n_tokens = 1;
                batch.token[0] = (llama_token) (1 + (step % 2));
                batch.pos[0]   = pos++;
                batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                const int rc = llama_decode(ctx.get(), batch);
                llama_batch_free(batch);
                CHECK(rc == 0, "Case 6 warmup step %d failed", step);
                if (probe.dsp2_count > out_b1_dsp2) out_b1_dsp2 = probe.dsp2_count;
            }
            for (int step = 0; step < 12; ++step) {
                probe.reset();
                const bool mr = (step % 2 == 0);
                llama_batch batch = llama_batch_init(mr ? 2 : 1, 0, 1);
                batch.n_tokens = mr ? 2 : 1;
                batch.token[0] = (llama_token) (1 + (step % 4));
                batch.pos[0]   = pos++;
                batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = mr ? 0 : 1;
                if (mr) {
                    batch.token[1] = (llama_token) (2 + (step % 4));
                    batch.pos[1]   = pos++;
                    batch.n_seq_id[1] = 1; batch.seq_id[1][0] = 0; batch.logits[1] = 1;
                }
                const int rc = llama_decode(ctx.get(), batch);
                llama_batch_free(batch);
                CHECK(rc == 0, "Case 6 alternating step %d (mr=%d) failed", step, mr ? 1 : 0);
                if (mr) {
                    if (probe.dsp2_count > out_mr_dsp2) out_mr_dsp2 = probe.dsp2_count;
                } else {
                    if (probe.dsp2_count > out_b1_dsp2) out_b1_dsp2 = probe.dsp2_count;
                }
            }
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            CHECK(logits != nullptr, "Case 6 final logits null");
            if (logits) {
                const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                out_logits.assign(logits, logits + nv);
            }
        };

        std::vector<float> ref_logits;
        int ref_b1 = 0, ref_mr = 0;
        run_alt(/*stage2_on=*/false, "1", ref_logits, ref_b1, ref_mr);
        CHECK(ref_b1 == 0 && ref_mr == 0, "Case 6 ref should have 0 dsp2 ops");

        for (const char * mp : { "1", "2" }) {
            std::vector<float> test_logits;
            int test_b1 = 0, test_mr = 0;
            run_alt(/*stage2_on=*/true, mp, test_logits, test_b1, test_mr);
            CHECK(test_b1 > 0, "Case 6 (mp=%s) B=1 should graduate Stage-2", mp);
            CHECK(test_mr == 0, "Case 6 (mp=%s) fixed-window multi-row must stay off Stage-2 (got %d)", mp, test_mr);
            CHECK(test_logits.size() == ref_logits.size() && !ref_logits.empty(),
                  "Case 6 (mp=%s) logits size mismatch", mp);
            float max_diff = 0.0f;
            for (size_t i = 0; i < std::min(test_logits.size(), ref_logits.size()); ++i) {
                max_diff = std::max(max_diff, std::fabs(test_logits[i] - ref_logits[i]));
            }
            CHECK(max_diff < 1e-4f,
                  "Case 6 (mp=%s) alternating B=1<->MR+lookahead logits diff=%.6f", mp, max_diff);
        }
    }

    llama_backend_free();
    std::printf("test-moe-stage2-lifecycle: %s (%d failure(s))\n",
                g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
