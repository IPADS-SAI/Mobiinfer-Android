// End-to-end checks for two llama_kv_cache sequence operations, through the public llama_memory_* API
// on a small synthetic LLAMA model (CPU only):
//   1. llama_memory_seq_div must queue the same K-shift as the llama_memory_seq_add calls that move the
//      cells to the same positions; next-token logits after the shift must therefore be identical.
//   2. a same-stream llama_memory_seq_cp into a destination that already holds some of the cells
//      (repeated or overlapping copies) must leave the destination's position bounds exact, so a later
//      full removal really empties the destination and a fresh decode from position 0 is accepted.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-memory.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            ++g_fail;                                                                       \
            std::fprintf(stderr, "FAIL [line %d]: %s -- %s\n", __LINE__, #cond, (msg));     \
        }                                                                                   \
    } while (0)

constexpr int N_VOCAB = 32;

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    std::mt19937 gen(static_cast<uint32_t>(*static_cast<const size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 1.0f);
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (auto & v : tmp) {
            v = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (auto & v : tmp) {
            v = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    }
}

llama_model_ptr make_model() {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(32));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);

    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(N_VOCAB));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string>  tok_strs(N_VOCAB);
    std::vector<const char *> tok_ptrs(N_VOCAB);
    std::vector<float>        tok_scores(N_VOCAB, 0.0f);
    std::vector<int32_t>      tok_types(N_VOCAB, 1);
    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    for (int t = 3; t < N_VOCAB; ++t) {
        tok_strs[t] = " t" + std::to_string(t);
    }
    for (int t = 0; t < N_VOCAB; ++t) {
        tok_ptrs[t] = tok_strs[t].c_str();
    }
    gguf_set_arr_str(gguf.get(),  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
            break;
        }
    }
    devs.push_back(nullptr);
    mparams.devices = devs.data();

    size_t seed = 1234;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mparams));
}

llama_context_ptr make_ctx(llama_model * model, uint32_t n_seq_max) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 64;
    cparams.n_batch    = 16;
    cparams.n_ubatch   = 16;
    cparams.n_seq_max  = n_seq_max;
    cparams.kv_unified = true; // all sequences share one stream -> same-stream seq_cp path
    cparams.n_threads  = 2;
    cparams.n_threads_batch = 2;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

// decode tokens[i] at positions p0 + i in sequence seq; logits only for the last token
int decode_seq(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos p0, llama_seq_id seq) {
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = p0 + static_cast<llama_pos>(i);
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i]    = (i + 1 == tokens.size());
    }
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

std::vector<float> last_logits(llama_context * ctx) {
    const float * l = llama_get_logits_ith(ctx, -1);
    return l ? std::vector<float>(l, l + N_VOCAB) : std::vector<float>();
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return INFINITY;
    }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY; // non-finite logits must never compare equal
        }
        m = std::fmax(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

const std::vector<llama_token> k_prompt = { 1, 7, 11, 13, 17, 19, 23, 29 }; // positions 0..7

// 1. seq_div(0, [4, 8), 2) moves positions 4,5,6,7 -> 2,2,3,3. The seq_add calls below move the same cells
//    to the same positions (4->2, 5->2, 6->3, 7->3). In both contexts the metadata are identical afterwards,
//    and the pending K-shift must rotate each key from its old to its new position, i.e. by (new - old).
void test_seq_div_matches_seq_add(llama_model * model) {
    llama_context_ptr ctx_div = make_ctx(model, 1);
    llama_context_ptr ctx_add = make_ctx(model, 1);
    if (!ctx_div || !ctx_add) {
        CHECK(false, "context creation failed");
        return;
    }
    CHECK(decode_seq(ctx_div.get(), k_prompt, 0, 0) == 0, "prompt decode (div)");
    CHECK(decode_seq(ctx_add.get(), k_prompt, 0, 0) == 0, "prompt decode (add)");

    llama_memory_t mem_div = llama_get_memory(ctx_div.get());
    llama_memory_t mem_add = llama_get_memory(ctx_add.get());
    CHECK(llama_memory_can_shift(mem_div), "model must support K-shift");

    llama_memory_seq_div(mem_div, 0, 4, 8, 2);

    llama_memory_seq_add(mem_add, 0, 4, 5, -2); // 4 -> 2
    llama_memory_seq_add(mem_add, 0, 5, 7, -3); // 5 -> 2, 6 -> 3
    llama_memory_seq_add(mem_add, 0, 7, 8, -4); // 7 -> 3

    CHECK(llama_memory_seq_pos_max(mem_div, 0) == 3, "div: max position after division");
    CHECK(llama_memory_seq_pos_max(mem_add, 0) == 3, "add: max position after shifts");

    // the next decode applies the pending K-shift, then attends over the shifted keys
    const std::vector<llama_token> q = { 5 };
    CHECK(decode_seq(ctx_div.get(), q, 4, 0) == 0, "query decode (div)");
    CHECK(decode_seq(ctx_add.get(), q, 4, 0) == 0, "query decode (add)");

    const float d = max_abs_diff(last_logits(ctx_div.get()), last_logits(ctx_add.get()));
    std::printf("seq_div vs seq_add: max |dlogit| = %.6g\n", d);
    CHECK(d <= 1e-5f, "seq_div must apply the same K-shift as the equivalent seq_add calls");
}

// 2. Copy into a destination that already holds some of the source cells, then remove the destination
//    completely. Its bounds must report empty and a new decode of the destination from position 0 must work.
void run_cp_case(llama_model * model, const char * name, const std::vector<std::pair<llama_pos, llama_pos>> & copies) {
    llama_context_ptr ctx = make_ctx(model, 2);
    if (!ctx) {
        CHECK(false, "context creation failed");
        return;
    }
    llama_memory_t mem = llama_get_memory(ctx.get());

    CHECK(decode_seq(ctx.get(), k_prompt, 0, 0) == 0, name);

    // the destination holds the union of the copied ranges, each cell counted once
    std::vector<bool> in_dst(k_prompt.size(), false);
    for (const auto & c : copies) {
        llama_memory_seq_cp(mem, 0, 1, c.first, c.second);
        for (llama_pos p = 0; p < (llama_pos) k_prompt.size(); ++p) {
            if ((c.first < 0 || p >= c.first) && (c.second < 0 || p < c.second)) {
                in_dst[p] = true;
            }
        }
    }
    llama_pos lo = -1;
    llama_pos hi = -1;
    uint32_t  n_dst = 0;
    for (llama_pos p = 0; p < (llama_pos) k_prompt.size(); ++p) {
        if (in_dst[p]) {
            lo = lo < 0 ? p : lo;
            hi = p;
            ++n_dst;
        }
    }
    CHECK(llama_memory_seq_pos_min(mem, 1) == lo, name);
    CHECK(llama_memory_seq_pos_max(mem, 1) == hi, name);
    // per-sequence cell count of the KV cache (llama_kv_cells::seq_cell_count)
    const uint32_t n_cnt = mem->state_seq_min_kv_cells(1);
    std::printf("%s: seq 1 cell count after copies = %u (expected %u)\n", name, n_cnt, n_dst);
    CHECK(n_cnt == n_dst, name);

    CHECK(llama_memory_seq_rm(mem, 1, -1, -1), name);
    const llama_pos pmin = llama_memory_seq_pos_min(mem, 1);
    const llama_pos pmax = llama_memory_seq_pos_max(mem, 1);
    std::printf("%s: after full removal of seq 1: pos_min = %d, pos_max = %d (expected -1, -1)\n", name, pmin, pmax);
    CHECK(pmin == -1 && pmax == -1, name);
    CHECK(mem->state_seq_min_kv_cells(1) == 0, name);

    // the source is untouched
    CHECK(llama_memory_seq_pos_min(mem, 0) == 0 && llama_memory_seq_pos_max(mem, 0) == 7, name);

    // a fresh request on seq 1 starts at position 0; stale bounds make llama_decode reject it
    const std::vector<llama_token> fresh = { 1, 3, 4 };
    const int rc = decode_seq(ctx.get(), fresh, 0, 1);
    std::printf("%s: fresh decode of seq 1 from position 0: rc = %d (expected 0)\n", name, rc);
    CHECK(rc == 0, name);
}

void test_seq_cp_into_partially_present_dst(llama_model * model) {
    run_cp_case(model, "cp twice",        { { -1, -1 }, { -1, -1 } });
    run_cp_case(model, "cp overlapping",  { {  0,  4 }, {  2,  8 } });
}

} // namespace

int main() {
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    llama_model_ptr model = make_model();
    if (!model) {
        std::fprintf(stderr, "FAIL: synthetic model creation failed\n");
        return 1;
    }

    test_seq_div_matches_seq_add(model.get());
    test_seq_cp_into_partially_present_dst(model.get());

    model.reset();
    llama_backend_free();

    if (g_fail != 0) {
        std::fprintf(stderr, "test-kv-seq-div-cp: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test-kv-seq-div-cp: OK\n");
    return 0;
}
