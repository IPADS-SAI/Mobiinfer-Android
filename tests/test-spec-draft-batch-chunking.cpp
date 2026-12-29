// Host ASan+UBSan regression test for draft batch chunking in speculative decoding:
//   1. draft-simple unfiltered process() with n_tokens > llama_n_batch(ctx_dft)
//      (both exact-multiple and non-multiple spans) matches unchunked reference draft output.
//   2. draft-simple process() when llama_n_ubatch(ctx_dft) < llama_n_batch(ctx_dft).
//   3. draft-simple filtered mixed-sequence process() (one suspended seq + one active seq)
//      with active tokens > llama_n_batch(ctx_dft).
//   4. draft-simple process() with llama_batch_get_one() (null pos/seq_id/logits) and
//      n_tokens > llama_n_batch(ctx_dft).
//   5. Direct helper checks for common_speculative_draft_max_chunk() and
//      common_speculative_decode_batch_chunked().
//   6. Dense and sparse parallel draft steps with more live slots than draft rows.

#include "common.h"
#include "speculative.h"
#include "speculative-internal.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static bool silent_progress(float, void *) { return true; }

static void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    std::normal_distribution<float> dis(0.0f, 2.0e-2f);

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

static gguf_context_ptr build_llama_gguf(uint32_t n_layer, uint32_t n_embd, uint32_t n_head,
                                         uint32_t n_head_kv, uint32_t n_ff, uint32_t n_vocab,
                                         uint32_t n_ctx_train) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, ret.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "llama");
    std::vector<std::string> tokens(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> token_types(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "t" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,       tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES,     scores);
    gguf_set_arr_data(ret.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());

    return ret;
}

static llama_tokens run_draft_simple_prefill_and_draft(
        llama_model * model_tgt,
        llama_model * model_dft,
        uint32_t dft_n_batch,
        uint32_t dft_n_ubatch,
        const std::vector<llama_token> & prompt,
        llama_token id_last,
        llama_pos & out_dft_pos_max) {
    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 512;
    cp_tgt.n_batch         = 256;
    cp_tgt.n_ubatch        = 256;
    cp_tgt.n_seq_max       = 1;
    cp_tgt.n_threads       = 2;
    cp_tgt.n_threads_batch = 2;

    llama_context_params cp_dft = cp_tgt;
    cp_dft.n_batch  = dft_n_batch;
    cp_dft.n_ubatch = dft_n_ubatch;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt, cp_tgt));
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft, cp_dft));
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr, "init target & draft contexts (b=%u, ub=%u)", dft_n_batch, dft_n_ubatch);
    if (!ctx_tgt || !ctx_dft) {
        out_dft_pos_max = -1;
        return {};
    }

    common_params_speculative sparams;
    sparams.types              = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    sparams.draft.mparams.path = "synthetic-draft.gguf";
    sparams.draft.ctx_tgt      = ctx_tgt.get();
    sparams.draft.ctx_dft      = ctx_dft.get();
    sparams.draft.n_max        = 4;
    sparams.draft.n_min        = 1;
    sparams.draft.p_min        = 0.0f;

    auto * spec = common_speculative_init(sparams, 1);
    CHECK(spec != nullptr, "init draft-simple spec (b=%u, ub=%u)", dft_n_batch, dft_n_ubatch);
    if (!spec) {
        out_dft_pos_max = -1;
        return {};
    }

    const int32_t n_tok = (int32_t) prompt.size();
    llama_batch b = llama_batch_init(n_tok, 0, 1);
    for (int32_t i = 0; i < n_tok; ++i) {
        common_batch_add(b, prompt[(size_t) i], i, { 0 }, i == n_tok - 1);
    }

    CHECK(llama_decode(ctx_tgt.get(), b) == 0, "target decode %d tokens", n_tok);
    CHECK(common_speculative_process(spec, b), "draft-simple process %d tokens (b=%u, ub=%u)", n_tok, dft_n_batch, dft_n_ubatch);
    out_dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);

    common_speculative_begin(spec, 0, prompt);
    llama_tokens out_draft;
    common_speculative_get_draft_params(spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ 4,
        /* .n_past   = */ n_tok,
        /* .id_last  = */ id_last,
        /* .prompt   = */ &prompt,
        /* .result   = */ &out_draft,
        /* .p_min    = */ 0.0f,
    };
    common_speculative_draft(spec);

    llama_batch_free(b);
    common_speculative_free(spec);
    return out_draft;
}

static void test_unfiltered_chunking_parity(llama_model * model_tgt, llama_model * model_dft, uint32_t n_vocab) {
    // Test both exact-multiple (128 = 4 * 32) and non-multiple (100 = 3 * 32 + 4) prompt spans.
    for (int32_t n_tok : { 128, 100 }) {
        std::vector<llama_token> prompt((size_t) n_tok);
        for (int32_t i = 0; i < n_tok; ++i) {
            prompt[(size_t) i] = (llama_token) ((i * 7 + 3) % (int32_t) n_vocab);
        }
        const llama_token id_last = (llama_token) (11 % n_vocab);

        llama_pos pos_ref = -1;
        llama_pos pos_chunk32 = -1;
        llama_pos pos_ub16 = -1;

        const llama_tokens draft_ref     = run_draft_simple_prefill_and_draft(model_tgt, model_dft, 256, 256, prompt, id_last, pos_ref);
        const llama_tokens draft_chunk32 = run_draft_simple_prefill_and_draft(model_tgt, model_dft,  32,  32, prompt, id_last, pos_chunk32);
        const llama_tokens draft_ub16    = run_draft_simple_prefill_and_draft(model_tgt, model_dft,  64,  16, prompt, id_last, pos_ub16);

        CHECK(pos_ref == n_tok - 1,     "ref pos_max=%d == %d", (int) pos_ref, n_tok - 1);
        CHECK(pos_chunk32 == n_tok - 1, "chunk32 pos_max=%d == %d", (int) pos_chunk32, n_tok - 1);
        CHECK(pos_ub16 == n_tok - 1,    "ub16 pos_max=%d == %d", (int) pos_ub16, n_tok - 1);
        CHECK(!draft_ref.empty(),       "ref draft non-empty (n_tok=%d)", n_tok);
        CHECK(draft_chunk32 == draft_ref, "chunk32 draft matches unchunked reference (n_tok=%d)", n_tok);
        CHECK(draft_ub16 == draft_ref,    "ub16 draft matches unchunked reference (n_tok=%d)", n_tok);
    }
}

// Each live sequence contributes one row per draft step. Even if the draft
// microbatch fits only a subset, later sequence IDs must get their own turn.
static void test_parallel_draft(llama_model * model_tgt, llama_model * model_dft, bool sparse) {
    constexpr llama_seq_id n_seq = 4;
    std::vector<llama_tokens> reference(n_seq);
    for (uint32_t ub : { 4u, 2u, 3u, 1u }) {
        auto cp = llama_context_default_params();
        cp.n_ctx           = 512;
        cp.n_batch         = 64;
        cp.n_ubatch        = 32;
        cp.n_seq_max       = n_seq;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.kv_unified      = true;
        llama_context_ptr target(llama_init_from_model(model_tgt, cp));
        cp.n_ubatch = ub;
        llama_context_ptr draft(llama_init_from_model(model_dft, cp));
        CHECK(target && draft, "init parallel draft contexts (ub=%u)", ub);
        if (!target || !draft) {
            return;
        }

        common_params_speculative sparams;
        sparams.types              = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
        sparams.draft.mparams.path = "synthetic-draft.gguf";
        sparams.draft.ctx_tgt      = target.get();
        sparams.draft.ctx_dft      = draft.get();
        sparams.draft.n_max        = 3;
        sparams.draft.n_min        = 1;
        sparams.draft.p_min        = 0.0f;
        auto * spec = common_speculative_init(sparams, n_seq);
        CHECK(spec != nullptr, "init parallel draft-simple (ub=%u)", ub);
        if (!spec) {
            return;
        }

        std::vector<llama_tokens> prompts(n_seq), results(n_seq);
        llama_batch batch = llama_batch_init(2, 0, 1);
        for (llama_seq_id s = 0; s < n_seq; ++s) {
            prompts[s] = { 5 + s, 15 + s };
            common_batch_clear(batch);
            common_batch_add(batch, prompts[s][0], 0, { s }, false);
            common_batch_add(batch, prompts[s][1], 1, { s }, true);
            CHECK(llama_decode(target.get(), batch) == 0, "prefill target seq %d", s);
            CHECK(common_speculative_process(spec, batch), "prefill draft seq %d (ub=%u)", s, ub);
            common_speculative_begin(spec, s, prompts[s]);
            common_speculative_get_draft_params(spec, s) = {
                !sparse || s != 1, 1 + s % 3, 2, 35 + s, &prompts[s], &results[s], 0.0f,
            };
        }

        common_speculative_draft(spec);
        for (llama_seq_id s = 0; s < n_seq; ++s) {
            if (sparse && s == 1) {
                CHECK(results[s].empty(), "idle seq %d did not draft (ub=%u)", s, ub);
                continue;
            }
            CHECK((int) results[s].size() == 1 + s % 3, "draft length for seq %d (ub=%u)", s, ub);
            if (ub == n_seq) {
                reference[s] = results[s];
            } else {
                CHECK(results[s] == reference[s], "parallel draft matches reference for seq %d (ub=%u)", s, ub);
            }
        }
        llama_batch_free(batch);
        common_speculative_free(spec);
    }
}

static void test_filtered_mixed_seq_chunking(llama_model * model_tgt, llama_model * model_dft_short, uint32_t n_vocab) {
    // 2 sequences, draft safe_ctx = 256 (from model_dft_short n_ctx_train=256), n_batch_dft = 32.
    // Mixed batch has seq 1 suspended (pos >= 256) and seq 0 active with 80 tokens (> n_batch_dft=32).
    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 1024;
    cp_tgt.n_batch         = 256;
    cp_tgt.n_ubatch        = 256;
    cp_tgt.n_seq_max       = 2;
    cp_tgt.n_threads       = 2;
    cp_tgt.n_threads_batch = 2;

    llama_context_params cp_dft = cp_tgt;
    cp_dft.n_ctx    = 512; // 256 per seq
    cp_dft.n_batch  = 32;
    cp_dft.n_ubatch = 32;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt, cp_tgt));
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft_short, cp_dft));
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr, "init 2-seq target & draft contexts");
    if (!ctx_tgt || !ctx_dft) return;

    common_params_speculative sparams;
    sparams.types              = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    sparams.draft.mparams.path = "synthetic-draft.gguf";
    sparams.draft.ctx_tgt      = ctx_tgt.get();
    sparams.draft.ctx_dft      = ctx_dft.get();
    sparams.draft.n_max        = 4;
    sparams.draft.n_min        = 1;
    sparams.draft.p_min        = 0.0f;

    auto * spec = common_speculative_init(sparams, 2);
    CHECK(spec != nullptr, "init 2-seq draft-simple spec");
    if (!spec) return;

    // Build a single mixed batch of 96 tokens:
    //   - 80 active tokens for seq 0 (pos 0..79, exceeds n_batch_dft=32)
    //   - 16 out-of-range tokens for seq 1 (pos 260..275 >= safe_ctx=256) -> triggers any_suspended=true
    llama_batch mixed = llama_batch_init(96, 0, 1);
    std::vector<llama_token> prompt0(80);
    for (int32_t i = 0; i < 80; ++i) {
        prompt0[(size_t) i] = (llama_token) ((i + 1) % (int32_t) n_vocab);
        common_batch_add(mixed, prompt0[(size_t) i], i, { 0 }, i == 79);
    }
    for (int32_t i = 0; i < 16; ++i) {
        common_batch_add(mixed, (llama_token) ((i + 5) % (int32_t) n_vocab), 260 + i, { 1 }, i == 15);
    }

    CHECK(common_speculative_process(spec, mixed), "filtered mixed batch (80 active + 16 suspended, n_batch=32) succeeds");
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == 79,
          "active seq 0 decoded all 80 tokens across chunks (pos_max=%d)",
          (int) llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0));
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 1) == -1,
          "suspended seq 1 has empty draft KV");

    common_speculative_begin(spec, 0, prompt0);
    llama_tokens draft0;
    llama_tokens draft1;
    common_speculative_get_draft_params(spec, 0) = { true, 4, 80, 3, &prompt0, &draft0, 0.0f };
    common_speculative_get_draft_params(spec, 1) = { true, 4, 276, 3, &prompt0, &draft1, 0.0f };
    common_speculative_draft(spec);
    CHECK(!draft0.empty(), "active seq 0 produces draft tokens after chunked filtered process");
    CHECK(draft1.empty(),  "suspended seq 1 falls back cleanly to empty draft");

    llama_batch_free(mixed);
    common_speculative_free(spec);
}

static void test_batch_get_one_and_helpers(llama_model * model_tgt, llama_model * model_dft, uint32_t n_vocab) {
    CHECK(common_speculative_draft_max_chunk(nullptr) == 0, "max_chunk(nullptr) == 0");

    llama_batch empty_b{};
    empty_b.n_tokens = 0;
    CHECK(common_speculative_decode_batch_chunked(nullptr, empty_b) == 0, "chunked decode of empty batch returns 0");

    llama_token dummy_tok = 1;
    llama_batch one_b = llama_batch_get_one(&dummy_tok, 1);
    CHECK(common_speculative_decode_batch_chunked(nullptr, one_b) != 0, "chunked decode with nullptr ctx fails cleanly");

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 512;
    cp_tgt.n_batch         = 128;
    cp_tgt.n_ubatch        = 128;
    cp_tgt.n_seq_max       = 1;
    cp_tgt.n_threads       = 2;
    cp_tgt.n_threads_batch = 2;

    llama_context_params cp_dft = cp_tgt;
    cp_dft.n_batch  = 32;
    cp_dft.n_ubatch = 24;

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt, cp_tgt));
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft, cp_dft));
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr, "init contexts for batch_get_one test");
    if (!ctx_tgt || !ctx_dft) return;

    CHECK(common_speculative_draft_max_chunk(ctx_dft.get()) == 24,
          "max_chunk respects min(n_batch=32, n_ubatch=24) == 24 (got %d)",
          common_speculative_draft_max_chunk(ctx_dft.get()));

    common_params_speculative sparams;
    sparams.types              = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    sparams.draft.mparams.path = "synthetic-draft.gguf";
    sparams.draft.ctx_tgt      = ctx_tgt.get();
    sparams.draft.ctx_dft      = ctx_dft.get();
    sparams.draft.n_max        = 4;
    sparams.draft.n_min        = 1;
    sparams.draft.p_min        = 0.0f;

    auto * spec = common_speculative_init(sparams, 1);
    CHECK(spec != nullptr, "init draft-simple spec for batch_get_one");
    if (!spec) return;

    // 75 tokens with null pos / n_seq_id / seq_id / logits (llama_batch_get_one) > max_chunk=24.
    std::vector<llama_token> toks(75);
    for (size_t i = 0; i < toks.size(); ++i) {
        toks[i] = (llama_token) ((i * 5 + 1) % n_vocab);
    }
    llama_batch b_one = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    CHECK(common_speculative_process(spec, b_one), "draft-simple process llama_batch_get_one(75) with max_chunk=24");
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == 74,
          "llama_batch_get_one(75) decoded all 75 positions (pos_max=%d)",
          (int) llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0));

    common_speculative_free(spec);
}

static void test_4d_mrope_imrope_repack() {
    CHECK( common_speculative_rope_uses_4d_pos(LLAMA_ROPE_TYPE_MROPE),  "MROPE uses 4D pos");
    CHECK( common_speculative_rope_uses_4d_pos(LLAMA_ROPE_TYPE_IMROPE), "IMROPE uses 4D pos");
    CHECK(!common_speculative_rope_uses_4d_pos(LLAMA_ROPE_TYPE_NONE),   "NONE uses 1D pos");
    CHECK(!common_speculative_rope_uses_4d_pos(LLAMA_ROPE_TYPE_NORM),   "NORM uses 1D pos");
    CHECK(!common_speculative_rope_uses_4d_pos(LLAMA_ROPE_TYPE_NEOX),   "NEOX uses 1D pos");
    CHECK(!common_speculative_rope_uses_4d_pos(LLAMA_ROPE_TYPE_VISION), "VISION uses 1D pos");

    const int32_t total = 100;
    const int32_t max_chunk = 32;
    std::vector<llama_pos> src((size_t) 4 * (size_t) total);
    for (int32_t axis = 0; axis < 4; ++axis) {
        for (int32_t i = 0; i < total; ++i) {
            src[(size_t) axis * (size_t) total + (size_t) i] = axis * 1000 + i;
        }
    }

    std::vector<llama_pos> dst((size_t) 4 * (size_t) max_chunk, -1);
    for (int32_t offset = 0; offset < total; offset += max_chunk) {
        const int32_t n_chunk = std::min(max_chunk, total - offset);
        std::fill(dst.begin(), dst.end(), -1);
        common_speculative_repack_4d_pos_chunk(src.data(), total, offset, n_chunk, dst.data());
        bool ok = true;
        for (int32_t axis = 0; axis < 4; ++axis) {
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos got = dst[(size_t) axis * (size_t) n_chunk + (size_t) i];
                const llama_pos exp = axis * 1000 + offset + i;
                if (got != exp) {
                    ok = false;
                }
            }
        }
        CHECK(ok, "4D pos chunk repack exact for offset=%d, n_chunk=%d", offset, n_chunk);
    }
}

int main() {
    llama_backend_init();

    const uint32_t n_vocab = 64;
    auto gguf_tgt       = build_llama_gguf(/*n_layer=*/1, /*n_embd=*/64, /*n_head=*/2, /*n_head_kv=*/1, /*n_ff=*/64, n_vocab, /*n_ctx_train=*/1024);
    auto gguf_dft       = build_llama_gguf(/*n_layer=*/1, /*n_embd=*/64, /*n_head=*/2, /*n_head_kv=*/1, /*n_ff=*/64, n_vocab, /*n_ctx_train=*/512);
    auto gguf_dft_short = build_llama_gguf(/*n_layer=*/1, /*n_embd=*/64, /*n_head=*/2, /*n_head_kv=*/1, /*n_ff=*/64, n_vocab, /*n_ctx_train=*/256);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();

    size_t seed1 = 101, seed2 = 202, seed3 = 303;
    llama_model_ptr model_tgt(llama_model_init_from_user(gguf_tgt.get(), set_tensor_data_det, &seed1, mp));
    llama_model_ptr model_dft(llama_model_init_from_user(gguf_dft.get(), set_tensor_data_det, &seed2, mp));
    llama_model_ptr model_dft_short(llama_model_init_from_user(gguf_dft_short.get(), set_tensor_data_det, &seed3, mp));
    CHECK(model_tgt != nullptr && model_dft != nullptr && model_dft_short != nullptr, "build synthetic models");

    test_4d_mrope_imrope_repack();

    if (model_tgt && model_dft && model_dft_short) {
        test_unfiltered_chunking_parity(model_tgt.get(), model_dft.get(), n_vocab);
        test_parallel_draft(model_tgt.get(), model_dft.get(), false);
        test_parallel_draft(model_tgt.get(), model_dft.get(), true);
        test_filtered_mixed_seq_chunking(model_tgt.get(), model_dft_short.get(), n_vocab);
        test_batch_get_one_and_helpers(model_tgt.get(), model_dft.get(), n_vocab);
    }

    llama_backend_free();
    std::printf("test-spec-draft-batch-chunking: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
