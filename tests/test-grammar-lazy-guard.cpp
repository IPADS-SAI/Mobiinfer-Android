// Deterministic unit & ASan/UBSan regression tests for:
//   1. [P1-3] Lazy GBNF trigger latch vs reasoning-budget `<think>` literals:
//      - `<tool_call>` inside an active `<think>...</think>` block before grammar
//        triggers remains suppressed.
//      - Once lazy GBNF has triggered, literal `<think>` tokens (single-token or
//        multi-token, with unlimited or zero/finite reasoning budget) inside tool
//        arguments NEVER disable GBNF enforcement or force `</think>` mid-tool-call.
//   2. [P2-1b] Bounded `trigger_buffer` sliding window for literal/token triggers:
//      - Escaped-literal (`WORD`) lazy triggers bound `trigger_buffer` and
//        `trigger_buffer_positions` to O(1) memory/CPU across long non-tool replies
//        and replay straddling multi-token triggers byte-identically.
//      - Token-only lazy triggers allocate zero `trigger_buffer` bytes.
//      - General regex (`PATTERN` / `PATTERN_FULL`) triggers with `^` anchors or
//        capturing groups retain full-prefix semantics without false mid-stream `^` matches.

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "sampling.h"

#include "../src/llama-arch.h"
#include "../src/llama-grammar.h"
#include "../src/llama-model-saver.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char * expr, const char * msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s (%s)\n", line, expr, msg ? msg : "");
        std::fflush(stderr);
    }
}

#define CHECK(cond, msg) check_cond((cond), #cond, (msg), __LINE__)

enum SyntheticTok : llama_token {
    TOK_UNK            = 0,
    TOK_BOS            = 1,
    TOK_EOS            = 2,
    TOK_THINK_OPEN     = 3,
    TOK_THINK_CLOSE    = 4,
    TOK_NL             = 5,
    TOK_LT             = 6,
    TOK_THINK_WORD     = 7,
    TOK_GT             = 8,
    TOK_TOOL_OPEN      = 9,
    TOK_TOOL_CLOSE     = 10,
    TOK_FN_WEB_OPEN    = 11,
    TOK_FN_CLOSE       = 12,
    TOK_PARAM_Q_OPEN   = 13,
    TOK_PARAM_CLOSE    = 14,
    TOK_ECHO_SP        = 15,
    TOK_HELLO          = 16,
    TOK_MALFORMED      = 17,
    TOK_PART_FUNC      = 18, // "<func"
    TOK_PART_TION      = 19, // "tion"
    TOK_PART_NAME_EQ   = 20, // " name=\""
    TOK_PART_SHELL_GT  = 21, // "shell\">"
    TOK_MPARAM_OPEN    = 22, // "<param name=\"cmd\">"
    TOK_LS             = 23, // "ls"
    TOK_MPARAM_CLOSE   = 24, // "</param>"
    TOK_PROSE          = 25, // "prose word "
    TOK_ASSISTANT      = 26, // "assistant"
    TOK_TO_TOOL        = 27, // " to=tool"
    TOK_STRADDLE_FUNC  = 28, // "xxx<func"
    TOK_VOCAB_COUNT    = 64,
};

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::mt19937 gen(static_cast<uint32_t>(*static_cast<const size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 0.05f);
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    }
}

struct SyntheticFixture {
    llama_model_ptr   model;
    llama_context_ptr ctx;
    const llama_vocab * vocab = nullptr;

    bool init() {
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(64));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(32));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(1));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(64));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);

        ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(TOK_VOCAB_COUNT));
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
        ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(TOK_BOS));
        ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(TOK_EOS));
        ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(TOK_UNK));

        std::vector<std::string>  tok_strs(TOK_VOCAB_COUNT);
        std::vector<const char *> tok_ptrs(TOK_VOCAB_COUNT);
        std::vector<float>        tok_scores(TOK_VOCAB_COUNT, 0.0f);
        std::vector<int32_t>      tok_types(TOK_VOCAB_COUNT, 1); // NORMAL

        tok_strs[TOK_UNK]          = "<unk>";               tok_types[TOK_UNK] = 2;
        tok_strs[TOK_BOS]          = "<s>";                 tok_types[TOK_BOS] = 3;
        tok_strs[TOK_EOS]          = "</s>";                tok_types[TOK_EOS] = 3;
        tok_strs[TOK_THINK_OPEN]   = "<think>";
        tok_strs[TOK_THINK_CLOSE]  = "</think>";
        tok_strs[TOK_NL]           = "\n";
        tok_strs[TOK_LT]           = "<";
        tok_strs[TOK_THINK_WORD]   = "think";
        tok_strs[TOK_GT]           = ">";
        tok_strs[TOK_TOOL_OPEN]    = "<tool_call>";
        tok_strs[TOK_TOOL_CLOSE]   = "</tool_call>";
        tok_strs[TOK_FN_WEB_OPEN]  = "<function=web_search>";
        tok_strs[TOK_FN_CLOSE]     = "</function>";
        tok_strs[TOK_PARAM_Q_OPEN] = "<parameter=query>";
        tok_strs[TOK_PARAM_CLOSE]  = "</parameter>";
        tok_strs[TOK_ECHO_SP]      = "echo ";
        tok_strs[TOK_HELLO]        = "hello";
        tok_strs[TOK_MALFORMED]    = "MALFORMED_SYNTAX}}}";
        tok_strs[TOK_PART_FUNC]    = "<func";
        tok_strs[TOK_PART_TION]    = "tion";
        tok_strs[TOK_PART_NAME_EQ] = " name=\"";
        tok_strs[TOK_PART_SHELL_GT]= "shell\">";
        tok_strs[TOK_MPARAM_OPEN]  = "<param name=\"cmd\">";
        tok_strs[TOK_LS]           = "ls";
        tok_strs[TOK_MPARAM_CLOSE] = "</param>";
        tok_strs[TOK_PROSE]        = "prose word ";
        tok_strs[TOK_ASSISTANT]    = "assistant";
        tok_strs[TOK_TO_TOOL]      = " to=tool";
        tok_strs[TOK_STRADDLE_FUNC]= "xxx<func";

        for (int t = 29; t < TOK_VOCAB_COUNT; ++t) {
            tok_strs[static_cast<size_t>(t)] = " filler_" + std::to_string(t);
        }
        for (size_t i = 0; i < TOK_VOCAB_COUNT; ++i) {
            tok_ptrs[i] = tok_strs[i].c_str();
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

        size_t seed = 42;
        model.reset(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mparams));
        if (!model) {
            return false;
        }
        vocab = llama_model_get_vocab(model.get());

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx   = 32;
        cparams.n_batch = 8;
        ctx.reset(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            return false;
        }

        llama_token bos = TOK_BOS;
        if (llama_decode(ctx.get(), llama_batch_get_one(&bos, 1)) != 0) {
            return false;
        }
        return llama_get_logits_ith(ctx.get(), 0) != nullptr;
    }

    llama_token sample_ranked(
            common_sampler * gsmpl,
            const std::vector<llama_token> & ranked_tokens,
            bool grammar_first) {
        float * logits = llama_get_logits_ith(ctx.get(), 0);
        for (int i = 0; i < TOK_VOCAB_COUNT; ++i) {
            logits[i] = -100.0f;
        }
        for (size_t r = 0; r < ranked_tokens.size(); ++r) {
            logits[ranked_tokens[r]] = 100.0f - static_cast<float>(r) * 10.0f;
        }
        return common_sampler_sample(gsmpl, ctx.get(), 0, grammar_first);
    }
};

void test_sampler_grammar_is_triggered_lifecycle(const SyntheticFixture & fx) {
    CHECK(!llama_sampler_grammar_is_triggered(nullptr), "nullptr sampler must report false");

    llama_sampler * greedy = llama_sampler_init_greedy();
    CHECK(!llama_sampler_grammar_is_triggered(greedy), "non-grammar sampler must report false");
    llama_sampler_free(greedy);

    const char * gbnf = "root ::= \"<tool_call>\" \"</tool_call>\"";
    llama_sampler * eager = llama_sampler_init_grammar(fx.vocab, gbnf, "root");
    CHECK(llama_sampler_grammar_is_triggered(eager), "eager grammar must be triggered immediately");
    llama_sampler_reset(eager);
    CHECK(llama_sampler_grammar_is_triggered(eager), "eager grammar must stay triggered after reset");
    llama_sampler_free(eager);

    const std::string escaped = regex_escape("<tool_call>");
    const char * patterns[1] = { escaped.c_str() };
    llama_sampler * lazy = llama_sampler_init_grammar_lazy_patterns(fx.vocab, gbnf, "root", patterns, 1, nullptr, 0);
    CHECK(!llama_sampler_grammar_is_triggered(lazy), "lazy grammar must start untriggered");

    llama_sampler_accept(lazy, TOK_PROSE);
    CHECK(!llama_sampler_grammar_is_triggered(lazy), "lazy grammar must stay untriggered on prose");

    llama_sampler * cloned_untriggered = llama_sampler_clone(lazy);
    CHECK(!llama_sampler_grammar_is_triggered(cloned_untriggered), "cloned untriggered lazy grammar must stay untriggered");
    llama_sampler_free(cloned_untriggered);

    llama_sampler_accept(lazy, TOK_TOOL_OPEN);
    CHECK(llama_sampler_grammar_is_triggered(lazy), "lazy grammar must report triggered after matching trigger");

    llama_sampler * cloned_triggered = llama_sampler_clone(lazy);
    CHECK(llama_sampler_grammar_is_triggered(cloned_triggered), "cloned triggered lazy grammar must stay triggered");
    llama_sampler_free(cloned_triggered);

    llama_sampler_reset(lazy);
    CHECK(!llama_sampler_grammar_is_triggered(lazy), "reset lazy grammar must return to awaiting_trigger");
    llama_sampler_free(lazy);
}

void test_p1_3_single_token_think_inside_triggered_lazy_tool_call(SyntheticFixture & fx) {
    const char * tool_gbnf =
        "root ::= \"<tool_call>\" \"<function=web_search>\" \"<parameter=query>\" query-val \"</parameter>\" \"</function>\" \"</tool_call>\"\n"
        "query-val ::= (\"echo \" | \"<think>\" | \"<\" | \"think\" | \">\" | \"hello\")+\n";

    common_params_sampling sparams;
    sparams.temp    = 0.0f;
    sparams.top_k   = 1;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sparams.grammar = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, tool_gbnf };
    sparams.grammar_lazy = true;
    sparams.grammar_triggers = {
        { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "<tool_call>" },
    };
    sparams.reasoning_budget_tokens = -1; // unlimited budget, active solely for lazy-grammar thinking suppression
    sparams.reasoning_budget_start  = { TOK_THINK_OPEN };
    sparams.reasoning_budget_end    = { TOK_THINK_CLOSE };
    sparams.reasoning_budget_forced = { TOK_NL, TOK_THINK_CLOSE, TOK_NL };

    common_sampler_ptr gsmpl(common_sampler_init(fx.model.get(), sparams));
    CHECK(gsmpl != nullptr, "common_sampler_init succeeded");

    // 1. Inside an initial `<think>...</think>` block, mentioning `<tool_call>` must NOT trigger GBNF.
    common_sampler_accept(gsmpl.get(), TOK_THINK_OPEN, /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_TOOL_OPEN,  /*is_generated=*/true);
    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_HELLO }, /*grammar_first=*/false) == TOK_MALFORMED,
          "<tool_call> inside <think>...</think> must not prematurely trigger lazy grammar");
    common_sampler_accept(gsmpl.get(), TOK_THINK_CLOSE, /*is_generated=*/true);

    // 2. Outside `<think>`, emit `<tool_call><function=web_search><parameter=query>echo ` to trigger lazy GBNF.
    common_sampler_accept(gsmpl.get(), TOK_TOOL_OPEN,    /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_FN_WEB_OPEN,  /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_PARAM_Q_OPEN, /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_ECHO_SP,      /*is_generated=*/true);

    // 3. Emit literal `<think>` INSIDE the tool argument!
    common_sampler_accept(gsmpl.get(), TOK_THINK_OPEN, /*is_generated=*/true);

    // GBNF must remain active on both rejection-sampling (`grammar_first=false`) and `grammar_first=true` paths:
    // `TOK_MALFORMED` has higher logit (100.0) than `TOK_HELLO` (90.0), so only active GBNF rejects `TOK_MALFORMED`.
    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_HELLO }, /*grammar_first=*/false) == TOK_HELLO,
          "rejection-sampling path must keep GBNF active after literal <think> inside tool args");
    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_HELLO }, /*grammar_first=*/true) == TOK_HELLO,
          "grammar_first path must keep GBNF active after literal <think> inside tool args");
    common_sampler_accept(gsmpl.get(), TOK_HELLO, /*is_generated=*/true);

    // 4. Verify valid closing tags remain accepted while malformed tokens are rejected all the way to EOS.
    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_TOOL_CLOSE, TOK_PARAM_CLOSE }, false) == TOK_PARAM_CLOSE,
          "must require </parameter> next, rejecting premature </tool_call> and malformed tokens");
    common_sampler_accept(gsmpl.get(), TOK_PARAM_CLOSE, /*is_generated=*/true);

    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_TOOL_CLOSE, TOK_FN_CLOSE }, false) == TOK_FN_CLOSE,
          "must require </function> next");
    common_sampler_accept(gsmpl.get(), TOK_FN_CLOSE, /*is_generated=*/true);

    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_EOS, TOK_TOOL_CLOSE }, false) == TOK_TOOL_CLOSE,
          "must require </tool_call> before EOS");
    common_sampler_accept(gsmpl.get(), TOK_TOOL_CLOSE, /*is_generated=*/true);

    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_HELLO, TOK_EOS }, false) == TOK_EOS,
          "must allow EOS once tool call closes");
}

void test_p1_3_multi_token_think_and_zero_budget_inside_triggered_tool_call(SyntheticFixture & fx) {
    const char * tool_gbnf =
        "root ::= \"<tool_call>\" \"<function=web_search>\" \"<parameter=query>\" query-val \"</parameter>\" \"</function>\" \"</tool_call>\"\n"
        "query-val ::= (\"echo \" | \"<think>\" | \"<\" | \"think\" | \">\" | \"hello\")+\n";

    common_params_sampling sparams;
    sparams.temp    = 0.0f;
    sparams.top_k   = 1;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sparams.grammar = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, tool_gbnf };
    sparams.grammar_lazy = true;
    sparams.grammar_triggers = {
        { COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "<tool_call>", TOK_TOOL_OPEN },
    };
    // budget == 0 (`--reasoning off`): if rbudget falsely re-armed on `<`+`think`+`>` inside tool args,
    // it would immediately enter REASONING_BUDGET_FORCING and force `\n</think>\n`, colliding with GBNF!
    sparams.reasoning_budget_tokens = 0;
    sparams.reasoning_budget_start  = { TOK_LT, TOK_THINK_WORD, TOK_GT };
    sparams.reasoning_budget_end    = { TOK_THINK_CLOSE };
    sparams.reasoning_budget_forced = { TOK_NL, TOK_THINK_CLOSE, TOK_NL };

    common_sampler_ptr gsmpl(common_sampler_init(fx.model.get(), sparams));
    CHECK(gsmpl != nullptr, "common_sampler_init with budget=0 succeeded");

    common_sampler_accept(gsmpl.get(), TOK_TOOL_OPEN,    /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_FN_WEB_OPEN,  /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_PARAM_Q_OPEN, /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_ECHO_SP,      /*is_generated=*/true);

    // Multi-token `<` + `think` + `>` inside tool argument:
    common_sampler_accept(gsmpl.get(), TOK_LT,         /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_THINK_WORD, /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_GT,         /*is_generated=*/true);

    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_NL, TOK_THINK_CLOSE, TOK_HELLO }, false) == TOK_HELLO,
          "budget=0 rbudget must not force \\n or </think> inside triggered tool arguments");
    common_sampler_accept(gsmpl.get(), TOK_HELLO,       /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_PARAM_CLOSE, /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_FN_CLOSE,    /*is_generated=*/true);
    common_sampler_accept(gsmpl.get(), TOK_TOOL_CLOSE,  /*is_generated=*/true);

    CHECK(fx.sample_ranked(gsmpl.get(), { TOK_MALFORMED, TOK_EOS }, true) == TOK_EOS,
          "tool call completes cleanly to EOS");
}

void test_p2_1b_bounded_trigger_buffer_and_straddling_replay(const SyntheticFixture & fx) {
    // MiniCPM5-style multi-token WORD trigger `<function name="` (16 bytes -> keep_tail = 15, trim_cap = 271).
    const char * minicpm_gbnf =
        "root ::= \"<function name=\\\"\" \"shell\\\">\" \"<param name=\\\"cmd\\\">\" \"ls\" \"</param>\" \"</function>\"\n";
    const std::string escaped_trigger = regex_escape("<function name=\"");
    const char * patterns[1] = { escaped_trigger.c_str() };

    llama_grammar * g = llama_grammar_init_impl(fx.vocab, minicpm_gbnf, "root", /*lazy=*/true, patterns, 1, nullptr, 0);
    CHECK(g != nullptr, "lazy grammar init succeeded");
    CHECK(g->trigger_buffer_bounded, "escaped WORD trigger must enable trigger_buffer_bounded");
    CHECK(g->trigger_buffer_keep_tail == 15, "keep_tail must equal trigger_len - 1 (15)");

    size_t max_seen_buf = 0;
    size_t max_seen_pos = 0;
    for (int i = 0; i < 4000; ++i) {
        // Interleave partial false prefixes (`<func`) with prose to verify false prefixes never corrupt trimming.
        const llama_token tok = (i % 37 == 0) ? TOK_PART_FUNC : TOK_PROSE;
        llama_grammar_accept_impl(*g, tok);
        max_seen_buf = std::max(max_seen_buf, g->trigger_buffer.size());
        max_seen_pos = std::max(max_seen_pos, g->trigger_buffer_positions.size());
    }

    CHECK(g->awaiting_trigger, "must still await trigger after 4000 non-tool tokens (~44 KB)");
    CHECK(max_seen_buf <= 320, "trigger_buffer must stay bounded (<= 320 B) across 44 KB reply");
    CHECK(max_seen_pos <= 320, "trigger_buffer_positions must stay bounded across 44 KB reply");

    // Advance right up to the trim threshold (`trim_cap = 15 + 256 = 271`) so `TOK_STRADDLE_FUNC` ("xxx<func", 8 B)
    // pushes `trigger_buffer.size()` past 271 and trims mid-token (dropping `"xxx"` while preserving `"<func"`!).
    while (g->trigger_buffer.size() + 11 <= 271) {
        llama_grammar_accept_impl(*g, TOK_PROSE); // 11 bytes
    }
    while (g->trigger_buffer.size() + 8 <= 271) {
        llama_grammar_accept_impl(*g, TOK_GT); // 1 byte
    }
    llama_grammar_accept_impl(*g, TOK_STRADDLE_FUNC); // "xxx<func" -> crosses 271 and triggers sliding-window trim!
    CHECK(g->awaiting_trigger, "still awaiting full `<function name=\"` after straddling `<func` prefix");
    CHECK(g->trigger_buffer.size() == 15, "post-trim buffer retains exact 15-byte suffix ending in `<func`");

    // Complete the multi-token trigger across the trim boundary: `"tion"` + `" name=\""`
    llama_grammar_accept_impl(*g, TOK_PART_TION);
    CHECK(g->awaiting_trigger, "still awaiting trigger after `<function`");
    llama_grammar_accept_impl(*g, TOK_PART_NAME_EQ);
    CHECK(!g->awaiting_trigger, "multi-token trigger straddling trim boundary must trigger lazy grammar");
    CHECK(!g->stacks.empty(), "replayed partial token `<func` + `tion` + ` name=\"` must leave valid grammar stacks");

    // Verify grammar rejects malformed syntax and accepts exact remaining MiniCPM5 XML call:
    {
        std::vector<llama_token_data> cands = {
            { TOK_MALFORMED,     10.0f, 0.0f },
            { TOK_PART_SHELL_GT,  5.0f, 0.0f },
        };
        llama_token_data_array arr = { cands.data(), cands.size(), -1, false };
        llama_grammar_apply_impl(*g, &arr);
        CHECK(!std::isfinite(cands[0].logit), "malformed token must be rejected after straddling trigger");
        CHECK( std::isfinite(cands[1].logit), "valid `shell\">` continuation must be allowed");
    }

    llama_grammar_accept_impl(*g, TOK_PART_SHELL_GT);
    llama_grammar_accept_impl(*g, TOK_MPARAM_OPEN);
    llama_grammar_accept_impl(*g, TOK_LS);
    llama_grammar_accept_impl(*g, TOK_MPARAM_CLOSE);
    llama_grammar_accept_impl(*g, TOK_FN_CLOSE);

    bool has_complete_stack = false;
    for (const auto & st : g->stacks) {
        if (st.empty()) {
            has_complete_stack = true;
            break;
        }
    }
    CHECK(has_complete_stack, "completed MiniCPM5 tool call must reach empty accepting stack");

    llama_grammar_free_impl(g);
}

void test_p2_1b_token_only_trigger_zero_buffer_growth(const SyntheticFixture & fx) {
    const char * gbnf = "root ::= \"<tool_call>\" \"</tool_call>\"";
    const llama_token trig_tok = TOK_TOOL_OPEN;
    llama_grammar * g = llama_grammar_init_impl(fx.vocab, gbnf, "root", /*lazy=*/true, nullptr, 0, &trig_tok, 1);
    CHECK(g != nullptr, "token-only lazy grammar init succeeded");

    for (int i = 0; i < 2000; ++i) {
        llama_grammar_accept_impl(*g, TOK_PROSE);
    }
    CHECK(g->awaiting_trigger, "still awaiting token trigger");
    CHECK(g->trigger_buffer.empty(), "token-only lazy grammar must allocate 0 trigger_buffer bytes");
    CHECK(g->trigger_buffer_positions.empty(), "token-only lazy grammar must allocate 0 position entries");

    llama_grammar_accept_impl(*g, TOK_TOOL_OPEN);
    CHECK(!g->awaiting_trigger, "token trigger activates grammar");
    llama_grammar_accept_impl(*g, TOK_TOOL_CLOSE);

    bool done = false;
    for (const auto & st : g->stacks) {
        if (st.empty()) {
            done = true;
            break;
        }
    }
    CHECK(done, "token-triggered grammar completes cleanly");
    llama_grammar_free_impl(g);
}

void test_p2_1b_regex_anchor_and_capture_group_unbounded_semantics(const SyntheticFixture & fx) {
    const char * gbnf = "root ::= \" to=tool\"";
    const char * patterns[1] = { "^assistant( to=tool)" };

    // 1. Mid-stream `"assistant to=tool"` after >5 KB of prose must NOT match `^`-anchored pattern.
    {
        llama_grammar * g = llama_grammar_init_impl(fx.vocab, gbnf, "root", /*lazy=*/true, patterns, 1, nullptr, 0);
        CHECK(g != nullptr && !g->trigger_buffer_bounded, "anchored/grouped regex must keep unbounded full buffer");
        for (int i = 0; i < 600; ++i) {
            llama_grammar_accept_impl(*g, TOK_PROSE);
        }
        llama_grammar_accept_impl(*g, TOK_ASSISTANT);
        llama_grammar_accept_impl(*g, TOK_TO_TOOL);
        CHECK(g->awaiting_trigger, "`^`-anchored pattern must never falsely match mid-stream after >5 KB");
        llama_grammar_free_impl(g);
    }

    // 2. Prefix `"assistant to=tool"` at byte 0 MUST match `^assistant( to=tool)` and replay from capture group 1.
    {
        llama_grammar * g = llama_grammar_init_impl(fx.vocab, gbnf, "root", /*lazy=*/true, patterns, 1, nullptr, 0);
        llama_grammar_accept_impl(*g, TOK_ASSISTANT);
        CHECK(g->awaiting_trigger, "still awaiting full anchored pattern");
        llama_grammar_accept_impl(*g, TOK_TO_TOOL);
        CHECK(!g->awaiting_trigger, "anchored pattern matches at byte 0");
        bool done = false;
        for (const auto & st : g->stacks) {
            if (st.empty()) {
                done = true;
                break;
            }
        }
        CHECK(done, "capture group 1 (` to=tool`) replayed cleanly to accepting stack");
        llama_grammar_free_impl(g);
    }
}

} // namespace

// A grammar that fails to parse must be reported, never dropped: before the fix
// common_sampler_init() returned a sampler without any grammar, so a request with a
// broken response_format / tool grammar silently produced unconstrained output.
static void test_invalid_grammar_is_an_error(SyntheticFixture & fx) {
    for (const bool lazy : {false, true}) {
        common_params_sampling sparams;
        sparams.temp     = 0.0f;
        sparams.top_k    = 1;
        sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
        sparams.grammar  = { COMMON_GRAMMAR_TYPE_USER, "root ::= [\xE5" }; // unterminated character class
        sparams.grammar_lazy = lazy;
        if (lazy) {
            sparams.grammar_triggers = { { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "<tool_call>" } };
        }
        bool threw = false;
        common_sampler * smpl = nullptr;
        try {
            smpl = common_sampler_init(fx.model.get(), sparams);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw && smpl == nullptr, lazy ? "invalid lazy grammar must be an error, not unconstrained sampling"
                                              : "invalid grammar must be an error, not unconstrained sampling");
        if (smpl) {
            common_sampler_free(smpl);
        }
    }
}

int main() {
    llama_backend_init();

    {
        SyntheticFixture fx;
        CHECK(fx.init(), "synthetic CPU Llama fixture initialized");
        if (g_fail == 0) {
            test_sampler_grammar_is_triggered_lifecycle(fx);
            test_p1_3_single_token_think_inside_triggered_lazy_tool_call(fx);
            test_p1_3_multi_token_think_and_zero_budget_inside_triggered_tool_call(fx);
            test_p2_1b_bounded_trigger_buffer_and_straddling_replay(fx);
            test_p2_1b_token_only_trigger_zero_buffer_growth(fx);
            test_p2_1b_regex_anchor_and_capture_group_unbounded_semantics(fx);
            test_invalid_grammar_is_an_error(fx);
        }
    }

    llama_backend_free();

    std::printf("test-grammar-lazy-guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
