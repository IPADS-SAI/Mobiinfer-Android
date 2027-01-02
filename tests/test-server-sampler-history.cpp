#include "server-context-impl.h"
#include "common.h"
#include "log.h"
#include "sampling.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;
#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        ++failures; \
    } \
} while (0)

static void count_accept(llama_sampler * sampler, llama_token) {
    ++*static_cast<size_t *>(sampler->ctx);
}

static void count_apply(llama_sampler *, llama_token_data_array *) {}

static llama_sampler_i counter_iface = {
    /* .name              = */ nullptr,
    /* .accept            = */ count_accept,
    /* .apply             = */ count_apply,
    /* .reset             = */ nullptr,
    /* .clone             = */ nullptr,
    /* .free              = */ nullptr,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static void check_history(
        const llama_model * model, llama_context * ctx, common_params_sampling params,
        const llama_tokens & history, size_t expected_accepts) {
    params.seed = 42;
    server_slot slot{};
    slot.id = 0;
    auto task = std::make_unique<server_task>(SERVER_TASK_TYPE_COMPLETION);
    task->params.sampling = params;
    slot.task = std::move(task);
    slot.prompt.tokens = server_tokens(history, true);
    slot.smpl.reset(common_sampler_init(model, params));
    common_sampler_ptr reference(common_sampler_init(model, params));
    CHECK(slot.smpl && reference);
    if (!slot.smpl || !reference) {
        return;
    }

    // Initialization must also discard state from a previous request.
    for (int i = 0; i < 100; ++i) {
        common_sampler_accept(slot.smpl.get(), 1000 + i, true);
    }
    size_t accepts = 0;
    llama_sampler * chain = common_sampler_get(slot.smpl.get());
    llama_sampler_chain_add(chain, llama_sampler_init(&counter_iface, &accepts));
    slot.init_sampler();
    CHECK(accepts == expected_accepts);
    llama_sampler_free(llama_sampler_chain_remove(chain, llama_sampler_chain_n(chain) - 1));

    common_sampler_reset(reference.get());
    for (const auto token : history) {
        if (token != LLAMA_TOKEN_NULL) {
            common_sampler_accept(reference.get(), token, false);
        }
    }
    if (expected_accepts > 0) {
        CHECK(common_sampler_last(slot.smpl.get()) == common_sampler_last(reference.get()));
    }

    common_sampler_ptr actual_sample(common_sampler_clone(slot.smpl.get()));
    common_sampler_ptr expected_sample(common_sampler_clone(reference.get()));

    // Compare against full replay, including the candidate probabilities and
    // repeated acceptance beyond the original penalty window's eviction point.
    for (int step = 0; step < 96; ++step) {
        std::vector<llama_token_data> actual(2048);
        for (size_t i = 0; i < actual.size(); ++i) {
            actual[i] = {static_cast<llama_token>(i), float((i * 7 + step) % 101) / 9.0f, 0.0f};
        }
        auto expected = actual;
        llama_token_data_array a{actual.data(), actual.size(), -1, false};
        llama_token_data_array b{expected.data(), expected.size(), -1, false};
        llama_sampler_apply(chain, &a);
        llama_sampler_apply(common_sampler_get(reference.get()), &b);
        CHECK(a.size == b.size && a.selected == b.selected && a.sorted == b.sorted);
        for (size_t i = 0; i < std::min(a.size, b.size); ++i) {
            CHECK(a.data[i].id == b.data[i].id);
            CHECK(a.data[i].logit == b.data[i].logit);
            CHECK(a.data[i].p == b.data[i].p);
        }
        CHECK(a.selected >= 0 && b.selected >= 0);
        if (a.selected < 0 || b.selected < 0) {
            return;
        }
        common_sampler_accept(slot.smpl.get(), a.data[a.selected].id, true);
        common_sampler_accept(reference.get(), b.data[b.selected].id, true);

        // Exercise common_sampler_sample too: the default top-k fast path
        // maintains its own penalty counts outside the sampler chain.
        float * logits = llama_get_logits_ith(ctx, 0);
        for (int i = 0; i < 2048; ++i) {
            logits[i] = float((i * 7 + step) % 101) / 9.0f + (i >= 3 && i <= 13 ? 3.0f : 0.0f);
        }
        const auto actual_token = common_sampler_sample(actual_sample.get(), ctx, 0);
        const auto expected_token = common_sampler_sample(expected_sample.get(), ctx, 0);
        CHECK(actual_token == expected_token);
        const auto * actual_candidates = common_sampler_get_candidates(actual_sample.get(), false);
        const auto * expected_candidates = common_sampler_get_candidates(expected_sample.get(), false);
        CHECK(actual_candidates->size == expected_candidates->size);
        for (size_t i = 0; i < std::min(actual_candidates->size, expected_candidates->size); ++i) {
            CHECK(actual_candidates->data[i].id == expected_candidates->data[i].id);
            CHECK(actual_candidates->data[i].logit == expected_candidates->data[i].logit);
            CHECK(actual_candidates->data[i].p == expected_candidates->data[i].p);
        }
        common_sampler_accept(actual_sample.get(), actual_token, true);
        common_sampler_accept(expected_sample.get(), expected_token, true);
    }
}

// Build a minimal valid in-memory GGUF llama model for end-to-end common_sampler_sample testing.
static std::unique_ptr<gguf_context, decltype(&gguf_free)> build_tiny_llama_gguf(uint32_t n_vocab) {
    gguf_context * g = gguf_init_empty();
    const uint32_t n_embd = 32;
    const uint32_t n_ff   = 64;
    const uint32_t n_head = 2;

    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "general.name", "tiny-sampling-test");
    gguf_set_val_u32(g, "llama.context_length", 4096);
    gguf_set_val_u32(g, "llama.embedding_length", n_embd);
    gguf_set_val_u32(g, "llama.block_count", 1);
    gguf_set_val_u32(g, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(g, "llama.attention.head_count", n_head);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", n_head);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "llama.rope.dimension_count", n_embd / n_head);

    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);

    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    ttypes[0] = 2; ttypes[1] = 3; ttypes[2] = 3;
    gguf_set_arr_str (g, "tokenizer.ggml.tokens",     tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   ttypes.data(), n_vocab);

    ggml_init_params gp = { ggml_tensor_overhead() * 32u, nullptr, true };
    ggml_context * tc = ggml_init(gp);
    auto add_1d = [&](const char * name, int64_t n0) {
        ggml_tensor * t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, n0);
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    auto add_2d = [&](const char * name, int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    add_2d("token_embd.weight",          n_embd, n_vocab);
    add_1d("output_norm.weight",         n_embd);
    add_2d("output.weight",              n_embd, n_vocab);
    add_1d("blk.0.attn_norm.weight",     n_embd);
    add_2d("blk.0.attn_q.weight",        n_embd, n_embd);
    add_2d("blk.0.attn_k.weight",        n_embd, n_embd);
    add_2d("blk.0.attn_v.weight",        n_embd, n_embd);
    add_2d("blk.0.attn_output.weight",   n_embd, n_embd);
    add_1d("blk.0.ffn_norm.weight",      n_embd);
    add_2d("blk.0.ffn_gate.weight",      n_embd, n_ff);
    add_2d("blk.0.ffn_up.weight",        n_embd, n_ff);
    add_2d("blk.0.ffn_down.weight",      n_ff,   n_embd);
    ggml_free(tc);

    return { g, gguf_free };
}

static void fill_det_weights(ggml_tensor * cur, void * ud) {
    (void) ud;
    const char * name = cur->name;
    const size_t n = ggml_nelements(cur);
    std::vector<float> buf(n);
    const bool is_norm = std::strstr(name, "norm") != nullptr;
    uint32_t h = 2166136261u;
    for (const char * p = name; *p; ++p) h = (h ^ (uint8_t) *p) * 16777619u;
    for (size_t i = 0; i < n; ++i) {
        h = h * 1664525u + 1013904223u;
        const float u = ((float) (h >> 8) / 16777216.0f) * 2.0f - 1.0f;
        buf[i] = is_norm ? 1.0f : (u * 0.25f);
    }
    ggml_backend_tensor_set(cur, buf.data(), 0, n * sizeof(float));
}

static llama_model_ptr load_tiny_cpu_model(gguf_context * gguf, llama_model_set_tensor_data_t fill) {
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs;
    mp.progress_callback = [](float, void *) { return true; };
    return llama_model_ptr(llama_model_init_from_user(gguf, fill, nullptr, mp));
}

int main() {
    common_log_set_verbosity_thold(-1);
    ggml_backend_load_all();
    llama_backend_init();
    auto gguf = build_tiny_llama_gguf(2048);
    auto model = load_tiny_cpu_model(gguf.get(), fill_det_weights);
    if (!model) {
        return 1;
    }

    auto context_params = llama_context_default_params();
    context_params.n_ctx = 128;
    context_params.n_batch = 1;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), context_params));
    if (!ctx) {
        return 1;
    }
    llama_token token = 1;
    if (llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) != 0) {
        return 1;
    }

    common_params_sampling params;
    params.temp = 0.6f;
    params.penalty_repeat = 1.1f;
    for (const int length : {0, 1, 31, 32, 63, 64, 65, 4096}) {
        llama_tokens history(length);
        for (int i = 0; i < length; ++i) {
            history[i] = 3 + i % 11;
        }
        check_history(model.get(), ctx.get(), params, history, std::min(length, 64));
    }
    check_history(model.get(), ctx.get(), params, llama_tokens(128, LLAMA_TOKEN_NULL), 0);

    llama_tokens history(4096);
    for (size_t i = 0; i < history.size(); ++i) {
        history[i] = 3 + i % 11;
    }
    // Media positions do not count against the required text-token history.
    for (size_t i = 4000; i < history.size(); i += 2) {
        history[i] = LLAMA_TOKEN_NULL;
    }
    const size_t n_text = std::count_if(history.begin(), history.end(), [](llama_token t) {
        return t != LLAMA_TOKEN_NULL;
    });
    check_history(model.get(), ctx.get(), params, history, 64);
    params.penalty_freq = 0.2f;
    params.penalty_present = 0.3f;
    params.penalty_last_n = 256;
    check_history(model.get(), ctx.get(), params, history, 256);
    params.n_prev = 512;
    check_history(model.get(), ctx.get(), params, history, 512);
    params.penalty_last_n = 8192;
    check_history(model.get(), ctx.get(), params, history, n_text);
    params.n_prev = 0;
    params.penalty_last_n = 0;
    check_history(model.get(), ctx.get(), params, history, 32);
    params.penalty_last_n = -1;
    check_history(model.get(), ctx.get(), params, history, n_text);
    params.penalty_last_n = 64;
    params.dry_multiplier = 0.7f;
    params.dry_sequence_breakers.clear();
    params.dry_penalty_last_n = 256;
    check_history(model.get(), ctx.get(), params, history, n_text);
    params.dry_penalty_last_n = -1;
    check_history(model.get(), ctx.get(), params, history, n_text);
    params = common_params_sampling{};
    check_history(model.get(), ctx.get(), params, history, 64);
    params.temp = 0.0f;
    params.top_k = 1;
    params.top_p = 1.0f;
    check_history(model.get(), ctx.get(), params, history, 64);
    params = common_params_sampling{};
    params.samplers = {COMMON_SAMPLER_TYPE_ADAPTIVE_P};
    params.adaptive_target = 0.1f;
    check_history(model.get(), ctx.get(), params, history, 64);

    std::printf("server sampler history: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
