#include "omni.h"
#include "token2wav/token2wav.h"

#include <cstdio>
#include <cstring>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (false)

static constexpr int in_dim = 64;
static constexpr int out_dim = 32;
static constexpr int vocab = 8;
static constexpr int max_tokens = 5;

static ggml_tensor * make_parameter(ggml_context * ctx, int rows, int cols) {
    return cols == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows)
                     : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, cols);
}

struct projector_fixture {
    ggml_backend_ptr backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    ggml_context_ptr ctx{ggml_init({8 * ggml_tensor_overhead(), nullptr, true})};
    ggml_backend_buffer_ptr buffer;
    projector_model model;

    bool init(int seed) {
        if (!backend || !ctx) {
            return false;
        }

        model.hparams.in_dim = in_dim;
        model.hparams.out_dim = out_dim;
        model.ctx_w = ctx.get();
        model.backend = backend.get();
        model.layer.linear1_weight = make_parameter(ctx.get(), in_dim, out_dim);
        model.layer.linear1_bias   = make_parameter(ctx.get(), out_dim, 1);
        model.layer.linear2_weight = make_parameter(ctx.get(), out_dim, out_dim);
        model.layer.linear2_bias   = make_parameter(ctx.get(), out_dim, 1);
        // Same shape and allocation, distinct tensor identity and values.
        alternate_bias = make_parameter(ctx.get(), out_dim, 1);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        if (!buffer) {
            return false;
        }
        model.buf_w = buffer.get();
        model.initialized = true;

        for (auto * tensor : {model.layer.linear1_weight, model.layer.linear1_bias,
                              model.layer.linear2_weight, model.layer.linear2_bias, alternate_bias}) {
            std::vector<float> values(ggml_nelements(tensor));
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = (int((i * 7 + seed) % 19) - 9) * 0.017f;
            }
            ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
            seed += 3;
        }
        return true;
    }

    ggml_tensor * alternate_bias = nullptr;
};

// Reproduce the original per-call graph and run on the CPU backend with its
// default compute configuration, including its disposable threadpool.
static std::vector<float> uncached(ggml_backend_t backend, const omni_context & omni,
                                   const llama_token * tokens, const float * hidden_data, int n_tokens) {
    const auto & model = omni.projector;
    ggml_context_ptr ctx{ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true})};
    auto * gf = ggml_new_graph(ctx.get());
    auto * embeds = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, out_dim, n_tokens);
    auto * hidden = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, in_dim, n_tokens);
    auto * eps = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    ggml_set_input(embeds);
    ggml_set_input(hidden);
    ggml_set_input(eps);

    auto * projected = ggml_mul_mat(ctx.get(), model.layer.linear1_weight, hidden);
    projected = ggml_add(ctx.get(), projected, model.layer.linear1_bias);
    projected = ggml_relu(ctx.get(), projected);
    projected = ggml_mul_mat(ctx.get(), model.layer.linear2_weight, projected);
    projected = ggml_add(ctx.get(), projected, model.layer.linear2_bias);
    auto * sum = ggml_sum_rows(ctx.get(), ggml_sqr(ctx.get(), projected));
    auto * eps_2d = ggml_reshape_2d(ctx.get(), eps, 1, 1);
    auto * denom = ggml_sqrt(ctx.get(), ggml_add(ctx.get(), sum, ggml_repeat(ctx.get(), eps_2d, sum)));
    auto * normalized = ggml_cont(ctx.get(), ggml_div(ctx.get(), projected, ggml_repeat(ctx.get(), denom, projected)));
    auto * output = ggml_cont(ctx.get(), ggml_add(ctx.get(), embeds, normalized));
    ggml_set_output(output);
    ggml_build_forward_expand(gf, output);

    ggml_gallocr_ptr alloc{ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))};
    if (!ggml_gallocr_alloc_graph(alloc.get(), gf)) {
        return {};
    }
    for (int i = 0; i < n_tokens; ++i) {
        ggml_backend_tensor_set(embeds, omni.emb_text_weight + tokens[i] * out_dim,
                                i * out_dim * sizeof(float), out_dim * sizeof(float));
    }
    const float epsilon = 1e-8f;
    ggml_backend_tensor_set(hidden, hidden_data, 0, ggml_nbytes(hidden));
    ggml_backend_tensor_set(eps, &epsilon, 0, sizeof(epsilon));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return {};
    }

    std::vector<float> result(n_tokens * out_dim);
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    return result;
}

int main() {
    projector_fixture first;
    projector_fixture second;
    CHECK(first.init(1));
    CHECK(second.init(2));
    ggml_backend_ptr reference_backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    CHECK(reference_backend);

    omni_context omni;
    omni.projector = first.model;
    std::vector<float> text(vocab * out_dim);
    for (size_t i = 0; i < text.size(); ++i) {
        text[i] = (int(i % 31) - 15) * 0.023f;
    }
    omni.emb_text_weight = text.data();
    omni.emb_text_vocab_size = vocab;
    omni.emb_text_hidden_size = out_dim;

    llama_token tokens[] = {0, 2, 7, 3, 5};
    std::vector<float> hidden(max_tokens * in_dim);
    for (size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = (int(i % 23) - 11) * 0.031f;
    }

    const auto matches_uncached = [&](int n_tokens) {
        const auto expected = uncached(reference_backend.get(), omni, tokens, hidden.data(), n_tokens);
        std::vector<float> actual;
        int dim = 0;
        return tts_condition_graph_forward(&omni, tokens, hidden.data(), n_tokens, in_dim, actual, dim) &&
               dim == out_dim && actual.size() == size_t(n_tokens * out_dim) &&
               actual.size() == expected.size() &&
               std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
    };

    auto & model = omni.tts_condition_graph;
    auto & cache = model.cache;
    CHECK(tts_condition_graph_init(&omni));
    CHECK(model.threadpool && !cache.graph);
    CHECK(matches_uncached(2));
    CHECK(cache.graph && cache.n_tokens == 2);

    auto * initial_graph = cache.graph;
    auto * initial_buffer = cache.hidden->buffer;
    auto * pool = model.threadpool.get();
    // A metadata marker distinguishes actual reuse from allocator address reuse.
    ggml_set_name(cache.hidden, "cache hit marker");
    tokens[0] = 4;
    hidden[0] = -0.21f;
    text[tokens[0] * out_dim] += 0.4f;
    CHECK(matches_uncached(2));
    CHECK(cache.graph == initial_graph && cache.hidden->buffer == initial_buffer);
    CHECK(std::strcmp(ggml_get_name(cache.hidden), "cache hit marker") == 0);
    CHECK(model.threadpool.get() == pool);

    CHECK(matches_uncached(max_tokens));
    CHECK(cache.n_tokens == max_tokens && cache.hidden->ne[1] == max_tokens);
    CHECK(std::strcmp(ggml_get_name(cache.hidden), "tts_condition_llm_hidden") == 0);
    CHECK(model.cache_slots.size() == 1);
    auto * max_tokens_graph = cache.graph;
    auto * max_tokens_buffer = cache.hidden->buffer;

    // Returning to a previously cached streaming chunk size must hit the parked slot.
    CHECK(matches_uncached(2));
    CHECK(cache.n_tokens == 2 && cache.hidden->ne[1] == 2);
    CHECK(cache.graph == initial_graph && cache.hidden->buffer == initial_buffer);
    CHECK(std::strcmp(ggml_get_name(cache.hidden), "cache hit marker") == 0);
    CHECK(model.cache_slots.size() == 1);
    CHECK(model.threadpool.get() == pool);

    // Switching back to max_tokens also hits its parked slot without reallocation.
    CHECK(matches_uncached(max_tokens));
    CHECK(cache.graph == max_tokens_graph && cache.hidden->buffer == max_tokens_buffer);
    CHECK(model.cache_slots.size() == 1);

    // Mutating any weight pointer must invalidate both active and parked slots.
    const auto before = uncached(reference_backend.get(), omni, tokens, hidden.data(), 2);
    omni.projector.layer.linear2_bias = first.alternate_bias;
    CHECK(matches_uncached(2));
    CHECK(cache.weights[3] == first.alternate_bias);
    CHECK(model.cache_slots.empty());
    CHECK(uncached(reference_backend.get(), omni, tokens, hidden.data(), 2) != before);
    CHECK(matches_uncached(max_tokens));
    CHECK(cache.weights[3] == first.alternate_bias);
    CHECK(model.threadpool.get() == pool);

    omni.projector = second.model;
    first.buffer.reset();
    first.ctx.reset();
    first.backend.reset();
    CHECK(matches_uncached(2));
    CHECK(model.backend == second.backend.get() && cache.weights_ctx == second.ctx.get());

    tts_condition_graph_free(&omni);
    CHECK(!model.initialized && !model.threadpool && !model.galloc && !cache.graph && model.cache_slots.empty());

    // When a persistent TTS threadpool is attached on omni_context, condition graph
    // borrows it instead of spawning a second owned pool, and aligns backend
    // n_threads with the borrowed pool capacity (2 < GGML_DEFAULT_N_THREADS).
    auto shared_params = ggml_threadpool_params_default(2);
    shared_params.poll = 0;
    std::unique_ptr<ggml_threadpool, tts_condition_threadpool_deleter> shared_pool(
        ggml_threadpool_new(&shared_params));
    CHECK(shared_pool);
    omni.tts_threadpool = shared_pool.get();
    omni.tts_threadpool_n_threads = 2;
    CHECK(tts_condition_graph_init(&omni));
    CHECK(!model.threadpool);
    CHECK(matches_uncached(2));
    omni.tts_threadpool = nullptr;
    omni.tts_threadpool_n_threads = 0;

    // A non-null pool without a valid thread count must not be borrowed blindly.
    tts_condition_graph_free(&omni);
    omni.tts_threadpool = shared_pool.get();
    omni.tts_threadpool_n_threads = 0;
    CHECK(tts_condition_graph_init(&omni));
    CHECK(model.threadpool);
    CHECK(matches_uncached(2));
    omni.tts_threadpool = nullptr;
    omni.tts_threadpool_n_threads = 0;

    tts_condition_graph_free(&omni);
    CHECK(!model.initialized && !model.threadpool && !model.galloc && !cache.graph && model.cache_slots.empty());
    CHECK(tts_condition_graph_init(&omni));
    CHECK(model.threadpool);
    CHECK(matches_uncached(2));
    // The reinitialized graph and pool also exercise scope-exit cleanup.
    return 0;
}
