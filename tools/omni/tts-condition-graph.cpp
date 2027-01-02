#include "tts-condition-graph.h"

#include "omni.h"

#include "common/log.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <utility>

static struct ggml_tensor * tts_condition_graph_build_l2_normalize(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * eps) {
    struct ggml_tensor * sq       = ggml_sqr(ctx, x);
    struct ggml_tensor * sum      = ggml_sum_rows(ctx, sq);
    struct ggml_tensor * eps_2d   = ggml_reshape_2d(ctx, eps, 1, 1);
    struct ggml_tensor * eps_rep  = ggml_repeat(ctx, eps_2d, sum);
    struct ggml_tensor * denom    = ggml_sqrt(ctx, ggml_add(ctx, sum, eps_rep));
    struct ggml_tensor * denom_r  = ggml_repeat(ctx, denom, x);
    struct ggml_tensor * normed   = ggml_div(ctx, x, denom_r);
    return ggml_cont(ctx, normed);
}

static struct ggml_cgraph * tts_condition_graph_build(
        const projector_model & projector,
        struct ggml_context *  ctx,
        struct ggml_tensor  *  llm_embeds,
        struct ggml_tensor  *  llm_hidden,
        struct ggml_tensor  *  eps,
        struct ggml_tensor  *& out_merged) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);

    struct ggml_tensor * projected = ggml_mul_mat(
        ctx,
        projector.layer.linear1_weight,
        llm_hidden);
    projected = ggml_add(ctx, projected, projector.layer.linear1_bias);
    projected = ggml_relu(ctx, projected);
    projected = ggml_mul_mat(ctx, projector.layer.linear2_weight, projected);
    projected = ggml_add(ctx, projected, projector.layer.linear2_bias);

    struct ggml_tensor * normalized = tts_condition_graph_build_l2_normalize(ctx, projected, eps);
    struct ggml_tensor * merged = ggml_add(ctx, llm_embeds, normalized);
    merged = ggml_cont(ctx, merged);
    ggml_set_name(merged, "tts_condition_merged");
    ggml_set_output(merged);

    ggml_build_forward_expand(gf, merged);
    out_merged = merged;
    return gf;
}

void tts_condition_threadpool_deleter::operator()(ggml_threadpool_t pool) const {
    ggml_threadpool_free(pool);
}

static int32_t tts_condition_vocab_size(const omni_context & ctx) {
    return ctx.tts_emb_text_vocab_size > 0 ? ctx.tts_emb_text_vocab_size : ctx.emb_text_vocab_size;
}

static std::array<ggml_tensor *, 4> tts_condition_weights(const projector_model & projector) {
    return {projector.layer.linear1_weight, projector.layer.linear1_bias,
            projector.layer.linear2_weight, projector.layer.linear2_bias};
}

bool tts_condition_graph_init(struct omni_context * ctx_omni) {
    if (!ctx_omni) {
        return false;
    }
    tts_condition_graph_model & model = ctx_omni->tts_condition_graph;
    if (model.initialized) {
        return true;
    }
    if (model.init_failed) {
        // Already failed once; don't retry on every chunk.
        return false;
    }

    auto fail = [&](const char * msg) {
        LOG_ERR("TTS condition graph: %s\n", msg);
        model.init_failed = true;
    };

    if (!ctx_omni->projector.initialized || !ctx_omni->projector.backend) {
        fail("projector graph is not initialized");
        return false;
    }
    const int32_t text_vocab_size = tts_condition_vocab_size(*ctx_omni);
    if (!ctx_omni->has_tts_emb_text() || text_vocab_size <= 0 || ctx_omni->emb_text_hidden_size <= 0) {
        fail("emb_text weights are not loaded");
        return false;
    }
    if (!ctx_omni->projector.layer.linear1_weight || !ctx_omni->projector.layer.linear1_bias ||
        !ctx_omni->projector.layer.linear2_weight || !ctx_omni->projector.layer.linear2_bias) {
        fail("projector tensors are incomplete");
        return false;
    }
    if (ctx_omni->projector.hparams.in_dim <= 0 || ctx_omni->projector.hparams.out_dim <= 0) {
        fail("projector dimensions are invalid");
        return false;
    }
    if (ctx_omni->projector.hparams.out_dim != ctx_omni->emb_text_hidden_size) {
        fail("projector out_dim does not match emb_text_hidden_size");
        return false;
    }

    model.llm_hidden_dim  = ctx_omni->projector.hparams.in_dim;
    model.tts_hidden_dim  = ctx_omni->emb_text_hidden_size;
    model.text_vocab_size = text_vocab_size;
    model.backend         = ctx_omni->projector.backend;

    model.buffer_type = ggml_backend_get_default_buffer_type(model.backend);
    model.galloc.reset(ggml_gallocr_new(model.buffer_type));
    if (!model.galloc) {
        fail("failed to create ggml_gallocr");
        return false;
    }

    const bool has_shared_pool = ctx_omni->tts_threadpool != nullptr && ctx_omni->tts_threadpool_n_threads > 0;
    if (ggml_backend_is_cpu(model.backend) && !has_shared_pool) {
        // Reuse ctx_omni->tts_threadpool when attached with a valid thread count
        // (inherits duplex_cpu affinity and OMNI_TTS_POLL). Otherwise create a
        // dedicated low-poll pool.
        auto params = ggml_threadpool_params_default(GGML_DEFAULT_N_THREADS);
        params.poll = 0;
        model.threadpool.reset(ggml_threadpool_new(&params));
    }

    model.initialized = true;
    LOG_INF("TTS condition graph: initialized (llm_hidden=%d, vocab=%d, tts_hidden=%d)\n",
            model.llm_hidden_dim, model.text_vocab_size, model.tts_hidden_dim);
    return true;
}

void tts_condition_graph_free(struct omni_context * ctx_omni) {
    if (!ctx_omni) {
        return;
    }

    ctx_omni->tts_condition_graph = {};
}

static bool tts_condition_graph_prepare(
        tts_condition_graph_model & model, const projector_model & projector,
        const std::array<ggml_tensor *, 4> & weights, int n_tokens) {
    auto & cache = model.cache;
    decltype(cache.weight_shapes) shapes;
    for (size_t i = 0; i < weights.size(); ++i) {
        std::copy_n(weights[i]->ne, GGML_MAX_DIMS, shapes[i].begin());
    }
    const auto matches_weights = [&](const tts_condition_graph_cache & slot) {
        return slot.graph && slot.weights_ctx == projector.ctx_w &&
               slot.weights_buffer == projector.buf_w && slot.weights == weights &&
               slot.weight_shapes == shapes;
    };

    if (cache.graph && !matches_weights(cache)) {
        // Weight pointers or shapes changed; invalidate both active and parked slots.
        cache = {};
        model.cache_slots.clear();
    }

    if (cache.graph && cache.n_tokens == n_tokens) {
        return true;
    }

    for (auto it = model.cache_slots.begin(); it != model.cache_slots.end(); ++it) {
        if (it->n_tokens == n_tokens && matches_weights(*it)) {
            tts_condition_graph_cache hit = std::move(*it);
            model.cache_slots.erase(it);
            if (cache.graph) {
                tts_condition_graph_cache parked = std::move(cache);
                parked.galloc = std::move(model.galloc);
                model.cache_slots.push_back(std::move(parked));
            }
            model.galloc = std::move(hit.galloc);
            cache = std::move(hit);
            return true;
        }
    }

    const bool reuse_active_galloc = (!cache.graph && model.galloc != nullptr);
    ggml_gallocr_ptr next_galloc = reuse_active_galloc
        ? std::move(model.galloc)
        : ggml_gallocr_ptr(ggml_gallocr_new(model.buffer_type));
    if (!next_galloc) {
        LOG_ERR("TTS condition graph: failed to create slot ggml_gallocr\n");
        return false;
    }

    tts_condition_graph_cache next;
    const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    next.ctx.reset(ggml_init({ctx_size, nullptr, true}));
    if (!next.ctx) {
        if (reuse_active_galloc) {
            model.galloc = std::move(next_galloc);
        }
        LOG_ERR("TTS condition graph: failed to create compute context\n");
        return false;
    }
    auto * ctx = next.ctx.get();

    next.embeds = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model.tts_hidden_dim, n_tokens);
    ggml_set_name(next.embeds, "tts_condition_llm_embeds");
    ggml_set_input(next.embeds);

    next.hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model.llm_hidden_dim, n_tokens);
    ggml_set_name(next.hidden, "tts_condition_llm_hidden");
    ggml_set_input(next.hidden);

    next.eps = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(next.eps, "tts_condition_norm_eps");
    ggml_set_input(next.eps);

    next.graph = tts_condition_graph_build(projector, ctx, next.embeds, next.hidden, next.eps, next.output);
    if (!ggml_gallocr_alloc_graph(next_galloc.get(), next.graph)) {
        if (reuse_active_galloc) {
            model.galloc = std::move(next_galloc);
        }
        LOG_ERR("TTS condition graph: ggml_gallocr_alloc_graph failed\n");
        return false;
    }

    next.n_tokens = n_tokens;
    next.weights_ctx = projector.ctx_w;
    next.weights_buffer = projector.buf_w;
    next.weights = weights;
    next.weight_shapes = shapes;

    if (cache.graph) {
        constexpr size_t max_parked = tts_condition_graph_model::kMaxCacheSlots - 1;
        if (model.cache_slots.size() >= max_parked) {
            model.cache_slots.erase(model.cache_slots.begin());
        }
        tts_condition_graph_cache parked = std::move(cache);
        parked.galloc = std::move(model.galloc);
        model.cache_slots.push_back(std::move(parked));
    }
    model.galloc = std::move(next_galloc);
    cache = std::move(next);
    return true;
}

bool tts_condition_graph_forward(
        struct omni_context * ctx_omni,
        const llama_token * token_ids,
        const float * llm_hidden_states,
        int n_tokens,
        int llm_n_embd,
        std::vector<float> & merged_embeddings,
        int & tts_n_embd) {
    merged_embeddings.clear();
    tts_n_embd = 0;

    if (!ctx_omni || !token_ids || !llm_hidden_states) {
        return false;
    }
    if (!ctx_omni->tts_condition_graph.initialized) {
        LOG_ERR("TTS condition graph: forward called before init\n");
        return false;
    }
    if (n_tokens <= 0 || n_tokens > 10000) {
        LOG_ERR("TTS condition graph: invalid n_tokens=%d\n", n_tokens);
        return false;
    }

    tts_condition_graph_model & model = ctx_omni->tts_condition_graph;
    const auto & projector = ctx_omni->projector;
    const auto weights = tts_condition_weights(projector);
    if (!projector.initialized || !ctx_omni->has_tts_emb_text() ||
        std::find(weights.begin(), weights.end(), nullptr) != weights.end() ||
        model.backend != projector.backend ||
        model.buffer_type != ggml_backend_get_default_buffer_type(projector.backend) ||
        model.llm_hidden_dim != projector.hparams.in_dim ||
        model.tts_hidden_dim != projector.hparams.out_dim || model.tts_hidden_dim != ctx_omni->emb_text_hidden_size ||
        model.text_vocab_size != tts_condition_vocab_size(*ctx_omni)) {
        tts_condition_graph_free(ctx_omni);
        if (!tts_condition_graph_init(ctx_omni)) {
            // A replacement can be installed after this failed refresh.
            model.init_failed = false;
            return false;
        }
    }

    if (llm_n_embd != model.llm_hidden_dim) {
        LOG_ERR("TTS condition graph: llm_n_embd (%d) != expected (%d)\n",
                llm_n_embd, model.llm_hidden_dim);
        return false;
    }

    for (int i = 0; i < n_tokens; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= model.text_vocab_size) {
            LOG_ERR("TTS condition graph: token_id %d out of range [0, %d)\n",
                    token_ids[i], model.text_vocab_size);
            return false;
        }
    }

    const int out_dim = model.tts_hidden_dim;
    const size_t output_size = (size_t) n_tokens * (size_t) out_dim;
    if (output_size > 100000000) {
        LOG_ERR("TTS condition graph: output too large (%zu floats)\n", output_size);
        return false;
    }

    auto & host_llm_embeds = model.host_embeds_scratch;
    host_llm_embeds.resize(output_size);
    for (int i = 0; i < n_tokens; ++i) {
        if (!tts_text_embedding_lookup(ctx_omni, token_ids[i], host_llm_embeds.data() + (size_t) i * out_dim, out_dim)) {
            return false;
        }
    }

    if (!tts_condition_graph_prepare(model, projector, weights, n_tokens)) {
        return false;
    }

    const auto & cache = model.cache;
    const float eps = 1e-8f;
    ggml_backend_tensor_set(cache.embeds, host_llm_embeds.data(), 0, output_size * sizeof(float));
    ggml_backend_tensor_set(cache.hidden, llm_hidden_states, 0, (size_t) n_tokens * (size_t) llm_n_embd * sizeof(float));
    ggml_backend_tensor_set(cache.eps, &eps, 0, sizeof(float));

    // Borrow the backend only for this synchronous compute. It can be replaced
    // independently of the conditioning context between calls. Always align
    // backend n_threads with the active pool capacity to avoid OpenMP worker
    // out-of-bounds indexing and non-OpenMP cplan thread-count warnings.
    ggml_threadpool_t active_pool = nullptr;
    int active_n_threads = GGML_DEFAULT_N_THREADS;
    if (ggml_backend_is_cpu(model.backend)) {
        if (ctx_omni->tts_threadpool && ctx_omni->tts_threadpool_n_threads > 0) {
            active_pool = ctx_omni->tts_threadpool;
            active_n_threads = ctx_omni->tts_threadpool_n_threads;
        } else if (model.threadpool) {
            active_pool = model.threadpool.get();
            active_n_threads = GGML_DEFAULT_N_THREADS;
        }
    }
    if (active_pool) {
        ggml_backend_cpu_set_threadpool(model.backend, active_pool);
        ggml_backend_cpu_set_n_threads(model.backend, active_n_threads);
    }
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, cache.graph);
    if (active_pool) {
        ggml_backend_cpu_set_n_threads(model.backend, GGML_DEFAULT_N_THREADS);
        ggml_backend_cpu_set_threadpool(model.backend, nullptr);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("TTS condition graph: graph compute failed with status %d\n", (int) status);
        return false;
    }

    merged_embeddings.resize(output_size);
    ggml_backend_tensor_get(cache.output, merged_embeddings.data(), 0, output_size * sizeof(float));
    tts_n_embd = out_dim;

    return true;
}
