#pragma once

#include "ggml-cpp.h"
#include "llama.h"

#include <array>
#include <cstdint>
#include <vector>

struct omni_context;

struct tts_condition_graph_cache {
    // Destroy ctx before galloc so tensor metadata is released prior to the allocator.
    ggml_gallocr_ptr galloc;
    ggml_context_ptr ctx;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * embeds = nullptr;
    ggml_tensor * hidden = nullptr;
    ggml_tensor * eps = nullptr;
    ggml_tensor * output = nullptr;

    int n_tokens = 0;
    ggml_context * weights_ctx = nullptr;
    ggml_backend_buffer_t weights_buffer = nullptr;
    std::array<ggml_tensor *, 4> weights = {};
    std::array<std::array<int64_t, GGML_MAX_DIMS>, 4> weight_shapes = {};
};

struct tts_condition_threadpool_deleter {
    void operator()(ggml_threadpool_t pool) const;
};

// Fused graph for building TTS text condition embeddings:
// emb_text(token_ids) + normalize(projector_semantic(llm_hidden_states)).
struct tts_condition_graph_model {
    static constexpr size_t kMaxCacheSlots = 16;

    int32_t llm_hidden_dim = 0;
    int32_t tts_hidden_dim = 0;
    int32_t text_vocab_size = 0;

    // Non-owning backend borrowed from ctx_omni->projector.
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buffer_type = nullptr;

    // Active (MRU) slot + parked LRU slots so variable streaming chunk sizes
    // reuse pre-allocated graphs and compute buffers without per-chunk rebuilds.
    ggml_gallocr_ptr galloc;
    tts_condition_graph_cache cache;
    std::vector<tts_condition_graph_cache> cache_slots;
    std::vector<float> host_embeds_scratch;
    std::unique_ptr<ggml_threadpool, tts_condition_threadpool_deleter> threadpool;

    bool initialized = false;
    // Latched after a failed init so we don't retry (and re-spam errors) every chunk.
    bool init_failed = false;
};

bool tts_condition_graph_init(struct omni_context * ctx_omni);
void tts_condition_graph_free(struct omni_context * ctx_omni);

bool tts_condition_graph_forward(
    struct omni_context * ctx_omni,
    const llama_token * token_ids,
    const float * llm_hidden_states,
    int n_tokens,
    int llm_n_embd,
    std::vector<float> & merged_embeddings,
    int & tts_n_embd);
