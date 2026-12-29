#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    // 0 = use hparams.n_expert_used. Runtime top-k for MoE (prefill vs decode).
    int32_t  n_expert_used = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_only;          // fixed for the lifetime of the context
    bool embeddings_masked = false;  // extract post-norm embeddings only for rows where batch.logits != 0
    bool embeddings_pre_norm;        // also extract the hidden state before the final output norm
    bool embeddings_pre_norm_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool no_perf;
    bool warmup;
    bool op_offload;
    bool qsa_stream_topk = false; // per-graph Flash KV gather at indexer_top_k
    bool kv_unified;
    bool kv_paged;
    bool kv_paged_explicit;
    bool pipeline_parallel;

    uint32_t kv_page_size;
    uint32_t kv_paged_init_pages;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_post_hc = false; // qwen4exp: capture post-hc_attn_mix instead of hc_stream_mean
    uint32_t embeddings_layer_inp_tail_rows = 0; // 0 = full batch; >0 = capture only last N rows of each batch (saves compute+output ION for zero-KV DSpine)
    std::vector<bool> qsa_topk_capture;     // [n_layer()] capture target QSA indexer top-k cell indices (for DSpine2 long-ctx)

    enum llama_context_type ctx_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    // other context this context cooperates with (draft -> target model for the
    // speculator architectures that share the target's token embedding / lm head)
    llama_context * ctx_other;
};
