#include "llama-context.h"

#include "ggml.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include <cinttypes>
#include <cstring>

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.kv_page_size                =*/ 0,
        /*.kv_paged_init_pages         =*/ 0,
        /*.kv_paged                    =*/ false,
        /*.kv_paged_explicit           =*/ false,
        /*.embeddings_only             =*/ false,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v)) {
            LLAMA_LOG_ERROR("%s: simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization not implemented\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        model->hparams.nextn_predict_layers == 0) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }


    try {
        auto * ctx = new llama_context(*model, params);
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_memory_is_deferred_gdn_commit(const llama_context * ctx) {
    return ctx != nullptr && ctx->is_deferred_gdn_commit();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

int32_t llama_moe_prefill_warm_rows(const llama_context * ctx) {
    return ctx ? ctx->moe_prefill_warm_rows() : 0;
}

void llama_set_moe_prefill_final(llama_context * ctx, bool value) {
    ctx->set_moe_prefill_final(value);
}

void llama_set_moe_lookahead_prefetch_depth(llama_context * ctx, int32_t depth) {
    if (ctx) {
        ctx->set_moe_lookahead_prefetch_depth(depth);
    }
}

int32_t llama_get_moe_lookahead_prefetch_depth(const llama_context * ctx) {
    return ctx ? ctx->get_moe_lookahead_prefetch_depth() : 0;
}

void llama_moe_park_expert_memory(llama_context * ctx) {
    if (ctx) {
        ctx->park_moe_expert_memory();
    }
}

void llama_moe_prewarm_experts(llama_context * ctx) {
    if (ctx) {
        ctx->prewarm_moe_experts();
    }
}

bool llama_moe_save_hot_cache(llama_context * ctx, bool force) {
    return ctx ? ctx->save_moe_hot_cache(force) : false;
}

llama_moe_prefill_error llama_get_moe_prefill_error(const llama_context * ctx) {
    return ctx ? ctx->last_moe_prefill_error : llama_moe_prefill_error{};
}

size_t llama_get_unified_window_shortfall(const llama_context * ctx) {
    return ctx ? ctx->last_unified_window_shortfall : 0;
}

int32_t llama_moe_window_width(const llama_context * ctx) {
    return ctx ? ctx->moe_window_width() : 0;
}

uint64_t llama_moe_window_generation(const llama_context * ctx) {
    return ctx ? ctx->moe_window_generation() : 0;
}

size_t llama_moe_window_bytes(const llama_context * ctx) {
    return ctx ? ctx->moe_window_bytes() : 0;
}

size_t llama_moe_chunk_paging_mapped_bytes(const struct llama_context * ctx) {
    return ctx ? ctx->moe_chunk_paging_mapped_bytes() : 0;
}

size_t llama_moe_chunk_mapped_bytes(const llama_context * ctx) {
    return ctx ? ctx->moe_chunk_paging_mapped_bytes() : 0;
}

int32_t llama_moe_chunk_resident_chunks(const llama_context * ctx) {
    return ctx ? ctx->moe_chunk_paging_resident_chunks() : -1;
}

int64_t llama_moe_total_unique(const llama_context * ctx) {
    return ctx ? ctx->moe_total_unique() : 0;
}

int64_t llama_moe_total_miss(const llama_context * ctx) {
    return ctx ? ctx->moe_total_miss() : 0;
}

int32_t llama_moe_window_max_rows(const llama_context * ctx) {
    return ctx ? ctx->moe_window_max_rows() : 0;
}

bool llama_moe_get_io_telemetry(const llama_context * ctx, struct llama_moe_io_telemetry * out) {
    return ctx ? ctx->moe_get_io_telemetry(out) : false;
}

size_t llama_moe_pool_bytes(const llama_context * ctx) {
    return ctx ? ctx->moe_pool_bytes() : 0;
}

size_t llama_moe_pressure_full_bytes(const llama_context * ctx) {
    return ctx ? ctx->moe_pressure_full_bytes() : 0;
}

int32_t llama_moe_resize_window(llama_context * ctx, int32_t width) {
    if (!ctx) {
        return -1;
    }
    ctx->synchronize();
    return ctx->moe_resize_window(width) ? 0 : -1;
}

int32_t llama_moe_resize_window_layers(
        llama_context * ctx, const int32_t * widths, int32_t n_widths) {
    if (!ctx) {
        return -1;
    }
    ctx->synchronize();
    return ctx->moe_resize_window_layers(widths, n_widths) ? 0 : -1;
}

int32_t llama_moe_layer_cached_experts(const llama_context * ctx, int32_t layer) {
    return ctx ? ctx->moe_layer_cached_experts(layer) : -1;
}

uint64_t llama_moe_layer_generation(const llama_context * ctx, int32_t layer) {
    return ctx ? ctx->moe_layer_generation(layer) : 0;
}

uint64_t llama_moe_layer_cache_digest(const llama_context * ctx, int32_t layer) {
    return ctx ? ctx->moe_layer_cache_digest(layer) : 0;
}

size_t llama_moe_release_window_slabs(llama_context * ctx, size_t target_bytes) {
    return ctx ? ctx->moe_release_window_slabs(target_bytes) : 0;
}

size_t llama_moe_restore_window_slabs(llama_context * ctx, size_t target_bytes) {
    return ctx ? ctx->moe_restore_window_slabs(target_bytes) : 0;
}

int64_t llama_moe_pressure_step(llama_context * ctx, int32_t low_mb, int32_t high_mb,
                                int32_t need_mb, int32_t cooldown_ms) {
    return ctx ? ctx->moe_pressure_step(low_mb, high_mb, need_mb, cooldown_ms) : 0;
}

size_t llama_moe_reclaim_growth(llama_context * ctx, int32_t low_mb) {
    return ctx ? ctx->moe_reclaim_growth(low_mb) : 0;
}

bool llama_moe_progressive_boot_pending(const llama_context * ctx) {
    return ctx ? ctx->moe_progressive_boot_pending() : false;
}

int64_t llama_moe_progressive_boot_step(llama_context * ctx, int32_t max_chunks, int32_t max_ms) {
    return ctx ? ctx->moe_progressive_boot_step(max_chunks, max_ms) : 0;
}

void llama_context_set_kv_offload_dir(llama_context * ctx, const char * dir) {
    if (ctx) {
        ctx->set_kv_offload_dir(dir);
    }
}

void llama_context_set_pressure_idle(llama_context * ctx, bool idle) {
    if (ctx) {
        ctx->set_pressure_idle(idle);
    }
}

llama_pressure_stats llama_context_get_pressure_stats(const llama_context * ctx) {
    return ctx ? ctx->get_pressure_stats() : llama_pressure_stats{};
}

bool llama_context_can_restore_qsa_cache(const llama_context * ctx, int64_t headroom_kb) {
    return ctx && ctx->can_restore_qsa_cache(headroom_kb);
}

size_t llama_context_kv_flash_offload(llama_context * ctx, bool idle_full_evict) {
    if (!ctx) {
        return 0;
    }
    ctx->synchronize();
    return ctx->kv_flash_offload(idle_full_evict, /*already_synced=*/true);
}

bool llama_context_kv_flash_restore(llama_context * ctx) {
    if (!ctx) {
        return false;
    }
    ctx->synchronize();
    return ctx->kv_flash_restore(/*already_synced=*/true);
}

bool llama_context_kv_ensure_resident(llama_context * ctx) {
    return ctx ? ctx->ensure_kv_resident_from_idle_offload() : false;
}

bool llama_context_kv_restore_streaming_if_unpinned(llama_context * ctx) {
    if (!ctx) {
        return false;
    }
    ctx->synchronize();
    return ctx->kv_restore_streaming_if_unpinned(/*already_synced=*/true);
}

void llama_context_set_kv_restore_priority(llama_context * ctx, bool prioritize_over_moe) {
    if (ctx) {
        ctx->set_kv_restore_priority(prioritize_over_moe);
    }
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_embeddings_masked(llama_context * ctx, bool value) {
    if (ctx) {
        ctx->set_embeddings_masked(value);
    }
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

void llama_set_n_expert_used(llama_context * ctx, int32_t n_expert_used) {
    if (ctx) {
        ctx->set_n_expert_used(n_expert_used);
    }
}

int32_t llama_n_expert_used(const llama_context * ctx) {
    return ctx ? ctx->n_expert_used() : 0;
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_pre_norm(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_pre_norm(value, masked);
}

float * llama_get_embeddings_pre_norm(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_pre_norm();
}

bool llama_pre_norm_valid(const llama_context * ctx) {
    return ctx != nullptr && ctx->pre_norm_valid();
}

float * llama_get_embeddings_pre_norm_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_pre_norm_ith(i);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_embeddings_layer_inp_skip(llama_context * ctx, bool skip) {
    if (ctx) {
        ctx->set_embeddings_layer_inp_skip(skip);
    }
}

void llama_set_greedy_argmax(struct llama_context * ctx, bool enable) {
    if (ctx != nullptr) {
        ctx->set_greedy_argmax(enable);
    }
}

bool llama_get_greedy_argmax(const struct llama_context * ctx) {
    return ctx != nullptr && ctx->get_greedy_argmax();
}

void llama_set_embeddings_layer_inp_post_hc(llama_context * ctx, bool value) {
    if (ctx) {
        ctx->set_embeddings_layer_inp_post_hc(value);
    }
}

void llama_set_embeddings_layer_inp_tail_rows(llama_context * ctx, uint32_t max_tail_rows) {
    if (ctx) {
        ctx->set_embeddings_layer_inp_tail_rows(max_tail_rows);
    }
}

uint32_t llama_get_embeddings_layer_inp_row_offset(const llama_context * ctx) {
    return ctx ? ctx->get_embeddings_layer_inp_row_offset() : 0u;
}

void llama_set_qsa_topk_capture(llama_context * ctx, uint32_t lid, bool enable) {
    if (ctx) {
        ctx->set_qsa_topk_capture(lid, enable);
    }
}

const int32_t * llama_get_qsa_topk_ith(llama_context * ctx, uint32_t lid, int32_t i, uint32_t * out_width) {
    if (!ctx) {
        if (out_width) *out_width = 0;
        return nullptr;
    }
    ctx->synchronize();
    return ctx->get_qsa_topk_ith(lid, i, out_width);
}

void llama_kv_attn_rot_dims(const llama_context * ctx, int32_t * out_rot_k, int32_t * out_rot_v) {
    if (ctx != nullptr) {
        ctx->get_kv_attn_rot_dims(out_rot_k, out_rot_v);
        return;
    }
    if (out_rot_k != nullptr) {
        *out_rot_k = 0;
    }
    if (out_rot_v != nullptr) {
        *out_rot_v = 0;
    }
}

void llama_sched_reserve(llama_context * ctx) {
    ctx->sched_reserve();
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

//
// target aux LM-head rows (draft-pool A4) - see llama-ext.h for the layout contract
//

void llama_set_aux_head(llama_context * ctx, uint32_t n_rows) {
    ctx->set_aux_head(n_rows);
}

bool llama_set_aux_hidden(llama_context * ctx, llama_seq_id seq_id, const float * data) {
    return ctx->set_aux_hidden(seq_id, data);
}

void llama_aux_clear_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->clear_aux_seq(seq_id);
}

void llama_set_aux_top_k(llama_context * ctx, uint32_t k) {
    ctx->set_aux_top_k(k);
}

uint32_t llama_n_aux_top_k(const llama_context * ctx) {
    return ctx->n_aux_top_k();
}

const int32_t * llama_aux_top_k_ids(llama_context * ctx, llama_seq_id seq_id) {
    return ctx->get_aux_top_k_ids(seq_id);
}

const float * llama_aux_top_k_vals(llama_context * ctx, llama_seq_id seq_id) {
    return ctx->get_aux_top_k_vals(seq_id);
}

void llama_moe_spec_feedback(struct llama_context * ctx, int32_t n_accepted) {
    if (ctx) {
        ctx->moe_spec_feedback(n_accepted);
    }
}

void llama_moe_prefetch_anchor(struct llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    if (ctx) {
        ctx->moe_prefetch_anchor(tokens, n_tokens);
    }
}

int32_t llama_dflash_selector_decode_chain(
        llama_context * ctx,
        int32_t         block_idx,
        llama_token     anchor_token,
        float           p_min,
        llama_token   * out_tokens,
        int32_t         max_tokens) {
    if (ctx == nullptr) {
        return -1;
    }
    return ctx->dflash_selector_decode_chain(block_idx, anchor_token, p_min, out_tokens, max_tokens);
}

int32_t llama_dflash_selector_decode_chain_ex(
        llama_context * ctx,
        int32_t         block_idx,
        llama_token     anchor_token,
        float           p_min,
        int32_t         n_base,
        float           p_min_ext,
        llama_token   * out_tokens,
        int32_t         max_tokens) {
    if (ctx == nullptr) {
        return -1;
    }
    return ctx->dflash_selector_decode_chain(
            block_idx, anchor_token, p_min, out_tokens, max_tokens, n_base, p_min_ext);
}

int32_t llama_dflash_selector_score_step(
        llama_context * ctx,
        int32_t         block_idx,
        int32_t         step_pos,
        llama_token     pred_token,
        llama_token   * out_tokens,
        float         * out_scores,
        int32_t         max_k) {
    if (ctx == nullptr) {
        return -1;
    }
    return ctx->dflash_selector_score_step(
            block_idx, step_pos, pred_token, out_tokens, out_scores, max_k);
}

void llama_dflash_set_fused_inject(struct llama_context * ctx, bool enable) {
    if (ctx != nullptr) {
        ctx->set_dflash_fused_inject(enable);
    }
}

void llama_dflash_set_fused_inject_denoise(
        struct llama_context * ctx,
        const float          * features,
        int32_t                n_inject) {
    if (ctx != nullptr) {
        ctx->set_dflash_fused_inject_denoise(features, n_inject);
    }
}

uint32_t llama_n_aux_rows(const llama_context * ctx) {
    return ctx->n_aux_rows();
}

float * llama_get_aux_logits(llama_context * ctx, llama_seq_id seq_id) {
    return ctx->get_aux_logits(seq_id);
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto * memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

size_t llama_memory_trim(llama_memory_t mem) {
    if (!mem) {
        return 0;
    }

    return mem->trim();
}

size_t llama_memory_size_bytes(llama_memory_t mem) {
    if (!mem) {
        return 0;
    }

    size_t total = 0;
    for (const auto & kv : mem->memory_breakdown()) {
        total += kv.second;
    }
    return total;
}

bool llama_memory_reserve(llama_memory_t mem, uint32_t min_cells) {
    if (!mem) {
        return true;
    }

    return mem->reserve(min_cells);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

bool llama_set_tree_verify(
        struct llama_context * ctx,
               const int8_t * parent_idx,
                      int32_t n_nodes) {
    if (!ctx) {
        return false;
    }
    return ctx->set_tree_verify(parent_idx, n_nodes);
}

bool llama_memory_seq_commit_tree(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos anchor_pos,
         const int32_t * path_nodes,
               int32_t path_len) {
    if (!mem) {
        return true;
    }
    return mem->seq_commit_tree(seq_id, anchor_pos, path_nodes, path_len);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

bool llama_memory_can_seq_rm_part(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_seq_rm_part();
}

size_t llama_memory_release_buffers(llama_memory_t mem) {
    if (!mem) {
        return 0;
    }

    return mem->release_buffers();
}

bool llama_memory_ensure_buffers(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->ensure_buffers();
}

bool llama_memory_is_evicted(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->is_evicted();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    return llama_state_seq_save_file_ext(ctx, filepath, seq_id, tokens, n_token_count, 0);
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_seq_load_file_ext(ctx, filepath, dest_seq_id, tokens_out, n_token_capacity, n_token_count_out, 0);
}

size_t llama_state_seq_save_file_ext(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count, llama_state_seq_flags flags) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file_ext(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out, llama_state_seq_flags flags) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

bool llama_unified_window_enabled(const llama_context * ctx) {
    return ctx && ctx->unified_window_enabled();
}

void llama_unified_begin_prompt(llama_context * ctx) {
    if (ctx) ctx->unified_begin_prompt();
}

int32_t llama_decode_with_phase(llama_context * ctx, llama_batch batch, bool is_prompt) {
    const int ret = ctx->decode(batch, nullptr, nullptr, is_prompt ? 1 : 0);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }
    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode_with_progress(llama_context * ctx, llama_batch batch,
                                 llama_decode_progress_callback callback, void * data) {
    const int ret = ctx->decode(batch, callback, data);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("llama_decode: failed to decode, ret = %d\n", ret);
    }
    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}
