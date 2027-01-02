#include "llama-context.h"
#include "llama-context-internal.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-moe-prefill-error.h"
#include "llama-moe-slot.h"
#include "q4-rs-dump.h"
#include "q4-gdn-state-probe.h"
#include "q4-indexer-numerics.h"
#include "q4-hc-norm-probe.h"
#include "q4-fa-numerics.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>

//
// llama_context
//

// Marker for the automatic Qwen4 split fence; user/numerical callbacks
// must never be removed by the narrow-decode experiment.
static bool q4_target_split_fence(ggml_tensor *, bool, void *) { return false; }

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    moe_slots((params.ctx_type != LLAMA_CONTEXT_TYPE_MTP && model.moe_slot_bank_enabled()) ? std::make_unique<llama_moe_slot_runtime>(model) : nullptr),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    runtime_cfg = llama_context_runtime_config::from_env();
    // Draft contexts share the process environment but own no target expert pool.
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_DSPINE) {
        runtime_cfg.unified_window_mib = 0;
    }
    if (const std::string overrides = runtime_cfg.format_overrides(); !overrides.empty()) {
        LLAMA_LOG_INFO("[ctx-cfg] %s\n", overrides.c_str());
    }

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    if (!moe_slots && runtime_cfg.moe_chunk_paging_requested) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_CHUNK_PAGING=%s ignored: model has no MoE slot runtime (%s)\n",
                __func__, runtime_cfg.moe_chunk_paging_raw.c_str(),
                hparams.n_expert == 0
                    ? "dense model (n_expert == 0)"
                    : "MoE experts runtime not enabled; paging requires the qwen35moe/qwen4exp "
                      "decode layout with a dynamic per-layer window");
    }

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;

    // Qwen4 rollback experiment gate.  The default is deliberately 0: even
    // though llm_arch_supports_rs_rollback(QWEN4EXP) is now true (the PLE/conv
    // snapshot slots are written when the ring is enabled), the experimental
    // RS path is only selected when the caller explicitly asks for it.  Any
    // unset, empty, zero or negative value keeps the normal FULL-checkpoint
    // path.  LLAMA_QWEN4_RS=3 selects the bounded per-token ring.
    if (model.arch == LLM_ARCH_QWEN4EXP && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        cparams.n_rs_seq = runtime_cfg.qwen4_rs;
        LLAMA_LOG_INFO("%s: Qwen4 RS switch: LLAMA_QWEN4_RS=%s -> n_rs_seq=%u\n",
                       __func__,
                       runtime_cfg.qwen4_rs_set ? runtime_cfg.qwen4_rs_raw.c_str() : "(unset)",
                       cparams.n_rs_seq);
    } else if (model.arch == LLM_ARCH_QWEN35MOE && params.ctx_type != LLAMA_CONTEXT_TYPE_MTP && runtime_cfg.qwen4_rs_set) {
        cparams.n_rs_seq = runtime_cfg.qwen4_rs;
        LLAMA_LOG_INFO("%s: Qwen3.5MoE RS switch: LLAMA_QWEN4_RS=%s -> n_rs_seq=%u\n",
                       __func__,
                       runtime_cfg.qwen4_rs_raw.c_str(),
                       cparams.n_rs_seq);
    }

    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model arch does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.embeddings_only             = params.embeddings_only && model.arch == LLM_ARCH_LLAMA;
    cparams.embeddings                  = params.embeddings || cparams.embeddings_only;
    cparams.embeddings_masked           = false;
    cparams.embeddings_pre_norm         = false;
    cparams.embeddings_pre_norm_masked  = false;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.no_perf          = params.no_perf;
    cparams.pooling_type     = params.pooling_type;
    cparams.warmup           = false;
    cparams.n_expert_used    = 0;
    cparams.kv_paged            = params.kv_paged;
    cparams.kv_paged_explicit   = params.kv_paged_explicit;
    cparams.kv_page_size        = params.kv_page_size;
    cparams.kv_paged_init_pages = params.kv_paged_init_pages;

    cparams.embeddings_layer_inp.resize(hparams.n_layer, false);
    embd_layer_inp.resize(hparams.n_layer);

    cparams.qsa_topk_capture.resize(hparams.n_layer, false);
    qsa_topk_out.resize(hparams.n_layer);

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    // note: without these, cparams.yarn_* stay uninitialised and cparams.yarn_attn_factor
    //       ends up as 0, which ggml_rope_ext treats as the magnitude scale -> the rotated
    //       dims of Q/K come out as zero on every full-attention layer.
    //       n_threads/n_threads_batch are read by graph_compute() -> leaving them uninitialised
    //       makes llama_set_n_threads() the only way to set them, so -t is ignored.
    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    // The v81 DSP can abort when DFlash2's device-side selector operations are batched.
    // Synchronize the draft graph on Hexagon while retaining HTP execution.
    // Note: LLM_ARCH_DSPINE (CLSM-DFlash) runs the Markov selector walk on host CPU (zero device lattice),
    // so it must NOT inherit DFlash2's per-node sync callback.
    if (!cparams.cb_eval && model.arch == LLM_ARCH_DFLASH && hparams.dflash_selector_rank && std::any_of(model.devices.begin(), model.devices.end(), [](const auto & dev) {
            return strncmp(ggml_backend_dev_name(dev.dev), "HTP", 3) == 0;
        })) {
        const char * scope = runtime_cfg.q4_dflash_sync_scope.empty()
            ? nullptr
            : runtime_cfg.q4_dflash_sync_scope.c_str();
        const bool whole_graph = scope && (strcmp(scope, "7") == 0 || strcmp(scope, "none") == 0 || strcmp(scope, "off") == 0);
        const bool body_batched = scope && scope[0] >= '1' && scope[0] <= '6' && scope[1] == '\0';
        if (whole_graph) {
            // Whole-graph batched DFlash2 execution (no per-node cb_eval split; requires PR #85 64B dcache fix).
        } else if (body_batched) {
            // Keep the selector isolated node by node. The decoder body ends
            // at result_output, which is fenced before its first selector op.
            cparams.cb_eval_user_data = reinterpret_cast<void *>(static_cast<intptr_t>(scope[0] - '0'));
            cparams.cb_eval = [](ggml_tensor * t, bool, void * data) {
                if (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                    t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                    return false;
                }
                const int mode = static_cast<int>(reinterpret_cast<intptr_t>(data));
                const bool boundary = strcmp(t->name, "result_output") == 0 || strcmp(t->name, "result_output/q4_nf") == 0 ||
                    strncmp(t->name, "q4_sel/", 7) == 0 || strncmp(t->name, "q4_enc/", 7) == 0;
                if (boundary) return true;
                if (mode == 4) {
                    return strstr(t->name, "attn_conv_in-") || strstr(t->name, "attn_conv_out-") ||
                        strstr(t->name, "ffn_conv_in-") || strstr(t->name, "ffn_conv_out-") ||
                        strstr(t->name, "l_out-");
                }
                if (mode == 5) {
                    return t->op == GGML_OP_CONT || t->op == GGML_OP_CPY || t->op == GGML_OP_CONCAT ||
                        t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_PAD || t->op == GGML_OP_FILL;
                }
                return mode == 6 && t->op == GGML_OP_MUL_MAT;
            };
        } else {
            cparams.cb_eval = [](ggml_tensor *, bool, void *) { return true; };
        }
        LLAMA_LOG_INFO("%s: DFlash2 sync scope = %s (%s)\n", __func__,
                whole_graph ? "whole-graph" : (body_batched ? "body-batched/selector-per-node" : "all-per-node"),
                scope ? scope : "0");
    }

    if (!cparams.cb_eval && model.arch == LLM_ARCH_QWEN4EXP && params.n_ubatch > 4 &&
        std::any_of(model.devices.begin(), model.devices.end(), [](const auto & dev) {
            return strncmp(ggml_backend_dev_name(dev.dev), "HTP", 3) == 0;
        })) {
        // Asking for no individual node keeps each backend split batched.
        // The callback path fences each split before the scheduler reuses its
        // buffers; without this boundary, wide batches can abort on v81.
        cparams.cb_eval = q4_target_split_fence;
    }

    if (model.arch == LLM_ARCH_QWEN4EXP && q4indexernum::mode()) {
        if (params.cb_eval) throw std::runtime_error("Q4 indexer capture conflicts with user callback");
        cparams.cb_eval = q4indexernum::callback;
        cparams.cb_eval_user_data = nullptr;
    }

    if (model.arch == LLM_ARCH_QWEN4EXP && q4hcnorm::enabled()) {
        if (params.cb_eval || q4indexernum::mode()) throw std::runtime_error("HC norm probe conflicts with another callback");
        cparams.cb_eval = q4hcnorm::callback;
        cparams.cb_eval_user_data = nullptr;
    }

    if (model.arch == LLM_ARCH_QWEN4EXP && q4fanum::mode()) {
        if (params.cb_eval || q4indexernum::mode() || q4hcnorm::enabled()) throw std::runtime_error("FA capture conflicts with another callback");
        cparams.cb_eval = q4fanum::callback;
        cparams.cb_eval_user_data = nullptr;
    }

    cparams.ctx_other = nullptr;

    cparams.ctx_type          = params.ctx_type;

    if (model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_DSPINE) {
        if (model.arch == LLM_ARCH_DSPINE || model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;

    {
        graph_reuse_disable = runtime_cfg.graph_reuse_disable;
        graph_cache_cap     = runtime_cfg.graph_cache_cap;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max     = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq     = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn   = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn    = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified    = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq      = %u\n",   __func__, cparams.n_rs_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k   =*/ params.type_k,
            /*.type_v   =*/ params.type_v,
            /*.swa_full =*/ params.swa_full,
            /*.ctx_type= */ cparams.ctx_type,
            /*.kv_paged =*/ {
                /*.enabled      =*/ cparams.kv_paged,
                /*.explicit_cfg =*/ cparams.kv_paged_explicit,
                /*.page_size    =*/ cparams.kv_page_size,
                /*.init_pages   =*/ cparams.kv_paged_init_pages,
            },
        };

        memory.reset(model.create_memory(params_mem, cparams));
        if (memory) {
            memory->set_sync_cb([this]() {
                if (unified_window_enabled()) {
                    sync_backends_no_perf();
                } else if (sched) {
                    ggml_backend_sched_synchronize(sched.get());
                }
            });
            maybe_auto_enable_kv_streaming();
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // The process setting can also reach unrelated models and auxiliary
    // contexts. Publish it only after both caches and the Ready pager opt in.
    if (runtime_cfg.unified_window_mib) {
        auto * hybrid = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
        if (moe_slots && hybrid && cparams.n_seq_max == 1 && model.arch == LLM_ARCH_QWEN4EXP &&
            uint64_t(runtime_cfg.unified_window_mib) <= (SIZE_MAX >> 20) &&
            uint64_t(runtime_cfg.unified_headroom_mib) <= (SIZE_MAX >> 20) &&
            moe_slots->unified_window_init(*hybrid,
                    size_t(runtime_cfg.unified_window_mib) << 20, runtime_cfg.physical_verify)) {
            hybrid->unified_window = true;
        } else {
            runtime_cfg.unified_window_mib = 0;
            LLAMA_LOG_WARN("%s: unified window unavailable for this context, keeping the native memory policy\n", __func__);
        }
    }
    // Overlap Cold Chunk 0 ION delta-bank allocation + FastRPC mapping with post-load
    // startup / tokenization (safe after sched_reserve(); released on Decode Step 1).
    // The unified window first needs to price KV and the resident experts.
    // Its first-layer prefetch still starts async preallocation after that.
    if (moe_slots && !runtime_cfg.unified_window_mib) {
        moe_slots->prealloc_pf_delta_pool_async();
    }
}

llama_context::~llama_context() {
    reset_gdn_commit_cache();
    if (!kv_pressure.idle_file_path.empty()) {
        std::remove(kv_pressure.idle_file_path.c_str());
        kv_pressure.idle_file_path.clear();
    }
    if (sched) {
        if (moe_slots) {
            // Finish reads from the slot runtime before releasing its context lease.
            ggml_backend_sched_synchronize(sched.get());
        }
        // aux logits / pre-norm rows may still be in flight from the last llama_decode(); the
        // output host buffers are members and are destroyed after this body, so synchronize
        // before the scheduler and buffers go away even if the caller never read the aux output.
        synchronize();
    }
    graph_cache_clear();
    if (!model.hparams.no_alloc) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    if (memory) {
        memory->set_sync_cb(nullptr);
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::sync_backends_no_perf() {
    if (gdn_commit_sched) {
        ggml_backend_sched_synchronize(gdn_commit_sched.get());
    }
    if (!sched) {
        return false;
    }

    ggml_backend_sched_synchronize(sched.get());
    dspark_sl.async_pending = false;
    greedy_argmax.async_pending = false;
    if (moe_slots) {
        settle_moe_steps(true);
    }

    return true;
}

void llama_context::synchronize() {
    if (!sync_backends_no_perf()) {
        return;
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    return memory_update_status(optimize) == LLAMA_MEMORY_STATUS_SUCCESS;
}

llama_memory_status llama_context::memory_update_status(bool optimize) {
    if (!memory) {
        return LLAMA_MEMORY_STATUS_NO_UPDATE;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    return LLAMA_MEMORY_STATUS_NO_UPDATE;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return mctx->get_status();
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        graph_cache_invalidate();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
            return LLAMA_MEMORY_STATUS_FAILED_COMPUTE;
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t kv_cap = cparams.kv_unified ? cparams.n_ctx : cparams.n_ctx_seq;
        const uint32_t alloc_n_kv = memory->get_n_kv_alloc();
        const uint32_t cur_n_kv = alloc_n_kv > 0 ? alloc_n_kv : kv_cap;
        const uint32_t n_tokens = std::min(cparams.n_ctx, effective_ubatch_for_n_kv(cur_n_kv));
        const uint32_t ec_cap = elastic_compute_cap();
        const uint32_t n_tokens_reserve = (ec_cap > 0 && ec_cap < n_tokens) ? ec_cap : n_tokens;

        auto * gf = graph_reserve(n_tokens_reserve, n_seqs, n_tokens_reserve, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return LLAMA_MEMORY_STATUS_SUCCESS;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && cparams.embeddings_only) {
        return false;
    }

    if (sampler && model.arch == LLM_ARCH_QWEN3 && model.output == nullptr) {
        LLAMA_LOG_WARN("%s: backend sampling not supported when qwen3 model has no output.weight\n", __func__);
        return false;
    }

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

namespace {
// ── 前向探针（诊断，默认关闭）────────────────────────────────────────────────
//
// LLAMA_FW_PROBE=1 时，每一次前向（process_ubatch 返回）打一行：
//
//   [fw] ctx=T|D gtype=N rows=N ms=X moe=X readids=X install=X writeids=X
//
// 各项都是**本次前向的增量**（不是累计值），消费方直接按 rows 分组即可。
//   ctx  T = 目标模型（挂了 MoE slot 运行时），D = 草稿模型
//   rows 批宽：单 token decode = 1，投机验证 = n_max+1，prefill = ubatch 宽
//
// 为什么要它：C_k（k 行前向的真实成本）是判断「多验证一行回不回本」的唯一依据，
// 而 llama-cli 只给整段 eval time，反推要靠拟合。这里直接量，避免拟合误差。
//
// LLAMA_FW_PROBE_SYNC=1 额外在打印前 ggml_backend_sched_synchronize：把「异步提交
// 之后还剩多少 GPU 尾部没被 CPU 侧计时覆盖」也暴露出来。两种口径都测一次做对比。
struct fw_probe_guard {
    bool                    on;
    bool                    do_sync;
    int64_t                 t0;
    llama_moe_slot_runtime * slots;
    const ggml_backend_sched_ptr * sched_ptr;
    int                     rows;
    int                     gtype;
    llama_moe_slot_runtime::counters c0;

    fw_probe_guard(bool on_, bool do_sync_, llama_moe_slot_runtime * slots_,
                   const ggml_backend_sched_ptr * sched_ptr_, int rows_, int gtype_)
        : on(on_), do_sync(do_sync_), t0(on_ ? ggml_time_us() : 0), slots(slots_),
          sched_ptr(sched_ptr_), rows(rows_), gtype(gtype_), c0{} {
        if (on && slots) {
            c0 = slots->counters_snapshot();
        }
    }

    ~fw_probe_guard() {
        if (!on) {
            return;
        }
        if (do_sync && sched_ptr && *sched_ptr) {
            ggml_backend_sched_synchronize(sched_ptr->get());
        }
        const double ms = (ggml_time_us() - t0) / 1000.0;
        if (!slots) {
            fprintf(stderr, "[fw] ctx=D gtype=%d rows=%d ms=%.3f\n", gtype, rows, ms);
            return;
        }
        const auto c1 = slots->counters_snapshot();
        fprintf(stderr,
                "[fw] ctx=T gtype=%d rows=%d ms=%.3f moe=%.3f readids=%.3f install=%.3f writeids=%.3f"
                " miss=%lld mib=%.2f uniq=%lld\n",
                gtype, rows, ms,
                (c1.process  - c0.process)  / 1e6,
                (c1.readids  - c0.readids)  / 1e6,
                (c1.install  - c0.install)  / 1e6,
                (c1.writeids - c0.writeids) / 1e6,
                (long long) (c1.miss  - c0.miss),
                (c1.bytes - c0.bytes) / (1024.0 * 1024.0),
                (long long) (c1.unique - c0.unique));
    }
};
} // namespace

void llama_context::settle_moe_steps(bool drained) {
    if (!moe_slots) {
        return;
    }
    bool any_failed = false;
    moe_step_ledger.settle_ready(drained, [&](llama_moe::step_result & step) {
        const bool committed = step.committed;
        moe_slots->finish_graph_step(step.epoch, committed, step.runtime);
        if (!committed) {
            any_failed = true;
        }
    });
    if (any_failed) {
        // A failed or cancelled step must not leave stale reusable graph state;
        // rebuild cleanly on the next submission.
        graph_cache_invalidate();
    }
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (moe_slots) {
        moe_slots->ensure_unparked();
        if (moe_step_ledger.size() == moe_step_ledger.capacity()) {
            // Drain only the backend scheduler + FIFO step ledger here; calling
            // this->synchronize() mid-decode would flush n_queued_tokens / t_p_eval_us.
            sync_backends_no_perf();
        }
    }
    ubatch_graph_submitted = false;
    if (memory) {
        if (memory->is_evicted() && !memory->ensure_buffers()) {
            LLAMA_LOG_ERROR("%s: failed to reallocate evicted memory buffers\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
    }
    // 前向探针：见上面 fw_probe_guard 的说明。默认关闭，零开销。
    fw_probe_guard fw_guard(runtime_cfg.fw_probe, runtime_cfg.fw_probe_sync, moe_slots.get(), &sched,
                            (int) ubatch.n_tokens, (int) gtype);

    llama_kv_cache * stream_kv = get_attn_kv_cache();
    const bool kv_streaming_now = stream_kv && stream_kv->is_flash_streaming();
    const uint32_t stream_n_live_before = kv_streaming_now ? stream_kv->get_used_cells_max_p1() : 0;

    if (mctx) {
        // A multi-ubatch prompt can change KV backing at every apply().
        // Settle the preceding graph without flushing the decode perf counters.
        if (runtime_cfg.unified_window_mib) {
            if (!sync_backends_no_perf()) {
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
        } else if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
            if (moe_slots) {
                settle_moe_steps(true);
            }
        }
        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }

    // KV pages and (for media) the vision encoder may have consumed headroom
    // since the last pressure poll. Reclaim only before the layout epoch check,
    // while no graph or prefetch for this ubatch can reference the old slots.
    if (moe_slots && moe_slots->prefill_reclaim_bytes((int32_t) ubatch.n_tokens) > 0 &&
        sync_backends_no_perf()) {
        moe_slots->reclaim_for_prefill((int32_t) ubatch.n_tokens);
    }

    // Elastic HTP compute buffer: keep only a small (~256-token) permanent compute
    // buffer at idle/decode, temporarily borrowing shrinkable chunk_paging slabs
    // during wide prefill bursts (including 32K-128K adaptive-ubatch QSA prefill)
    // and reclaiming the large compute buffer once inference returns to decode/short bursts.
    const uint32_t ec_cap = elastic_compute_cap();
    if (ec_cap > 0) {
        const uint32_t cur_n_kv = memory ? memory->get_n_kv_alloc() : cparams.n_ctx_seq;
        const bool wide_compute = is_wide_elastic_compute(ubatch.n_tokens, cur_n_kv);
        if (wide_compute && !elastic_compute_grown) {
            sync_backends_no_perf();
            // Lend growth chunks from chunk_paging so wide prefill bursts stay within budget
            // without permanently bloating the decode HTP compute buffer.
            if (moe_slots && moe_slots->chunk_paging_enabled()) {
                const uint32_t eff_tok = std::max(ubatch.n_tokens, ec_cap);
                const uint64_t bytes_per_tok = eff_tok > 256 ? 650000ULL : 980000ULL;
                const size_t extra_bytes = (eff_tok > ec_cap)
                    ? (size_t) (eff_tok - ec_cap) * bytes_per_tok
                    : 0;
                elastic_compute_lent_bytes = (extra_bytes > 0 && moe_slots->should_lend_for_elastic_compute(extra_bytes))
                    ? moe_slots->release_window_slabs(extra_bytes)
                    : 0;
            } else {
                elastic_compute_lent_bytes = 0;
            }
            elastic_compute_grown = true;
            LLAMA_LOG_INFO("%s: elastic compute grow for n_tokens=%u n_kv=%u (cap=%u, lent %.1f MiB from chunk_paging)\n",
                    __func__, ubatch.n_tokens, cur_n_kv, ec_cap, elastic_compute_lent_bytes / (1024.0 * 1024.0));
        } else if (elastic_compute_grown && !wide_compute && ubatch.n_tokens < 64u) {
            shrink_elastic_compute("decode/short", /*restore_chunks=*/true);
        }
    }

    // Price each microbatch after KV apply and elastic compute transfers.
    // A short tail may have just returned several chunks to the Ready pager.
    // Do this before testing the graph layout or priming the first layer.
    const auto admit_window = [&]() {
        if (!mctx || !runtime_cfg.unified_window_mib) return true;
        const auto * hybrid = static_cast<const llama_memory_hybrid_idx_context *>(mctx);
        const auto stage = kv_streaming_now ? stream_kv->unified_staging_tokens(
                stream_n_live_before, runtime_cfg.kv_offload_qsa_min_tokens, hybrid->get_idx()->get_n_kv()) : 0;
        if (moe_slots->unified_window_step(size_t(runtime_cfg.unified_headroom_mib) << 20,
                                           ubatch, hybrid->get_attn(), stage, last_unified_window_shortfall)) return true;
        ret = GGML_STATUS_FAILED;
        return false;
    };
    if (!admit_window()) return nullptr;

    // Single unified layout-epoch guard: catches any scheduler reallocation, KV/RS
    // buffer resize/eviction, MoE window change, Flash KV mode switch, or elastic
    // compute grow/shrink even if no manual invalidation ran at the transition site.
    const llama_graph_layout_epoch cur_epoch = current_layout_epoch();
    if (cur_epoch != last_layout_epoch) {
        graph_cache_invalidate();
        last_layout_epoch = cur_epoch;
    }

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    // The Flash KV top-k callback splits the graph before TOP_K_MASK. Use the
    // pre-apply history for both graph selection and the streamer's B2 decision.
    const bool qsa_stream_topk = kv_streaming_now && ubatch.n_tokens > 0 &&
            stream_n_live_before > runtime_cfg.kv_offload_qsa_min_tokens;
    auto ubatch_graph_params = [&](llm_graph_result * result) {
        auto params = graph_params(result, ubatch, mctx, gtype);
        params.cparams.qsa_stream_topk = qsa_stream_topk;
        return params;
    };
    const auto gparams_probe = ubatch_graph_params(graph_cache[active_graph_slot].res.get());

    int hit_idx = -1;
    if (!graph_reuse_disable) {
        if (graph_cache[active_graph_slot].valid &&
            graph_cache[active_graph_slot].layout_epoch == cur_epoch &&
            graph_cache[active_graph_slot].res->can_reuse(gparams_probe)) {
            hit_idx = active_graph_slot;
        } else if (graph_cache.size() > 1) {
            for (int i = 0; i < (int) graph_cache.size(); ++i) {
                if (i == active_graph_slot) {
                    continue;
                }
                auto & e = graph_cache[i];
                if (e.valid && e.layout_epoch == cur_epoch && e.res->can_reuse(gparams_probe)) {
                    hit_idx = i;
                    break;
                }
            }
        }
    }

    llm_graph_result * res = nullptr;
    bool cache_miss_kicked_l0 = false;
    if (hit_idx >= 0) {
        //LLAMA_LOG_DEBUG("%s: reusing cached graph slot %d\n", __func__, hit_idx);
        if (hit_idx != active_graph_slot) {
            graph_cache_activate(hit_idx);
        } else if (cparams.pipeline_parallel) {
            // with pipeline parallelism, the previous graph_compute_async may still be running
            // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
            // that the previous compute is still reading.
            ggml_backend_sched_synchronize(sched.get());
            if (moe_slots) {
                settle_moe_steps(true);
            }
        }
        res = graph_cache[hit_idx].res.get();
        graph_cache[hit_idx].last_used = ++graph_cache_tick;
        n_reused++;
    } else {
        int target_idx = 0;
        const bool can_multi_cache = llama_context_runtime_config::can_use_multi_graph_cache(
            graph_reuse_disable, graph_cache_cap, ubatch.n_tokens);

        if (can_multi_cache) {
            // Slots 1..graph_cache_cap-1 cache decode/draft/duplex graphs (n_tokens <= 128)
            // so wide prefill (slot 0) never evicts hot small/medium graphs and each slot
            // only retains bounded scheduler metadata while sharing the single compute buffer.
            int empty_idx = -1;
            int lru_idx   = -1;
            uint64_t lru_tick = UINT64_MAX;
            for (int i = 1; i < (int) graph_cache.size(); ++i) {
                auto & e = graph_cache[i];
                if (!e.valid || e.layout_epoch != cur_epoch) {
                    empty_idx = i;
                    break;
                }
                if (e.last_used < lru_tick) {
                    lru_tick = e.last_used;
                    lru_idx  = i;
                }
            }
            if (empty_idx >= 0) {
                target_idx = empty_idx;
            } else if ((int) graph_cache.size() < graph_cache_cap) {
                const size_t n_copies = (size_t) std::max(1, ggml_backend_sched_get_n_copies(sched.get()));
                ggml_backend_sched_graph_slot_t new_slot =
                    ggml_backend_sched_slot_new(sched.get(), 4u * 1024u * 1024u * n_copies);
                if (new_slot != nullptr) {
                    graph_cache_entry entry;
                    entry.res.reset(new llm_graph_result(graph_cache_max_nodes));
                    entry.sched_slot   = new_slot;
                    entry.layout_epoch = {};
                    entry.last_used    = 0;
                    entry.valid        = false;
                    target_idx = (int) graph_cache.size();
                    graph_cache.push_back(std::move(entry));
                } else {
                    target_idx = (lru_idx >= 0) ? lru_idx : 0;
                }
            } else {
                target_idx = (lru_idx >= 0) ? lru_idx : 0;
            }
        }

        for (int pass = 0; ; ++pass) {
            graph_cache_activate(target_idx);
            res = graph_cache[target_idx].res.get();
            graph_cache[target_idx].valid = false;

            const auto gparams = ubatch_graph_params(res);

            if (res->has_residual_proj() && sched) {
                ggml_backend_sched_synchronize(sched.get());
            }
            res->reset();

            ggml_backend_sched_reset(sched.get());
            ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

            //const auto t_start_us = ggml_time_us();

            ggml_cgraph * gf = nullptr;
            q4rsdump::begin_graph();
            {
                q4gdnstate::graph_binding capture_binding(this);
                gf = model.build_graph(gparams);
            }

            //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

            if (!gf) {
                LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
                if (elastic_compute_grown) {
                    shrink_elastic_compute("build_graph_failed", /*restore_chunks=*/true);
                }
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }

            if (backend_cpu != nullptr && model.hparams.dflash_selector_rank > 0 && runtime_cfg.q4_dflash_sel_cpu) {
                const int n_nodes = ggml_graph_n_nodes(gf);
                for (int i = 0; i < n_nodes; ++i) {
                    ggml_tensor * node = ggml_graph_node(gf, i);
                    if (node->view_src == nullptr &&
                        strncmp(node->name, "q4_sel_cpu/", 11) == 0 &&
                        ggml_backend_supports_op(backend_cpu, node)) {
                        ggml_backend_sched_set_tensor_backend(sched.get(), node, backend_cpu);
                    }
                }
            }

            if (moe_slots && moe_slots->prefill_adaptive_io_enabled() &&
                (ubatch.n_tokens >= 192 || (ubatch.n_tokens >= 24 && moe_slots->has_prefill_l0_mask()))) {
                // Overlap Layer 0 delta-chunk allocation + UFS prefetch with sched_alloc_graph
                // and input upload (safe because model.build_graph already finished).
                moe_slots->prefetch_first_layer((int) ubatch.n_tokens);
                cache_miss_kicked_l0 = true;
            }

            if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
                if (cache_miss_kicked_l0 && moe_slots) {
                    moe_slots->cancel_first_layer_prefetch();
                }
                if (elastic_compute_grown) {
                    shrink_elastic_compute("alloc_graph_failed", /*restore_chunks=*/true);
                }
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }

            // The elastic loan estimates only the extra rows above the cap.
            // Long-context attention scratch can cost much more. Check the
            // actual headroom after allocation, before binding any inputs.
            // At most one rebuild is allowed. Never reapply mctx or replay a
            // submitted graph, even when the OS does not return the memory.
            if (pass != 0 || !elastic_compute_grown || !moe_slots ||
                moe_slots->prefill_reclaim_bytes((int32_t) ubatch.n_tokens) == 0 ||
                !sync_backends_no_perf()) {
                break;
            }
            if (cache_miss_kicked_l0) {
                moe_slots->cancel_first_layer_prefetch();
                cache_miss_kicked_l0 = false;
            }
            if (moe_slots->reclaim_for_prefill((int32_t) ubatch.n_tokens) == 0) {
                break;
            }
            // Dropped chunk mappings can invalidate views captured during
            // build_graph. Retain the scheduler arena and rebuild the views.
            graph_cache_invalidate();
            // Reclaim may also have changed the required prefill bank size.
            // Reprice the same rows without reapplying the memory context.
            if (!admit_window()) return nullptr;
        }

        const llama_graph_layout_epoch post_epoch = current_layout_epoch();
        if (post_epoch != cur_epoch) {
            // Underlying galloc buffer or layout epoch changed; invalidate all other cached slots.
            for (int i = 0; i < (int) graph_cache.size(); ++i) {
                if (i != target_idx) {
                    graph_cache[i].valid        = false;
                    graph_cache[i].layout_epoch = {};
                }
            }
        }
        graph_cache[target_idx].layout_epoch = post_epoch;
        graph_cache[target_idx].last_used    = ++graph_cache_tick;
        graph_cache[target_idx].valid        = true;
        last_layout_epoch                    = post_epoch;
    }

    // set the input data for the input tensors
    {
        if (mctx && runtime_cfg.unified_window_mib) {
            // The adaptive cache-miss path may already have primed the
            // first layer. From here on use the normal decode failure path.
            mctx->commit_apply();
            moe_slots->engram_finish_admission(true);
        }
        // Early-kick Layer 0 MoE prefill prefetch before PLE/input upload & Layer 0 attention
        // (covers graph-cache hits; cache misses already kicked before sched_alloc_graph when adaptive).
        // At >=192 tokens (192*8 = 1536 activations across 256 experts -> >99% coverage),
        // prefetching Layer 0 immediately overlaps UFS reads with PLE + Layer 0 attention.
        // At 24..191 tokens (e.g. duplex audio/video prefill), kick only when a prior Layer 0
        // expert mask is available so we prefetch focused hot experts without loading all 256.
        if (moe_slots && !cache_miss_kicked_l0 &&
            (ubatch.n_tokens >= 192 || (ubatch.n_tokens >= 24 && moe_slots->has_prefill_l0_mask()))) {
            moe_slots->prefetch_first_layer((int) ubatch.n_tokens);
        }
        if (moe_slots) {
            static_assert(sizeof(llama_token) == sizeof(int32_t) && sizeof(llama_pos) == sizeof(int32_t),
                          "llama_token and llama_pos must match int32_t");
            const bool single_seq = (ubatch.n_seqs == 1 && ubatch.n_seqs_unq == 1);
            const int32_t seq_id  = (single_seq && ubatch.seq_id_unq) ? (int32_t) ubatch.seq_id_unq[0] : -1;
            moe_slots->begin_ubatch(ubatch.token, ubatch.pos, (int32_t) ubatch.n_tokens, single_seq, seq_id);
        }
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // Optional plane-3 lifetime check (LLAMA_Q4_RS_DUMP=1): compare the
    // rollback row seq_rm() selected against its current contents before this
    // graph can touch it.  No-op when the env gate is off.
    q4rsdump::check_pending("pre_compute");

    ggml_backend_sched_eval_callback active_cb = cparams.cb_eval;
    void * active_cb_ud = cparams.cb_eval_user_data;

    bool q4_fence_override = false;
    if (model.arch == LLM_ARCH_QWEN4EXP && cparams.cb_eval == q4_target_split_fence) {
        const int mode     = runtime_cfg.q4_target_sync_scope;
        const int ple_mode = runtime_cfg.qwen4_ple_hoist;
        const int64_t ple_rows_total = (int64_t) model.hparams.ple_n_heads * ubatch.n_tokens;
        const bool ple_hoisted = (ple_mode == 2) || (ple_mode == 1 && ple_rows_total <= 256);
        // Unguarded narrow decode assumes PLE GET_ROWS is hoisted into Split 0;
        // if PLE stays at Layer 1 (e.g. LLAMA_QWEN4_PLE_HOIST=0 or >256 rows), keep the fence.
        const bool guarded = !ple_hoisted || !((mode == 1 && ubatch.n_tokens <= 4) ||
                               (mode == 2 && ubatch.n_tokens == 4) ||
                               (mode == 3 && ubatch.n_tokens <= 8));
        // Set this for every graph, including reuse and transitions back to
        // wide prefill. Keep cparams (and all non-automatic callbacks) intact.
        active_cb = guarded ? cparams.cb_eval : nullptr;
        q4_fence_override = true;
        if (!runtime_cfg.q4_target_sync_dir.empty()) {
            const char * dir = runtime_cfg.q4_target_sync_dir.c_str();
            char path[1024];const int n = std::snprintf(path,sizeof(path),"%s/q4-target-sync.jsonl",dir);
            if (n < 0 || size_t(n) >= sizeof(path)) throw std::runtime_error("target sync trace path too long");
            FILE * f = std::fopen(path,"a");
            if (!f) throw std::runtime_error("target sync trace open failed");
            const int count=std::fprintf(f,"{\"tokens\":%u,\"mode\":%d,\"guarded\":%s,\"automatic_guard\":true,\"time_ms\":%lld}\n",
                (unsigned int)ubatch.n_tokens,mode,guarded?"true":"false",(long long)(ggml_time_us()/1000));
            const int closed=std::fclose(f);
            if(count<0 || closed!=0)throw std::runtime_error("target sync trace write failed");
        }
    }

    struct kv_stream_cb_ctx {
        llama_kv_cache *                 kv      = nullptr;
        ggml_backend_sched_eval_callback prev_cb = nullptr;
        void *                           prev_ud = nullptr;
        llama_moe::step_result *         step    = nullptr;
    };
    struct kv_stream_hook_guard {
        ggml_backend_sched_t             sched   = nullptr;
        llama_kv_cache *                 kv      = nullptr;
        ggml_backend_sched_eval_callback prev_cb = nullptr;
        void *                           prev_ud = nullptr;
        bool                             active  = false;

        void install(ggml_backend_sched_t s, llama_kv_cache * k,
                     ggml_backend_sched_eval_callback cb, void * cb_ud,
                     ggml_backend_sched_eval_callback old_cb, void * old_ud) {
            sched   = s;
            kv      = k;
            prev_cb = old_cb;
            prev_ud = old_ud;
            ggml_backend_sched_set_eval_callback(sched, cb, cb_ud);
            active  = true;
        }

        void release() {
            if (active) {
                if (kv) {
                    kv->stream_end_ubatch();
                }
                if (sched) {
                    ggml_backend_sched_set_eval_callback(sched, prev_cb, prev_ud);
                }
                active = false;
            }
        }

        ~kv_stream_hook_guard() {
            release();
        }
    };
    auto kv_stream_eval_cb = [](ggml_tensor * t, bool ask, void * ud) -> bool {
        auto parse_layer_suffix = [](const char * s, int32_t & out_il) -> bool {
            if (!s || *s < '0' || *s > '9') {
                return false;
            }
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s || *end != '\0' || v < 0 || v > std::numeric_limits<int32_t>::max()) {
                return false;
            }
            out_il = (int32_t) v;
            return true;
        };
        auto * ctx = static_cast<kv_stream_cb_ctx *>(ud);
        auto finish_answer = [&](bool result, bool kv_failure = false) {
            if (!ctx || !ctx->step) {
                return result;
            }
            return ctx->step->note_eval(ask, result, kv_failure ||
                    (!result && ctx->kv && ctx->kv->stream_has_io_error()));
        };
        if (ctx && ctx->kv && ctx->kv->stream_has_io_error()) {
            return finish_answer(false, true);
        }
        if (t && ctx && ctx->kv) {
            int32_t il = -1;
            if (std::strncmp(t->name, "Qcur-", 5) == 0 && parse_layer_suffix(t->name + 5, il)) {
                if (ctx->kv->has_layer_id(il) && !ctx->kv->stream_is_b2_layer(il) && !ctx->kv->stream_is_pre_done(il)) {
                    if (ask) {
                        return true;
                    }
                    if (!ctx->kv->stream_on_pre_attn(il)) {
                        return finish_answer(false, true);
                    }
                    if (ctx->prev_cb && ctx->prev_cb(t, true, ctx->prev_ud)) {
                        return finish_answer(ctx->prev_cb(t, false, ctx->prev_ud));
                    }
                    return finish_answer(true);
                }
            } else if (std::strncmp(t->name, "indexer_top_k-", 14) == 0 && parse_layer_suffix(t->name + 14, il)) {
                if (ctx->kv->stream_is_b2_layer(il)) {
                    if (ask) {
                        return true;
                    }
                    if (!ctx->kv->stream_on_qsa_topk(il, t)) {
                        return finish_answer(false, true);
                    }
                    if (ctx->prev_cb && ctx->prev_cb(t, true, ctx->prev_ud)) {
                        return finish_answer(ctx->prev_cb(t, false, ctx->prev_ud));
                    }
                    return finish_answer(true);
                }
            } else if ((std::strncmp(t->name, "kqv_out-", 8) == 0 && parse_layer_suffix(t->name + 8, il)) ||
                       (std::strncmp(t->name, "attn_pregate-", 13) == 0 && parse_layer_suffix(t->name + 13, il))) {
                if (ctx->kv->has_layer_id(il) && !ctx->kv->stream_is_post_done(il)) {
                    if (ask) {
                        return true;
                    }
                    if (!ctx->kv->stream_on_post_attn(il)) {
                        return finish_answer(false, true);
                    }
                    if (ctx->prev_cb && ctx->prev_cb(t, true, ctx->prev_ud)) {
                        return finish_answer(ctx->prev_cb(t, false, ctx->prev_ud));
                    }
                    return finish_answer(true);
                }
            }
        }
        return finish_answer(ctx && ctx->prev_cb ? ctx->prev_cb(t, ask, ctx->prev_ud) : false);
    };

    bool streaming = false;
    if (kv_streaming_now && mctx) {
        const llama_kv_cache::slot_info * sinfo_ptr = nullptr;
        if (auto * mhyb = dynamic_cast<llama_memory_hybrid_context *>(mctx)) {
            if (mhyb->get_attn()) {
                sinfo_ptr = &mhyb->get_attn()->get_current_sinfo();
            }
        } else if (auto * mkv = dynamic_cast<llama_kv_cache_context *>(mctx)) {
            sinfo_ptr = &mkv->get_current_sinfo();
        }
        if (sinfo_ptr) {
            stream_kv->stream_begin_ubatch(*sinfo_ptr, stream_n_live_before, res->get_gf(),
                    ubatch.n_tokens, qsa_stream_topk, model.hparams);
            if (stream_kv->stream_has_io_error()) {
                stream_kv->stream_end_ubatch();
                LLAMA_LOG_ERROR("%s: failed to initialize Flash KV stream for ubatch\n", __func__);
                if (moe_slots) {
                    moe_slots->cancel_first_layer_prefetch();
                }
                if (elastic_compute_grown) {
                    shrink_elastic_compute("stream_begin_failed", /*restore_chunks=*/true);
                }
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            streaming = true;
        }
    }

    // Retain the native asynchronous path when neither streaming nor an eval
    // callback is active (wrapping an absent callback would force ggml to sync).
    auto * step = moe_slots ? moe_step_ledger.begin() : nullptr;
    GGML_ASSERT(!moe_slots || step != nullptr);
    kv_stream_cb_ctx stream_cb_ctx{ streaming ? stream_kv : nullptr, active_cb, active_cb_ud, step };
    kv_stream_hook_guard stream_guard;
    if (streaming || (step && active_cb)) {
        stream_guard.install(sched.get(), stream_cb_ctx.kv, kv_stream_eval_cb, &stream_cb_ctx, active_cb, active_cb_ud);
    } else if (q4_fence_override) {
        ggml_backend_sched_set_eval_callback(sched.get(), active_cb, active_cb_ud);
    }

    // RAII unwind guard: if begin_graph_step() or graph_compute() throws,
    // drain the scheduler, release Stage-2 decode_active, discard deferred
    // split-worker state, and settle the step as failed so nothing leaks.
    struct moe_step_unwind_guard {
        llama_context *          ctx    = nullptr;
        llama_moe::step_result * step   = nullptr;
        kv_stream_hook_guard *   guard  = nullptr;
        bool                     stage2 = false;
        bool                     active = false;

        ~moe_step_unwind_guard() noexcept {
            if (!active || !ctx || !step) {
                return;
            }
            try {
                if (guard) {
                    guard->release();
                }
                if (ctx->sched) {
                    ggml_backend_sched_synchronize(ctx->sched.get());
                }
                if (ctx->moe_slots) {
                    ctx->moe_slots->discard_deferred();
                    if (stage2) {
                        ctx->moe_slots->end_stage2_step(false);
                    }
                    ctx->moe_slots->capture_step_state(step->runtime);
                }
                step->fail(llama_moe::step_failure::STEP_FAILURE_REQUIRED_IO);
                step->note_completed();
                ctx->settle_moe_steps(true);
            } catch (...) {
                // Never throw from a destructor during stack unwinding.
            }
        }
    };
    moe_step_unwind_guard step_unwind{ this, step, &stream_guard, false, step != nullptr };

    const bool moe_stage2_step = step && moe_slots->begin_graph_step(step->epoch, (int) ubatch.n_tokens);
    step_unwind.stage2 = moe_stage2_step;
    // from here on the graph may write the recurrent state rows in place
    ubatch_graph_submitted = true;
    auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    bool drained = status != GGML_STATUS_SUCCESS;
    if (moe_stage2_step && !drained) {
        ggml_backend_sched_synchronize(sched.get());
        drained = true;
    }
    const bool callback_sync = stream_guard.active;
    stream_guard.release();
    const bool stream_err = streaming && stream_kv->stream_has_io_error();
    const bool moe_step_err = moe_slots && moe_slots->has_step_error();
    if (moe_step_err) {
        const auto message = moe_slots->step_error_message();
        last_moe_prefill_error = llama_parse_moe_prefill_error(message);
        LLAMA_LOG_ERROR("%s: MoE slot runtime reported step error: %s\n", __func__, message.c_str());
    }
    if (step) {
        step->note_submitted(status);
        if (stream_err) {
            step->fail(llama_moe::step_failure::STEP_FAILURE_KV_STREAM);
        }
        if (moe_step_err) {
            step->fail(llama_moe::step_failure::STEP_FAILURE_REQUIRED_IO);
        }
        if (status == GGML_STATUS_SUCCESS) {
            if (step->failed()) {
                status = GGML_STATUS_FAILED;
            } else if (step->cancelled()) {
                status = GGML_STATUS_ABORTED;
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            if (!drained) {
                ggml_backend_sched_synchronize(sched.get());
                drained = true;
            }
            // Also discard deferred split-worker state when eval callback cancel
            // or KV stream failure flipped status after graph_compute returned SUCCESS.
            moe_slots->discard_deferred();
        }
        if (moe_stage2_step) {
            moe_slots->end_stage2_step(status == GGML_STATUS_SUCCESS);
            step_unwind.stage2 = false;
        }
        moe_slots->capture_step_state(step->runtime);
        if (drained || callback_sync || (backends.size() == 1 && backends.front().get() == backend_cpu)) {
            step->note_completed();
            settle_moe_steps(drained);
        }
        step_unwind.active = false;
    } else if (moe_step_err && status == GGML_STATUS_SUCCESS) {
        status = GGML_STATUS_FAILED;
    }
    if (status != GGML_STATUS_SUCCESS || stream_err || moe_step_err) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d (stream_err=%d moe_err=%d)\n",
                __func__, status, stream_err ? 1 : 0, moe_step_err ? 1 : 0);
        if (elastic_compute_grown) {
            shrink_elastic_compute("graph_compute_failed", /*restore_chunks=*/true);
        }
        ret = (stream_err || moe_step_err) ? GGML_STATUS_FAILED : status;
        return nullptr;
    }

    if (mctx) {
        mctx->on_compute_success();
    }

    // Optional rollback snapshot readback (LLAMA_Q4_RS_DUMP=1).  The graph is
    // submitted asynchronously, so sync before reading the cache planes back.
    if (q4rsdump::enabled()) {
        ggml_backend_sched_synchronize(sched.get());
        if (moe_slots) {
            settle_moe_steps(true);
        }
        q4rsdump::after_compute();
    }

    if (q4gdnstate::needs_readback(this)) {
        ggml_backend_sched_synchronize(sched.get());
        if (moe_slots) {
            settle_moe_steps(true);
        }
        q4gdnstate::after_compute(this, ubatch.n_tokens, ubatch.pos ? ubatch.pos[0] : -1);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
    dflash_sel.valid = false;
    dspark_sl.valid  = false;
    greedy_argmax.valid = false;

    // MTP hook batches carry both token (next-token id) and embd (h_pre_norm row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (model.arch == LLM_ARCH_QWEN3 && model.output == nullptr &&
        !(cparams.embeddings || (cparams.embeddings_masked && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE))) {
        LLAMA_LOG_ERROR("%s: qwen3 model has no output.weight; enable embeddings/hidden-state extraction\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    // a DFlash draft is fed raw concatenated target features rather than token embeddings,
    // so its embd rows are n_embd_inp_enc() wide instead of n_embd_inp()
    const int64_t n_embd = model.arch == LLM_ARCH_DFLASH && batch_inp.embd
                         ? hparams.n_embd_inp_enc()
                         : hparams.n_embd_inp();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();

    if (!ensure_kv_resident_from_idle_offload()) {
        LLAMA_LOG_ERROR("%s: failed to restore idle-offloaded KV state before encode\n", __func__);
        return -2;
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:
                LLAMA_LOG_ERROR("%s: process_ubatch returned null result with GGML_STATUS_SUCCESS\n", __func__);
                return -3;
        }
        return -3;
    }

    auto * t_logits        = res->get_logits();
    auto * t_embd          = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_pre_norm    = cparams.embeddings_pre_norm ? res->get_h_pre_norm() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    LLAMA_LOG_ERROR("%s: unknown pooling type\n", __func__);
                    return -1;
                }
        }
    }

    // extract pre-norm embeddings (hidden state before the final output norm)
    if (embd_pre_norm.data && t_h_pre_norm && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_pre_norm);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_pre_norm.size);
        ggml_backend_tensor_get_async(backend_h, t_h_pre_norm, embd_pre_norm.data, 0, n_tokens*n_embd*sizeof(float));
        embd_pre_norm_valid = true;
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

void llama_context::unified_begin_prompt() {
    if (runtime_cfg.unified_window_mib) {
        last_unified_window_shortfall = 0;
        moe_slots->engram_begin_turn();
    }
}

int llama_context::decode(const llama_batch & batch_inp) {
    return decode(batch_inp, nullptr, nullptr);
}

int llama_context::decode(const llama_batch & batch_inp, llama_decode_progress_callback callback, void * data, int prompt_phase) {
    const bool prompt = runtime_cfg.unified_window_mib && (prompt_phase < 0 ? batch_inp.n_tokens > 1 : prompt_phase != 0);
    last_moe_prefill_error = {};
    if (runtime_cfg.unified_window_mib) last_unified_window_shortfall = 0;
    // MTP hook batches carry both token (next-token id) and embd (h_pre_norm row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    // Consume any one-shot armed tree-verify topology at entry before any early return
    // so an error or encode() fallback can never leak it into a subsequent decode().
    decode_tree_verify armed_tree;
    decode_consume_tree_verify(armed_tree);

    if (!memory) {
        LLAMA_LOG_DEBUG("decode: cannot decode batches with this context (calling encode() instead)\n");
        return encode(batch_inp);
    }

    dflash_sel.valid = false;
    dspark_sl.valid  = false;
    greedy_argmax.valid = false;

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("decode: n_tokens == 0\n");
        return -1;
    }

    // A failed/cancelled decode must not leave a pending aux upload or stale readback behind.
    struct aux_decode_guard {
        llama_context * ctx;
        bool ok = false;
        ~aux_decode_guard() {
            if (!ok) {
                ctx->aux_decode_abort();
                ctx->dflash_sel.valid = false;
                ctx->dspark_sl.valid  = false;
                ctx->greedy_argmax.valid = false;
            }
        }
    } aux_guard{this};

    if (runtime_cfg.unified_window_mib) {
        synchronize();
        moe_slots->engram_barrier(prompt, false);
    }
    const int ret = decode_run(batch_inp, armed_tree, callback, data);
    if (ret == 0) {
        aux_guard.ok = true;
        if (runtime_cfg.unified_window_mib && !prompt) {
            moe_slots->engram_barrier(false, true);
        }
        decode_tick_paging();
    }
    return ret;
}

void llama_context::decode_consume_tree_verify(decode_tree_verify & armed) {
    armed.n_nodes = tree_verify_n_nodes;
    std::memcpy(armed.parent, tree_verify_parent, sizeof(armed.parent));
    tree_verify_n_nodes = 0;
    if (balloc) {
        balloc->set_tree_parent(nullptr, 0);
    }
}

int llama_context::decode_apply_tree_verify(const decode_tree_verify & armed, const llama_batch & batch_inp) {
    if (armed.n_nodes == 0) {
        return 0;
    }

    const uint8_t armed_tree_n = armed.n_nodes;

    if (!llama_model_supports_tree_verify(&model)) {
        LLAMA_LOG_ERROR("decode: tree verify is not supported by this model architecture\n");
        return -1;
    }
    if (batch_inp.n_tokens != (int32_t) armed_tree_n) {
        LLAMA_LOG_ERROR("decode: tree verify armed for %u nodes, but batch has %d tokens\n",
                (unsigned) armed_tree_n, batch_inp.n_tokens);
        return -1;
    }
    if ((uint32_t) armed_tree_n > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("decode: tree verify armed for %u nodes exceeds n_ubatch=%u\n",
                (unsigned) armed_tree_n, cparams.n_ubatch);
        return -1;
    }
    if ((llama_model_is_recurrent(&model) || llama_model_is_hybrid(&model)) &&
            is_deferred_gdn_commit()) {
        LLAMA_LOG_ERROR("decode: tree verify is incompatible with LLAMA_GDN_DEFERRED_COMMIT=1\n");
        return -1;
    }
    if ((llama_model_is_recurrent(&model) || llama_model_is_hybrid(&model)) &&
            (uint32_t) armed_tree_n > cparams.n_rs_seq + 1u) {
        LLAMA_LOG_ERROR("decode: hybrid/recurrent tree verify armed for %u nodes exceeds n_rs_seq+1=%u\n",
                (unsigned) armed_tree_n, cparams.n_rs_seq + 1u);
        return -1;
    }
    if (batch_inp.n_seq_id != nullptr || batch_inp.seq_id != nullptr) {
        if (batch_inp.n_seq_id == nullptr || batch_inp.seq_id == nullptr) {
            LLAMA_LOG_ERROR("decode: single-sequence tree verify requires both n_seq_id and seq_id (or neither)\n");
            return -1;
        }
        llama_seq_id seq0 = 0;
        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.n_seq_id[i] != 1 || batch_inp.seq_id[i] == nullptr) {
                LLAMA_LOG_ERROR("decode: single-sequence tree verify requires n_seq_id[i]==1 and non-null seq_id[i]\n");
                return -1;
            }
            if (i == 0) {
                seq0 = batch_inp.seq_id[0][0];
            } else if (batch_inp.seq_id[i][0] != seq0) {
                LLAMA_LOG_ERROR("decode: single-sequence tree verify requires identical seq_id across all nodes\n");
                return -1;
            }
        }
    }
    balloc->set_tree_parent(armed.parent, armed_tree_n);
    return 0;
}

int llama_context::decode_prepare_input(const llama_batch & batch_inp, const decode_tree_verify & armed, decode_batch_info & info) {
    if (model.arch == LLM_ARCH_QWEN3 && model.output == nullptr &&
        !(cparams.embeddings || (cparams.embeddings_masked && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE))) {
        LLAMA_LOG_ERROR("decode: qwen3 model has no output.weight; enable embeddings/hidden-state extraction\n");
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_embd = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP
        ? hparams.n_embd_out()
        : (model.arch == LLM_ARCH_DFLASH && batch_inp.embd && dflash_fused_inject
            ? hparams.n_embd_inp_enc()
            : hparams.n_embd_inp());

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    if (decode_apply_tree_verify(armed, batch_inp) != 0) {
        return -1;
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("decode: failed to initialize batch\n");
        return -1;
    }

    // PLE hashes previous tokens, which are ambiguous for an input shared across sequences.
    if (hparams.ple_n_heads > 0 && balloc->has_coupled_sequences()) {
        LLAMA_LOG_ERROR("decode: PLE does not support tokens shared by multiple sequences\n");
        return -1;
    }

    // Only inspect sequence rows after the allocator validates them and fills implicit ids.
    if (has_samplers && batch_inp.logits) {
        const auto & batch = balloc->get_batch();
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            // Embeddings expand the allocator's output mask, not the caller's sampling requests.
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("decode: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("decode: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();
    output_swaps.clear();

    info.n_tokens_all  = n_tokens_all;
    info.n_outputs_all = n_outputs_all;
    info.has_samplers  = has_samplers;
    return 0;
}

int llama_context::decode_prepare_memory(const llama_batch & batch_inp, uint32_t n_tokens_all, std::unique_ptr<llama_memory_context_i> & mctx) {
    if (!ensure_kv_resident_from_idle_offload()) {
        LLAMA_LOG_ERROR("decode: failed to restore idle-offloaded KV state before decode\n");
        return -2;
    }

    if (memory && memory->is_evicted()) {
        if (!memory->ensure_buffers()) {
            LLAMA_LOG_ERROR("decode: failed to reallocate evicted memory buffers before decode\n");
            return -2;
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
    }

    maybe_auto_enable_kv_streaming();

    sched_reserve();

    bool did_optimize = false;

    // Do not consume tokens with stale K data after a failed shift.
    if (llama_memory_status_is_fail(memory_update_status(false))) {
        return -2;
    }

    const uint32_t est_n_kv = estimate_upcoming_n_kv(batch_inp, n_tokens_all);
    const uint32_t eff_n_ubatch = effective_ubatch_for_n_kv(est_n_kv);
    if (eff_n_ubatch != last_effective_ubatch && eff_n_ubatch < cparams.n_ubatch) {
        LLAMA_LOG_INFO("decode: long-context adaptive ubatch %u -> %u (est_n_kv=%u, n_ctx=%u)\n",
                cparams.n_ubatch, eff_n_ubatch, est_n_kv, cparams.n_ctx_seq);
    }
    last_effective_ubatch = eff_n_ubatch;

    while (true) {
        mctx = memory->init_batch(*balloc, eff_n_ubatch, cparams.embeddings);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("decode: unexpected memory context status: %d\n", mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        const auto status = memory_update_status(true);
                        if (llama_memory_status_is_fail(status)) {
                            return -2;
                        }
                        if (status == LLAMA_MEMORY_STATUS_SUCCESS) {
                            LLAMA_LOG_DEBUG("decode: retrying batch size %d after cache optimization\n", balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("decode: failed to find a memory slot for batch of size %d\n", balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("decode: compute failed while preparing batch of size %d\n", balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    return 0;
}

int llama_context::decode_run(const llama_batch & batch_inp, const decode_tree_verify & armed,
                             llama_decode_progress_callback callback, void * data) {
    embd_pre_norm_valid = false;
    embd_layer_inp_row_offset = 0;
    for (auto & qt : qsa_topk_out) {
        qt.width  = 0;
        qt.n_rows = 0;
    }

    // readbacks of the previous decode are invalid before this new verify starts
    if (!aux_head.logits_valid.empty()) {
        std::fill(aux_head.logits_valid.begin(), aux_head.logits_valid.end(), 0);
    }
    if (!aux_head.top_k_valid.empty()) {
        std::fill(aux_head.top_k_valid.begin(), aux_head.top_k_valid.end(), 0);
    }

    decode_batch_info info;
    const int prepare_ret = decode_prepare_input(batch_inp, armed, info);
    if (prepare_ret != 0) {
        return prepare_ret;
    }

    const uint32_t tail_cap = cparams.embeddings_layer_inp_tail_rows;
    if (tail_cap > 0 && info.n_tokens_all > tail_cap) {
        embd_layer_inp_row_offset = info.n_tokens_all - tail_cap;
    }

    std::unique_ptr<llama_memory_context_i> mctx;
    const int memory_ret = decode_prepare_memory(batch_inp, info.n_tokens_all, mctx);
    if (memory_ret != 0) {
        return memory_ret;
    }

    // reserve output buffer
    if (output_reserve(info.n_outputs_all) < info.n_outputs_all) {
        LLAMA_LOG_ERROR("decode: could not reserve space for batch with %d outputs\n", info.n_outputs_all);
        return -2;
    }

    const int run_ret = decode_run_ubatches(mctx.get(), info, callback, data);
    if (run_ret != 0) {
        return run_ret;
    }

    decode_publish_outputs(info.n_outputs_all);
    return 0;
}

static llama_memory_recurrent * get_memory_recurrent_any(llama_memory_i * memory) {
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory)) {
        return hyb->get_mem_recr();
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid_iswa *>(memory)) {
        return hyb->get_mem_recr();
    }
    return dynamic_cast<llama_memory_recurrent *>(memory);
}

int llama_context::decode_run_ubatches(llama_memory_context_i * mctx, const decode_batch_info & info,
                                      llama_decode_progress_callback callback, void * data) {
    const uint32_t n_tokens_all  = info.n_tokens_all;
    const uint32_t n_outputs_all = info.n_outputs_all;

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        if (!flush_pending_gdn_commit()) {
            // The replay updates the live recurrent row layer by layer; after a failure it
            // may be partially applied, and replaying it again would apply it twice.
            // Remove the sequences that own recurrent state instead of keeping them stale.
            if (auto * mem_recr = get_memory_recurrent_any(memory.get())) {
                mem_recr->clear_pending_gdn_commit();
                for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    if (mem_recr->seq_pos_max(s) >= 0) {
                        LLAMA_LOG_WARN("decode: deferred GDN commit failed, removing seq_id = %d\n", s);
                        memory->seq_rm(s, -1, -1);
                    }
                }
            }
            return -3;
        }
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        if (moe_slots) {
            const bool is_final_chunk = (n_tokens_prev + ubatch.n_tokens == n_tokens_all);
            const bool cache_warmed   = moe_slots->prefill_cache_warmed();
            // Callers such as llama-cli / llama-completion do not call
            // llama_set_moe_prefill_final(), but request logits on the final
            // prompt token only (0 < n_outputs < ubatch.n_tokens). Detect that
            // implicitly so tail prefill-warm works universally across all tools.
            const bool implicit_final = !moe_prefill_final_explicit && !moe_prefill_final && is_final_chunk &&
                ubatch.n_seqs == 1 && n_outputs > 0 && n_outputs < ubatch.n_tokens;
            const bool want_warm      = llama_moe::config::should_enable_prefill_warm(
                is_final_chunk, moe_prefill_final || implicit_final, cache_warmed, (int32_t) ubatch.n_tokens);
            if (want_warm != moe_slots->prefill_warm_enabled()) {
                sync_backends_no_perf();
                moe_slots->set_prefill_warm_enabled(want_warm);
            }
        }
        auto * mem_recr = get_memory_recurrent_any(memory.get());
        if (mem_recr) {
            // only a transaction opened by this ubatch's apply() may be rolled back
            mem_recr->ubatch_tx_discard();
        }
        const llm_graph_result * res;
        if (!runtime_cfg.unified_window_mib) {
            res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx, status);
        } else {
            const auto revert_unsubmitted = [&]() {
                if (!mctx->revert_apply()) return false;
                if (mem_recr) {
                    mem_recr->ubatch_tx_discard();
                }
                if (moe_slots) {
                    moe_slots->reset_prefill_turn_tokens();
                    moe_slots->engram_finish_admission(false);
                }
                // Keep earlier committed microbatches in the performance counters.
                n_queued_tokens -= std::min<int64_t>(n_queued_tokens, n_tokens_all - n_tokens_prev);
                if (!n_queued_tokens) t_compute_start_us = 0;
                return true;
            };
            try {
                res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx, status);
            } catch (const std::bad_alloc &) {
                if (!revert_unsubmitted()) throw;
                return -2;
            } catch (...) {
                if (!revert_unsubmitted()) throw;
                return -3;
            }
            if (!res && revert_unsubmitted()) {
                return status == GGML_STATUS_ALLOC_FAILED ? -2 : status == GGML_STATUS_ABORTED ? 2 : -3;
            }
        }
        if (!res) {
            return decode_rollback_ubatch(ubatch, status);
        }
        if (mem_recr) {
            mem_recr->ubatch_tx_discard();
        }

        const int extract_ret = decode_extract_outputs(res, ubatch, n_outputs_prev, n_tokens_prev,
                n_outputs, n_outputs_all, info.has_samplers);
        if (extract_ret != 0) {
            return extract_ret;
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        if (callback) {
            callback((int32_t) n_tokens_prev, data);
        }
    } while (mctx->next());

    return 0;
}

int llama_context::decode_rollback_ubatch(const llama_ubatch & ubatch, ggml_status status) {
    if (moe_slots) {
        moe_slots->reset_prefill_turn_tokens();
    }
    // Recurrent states are updated in place and cannot be truncated back to the
    // pre-ubatch position by seq_rm(), so restore the metadata captured in apply().
    // Sequences whose pre-ubatch state rows the graph may already have overwritten
    // are removed entirely: an empty sequence is consistent; a stale one is not.
    std::vector<llama_seq_id> lost;
    bool recr_restored = false;
    if (auto * mem_recr = get_memory_recurrent_any(memory.get())) {
        recr_restored = mem_recr->ubatch_tx_rollback(ubatch_graph_submitted, lost);
        if (!recr_restored) {
            mem_recr->clear_pending_gdn_commit();
        }
    }
    bool seq_lost[LLAMA_MAX_SEQ] = {};
    for (const llama_seq_id s : lost) {
        if (s >= 0 && s < LLAMA_MAX_SEQ) {
            seq_lost[s] = true;
        }
    }
    // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
    llama_pos pos_min[LLAMA_MAX_SEQ];
    for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
        pos_min[s] = std::numeric_limits<llama_pos>::max();
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
        }
    }

    for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
            continue;
        }

        if (recr_restored && !seq_lost[s]) {
            // a restored recurrent tail at or past pos_min means the ubatch overlapped
            // existing positions; truncating the other parts would desync them
            const llama_pos recr_max = get_memory_recurrent_any(memory.get())->seq_pos_max(s);
            if (recr_max >= pos_min[s]) {
                seq_lost[s] = true;
            }
        }
        if (seq_lost[s]) {
            continue;
        }

        LLAMA_LOG_WARN("decode: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", s, pos_min[s]);

        memory->seq_rm(s, pos_min[s], -1);
    }

    for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (!seq_lost[s]) {
            continue;
        }
        LLAMA_LOG_WARN("decode: recurrent state of seq_id = %d cannot be restored, removing the sequence\n", s);
        memory->seq_rm(s, -1, -1);
    }

    switch (status) {
        case GGML_STATUS_ABORTED:      return  2;
        case GGML_STATUS_ALLOC_FAILED: return -2;
        case GGML_STATUS_FAILED:       return -3;
        case GGML_STATUS_SUCCESS:
            LLAMA_LOG_ERROR("%s: rollback invoked with GGML_STATUS_SUCCESS\n", __func__);
            return -3;
    }
    return -3;
}

void llama_context::decode_tick_paging() {
    if (moe_slots && moe_slots->chunk_paging_needs_tick()) {
        const int64_t sync_t0 = ggml_time_us();
        synchronize();
        const int64_t sync_us = ggml_time_us() - sync_t0;
        moe_slots->chunk_paging_tick(sync_us);
    }
}

bool llama_context::set_tree_verify(const int8_t * parent_idx, int32_t n_nodes) {
    tree_verify_n_nodes = 0;
    std::fill(std::begin(tree_verify_parent), std::end(tree_verify_parent), -1);
    if (parent_idx == nullptr || n_nodes == 0) {
        return true;
    }
    if (n_nodes < 1 || (size_t) n_nodes > std::size(tree_verify_parent) || parent_idx[0] != -1) {
        LLAMA_LOG_ERROR("%s: invalid tree verify topology (n_nodes=%d)\n", __func__, n_nodes);
        return false;
    }
    for (int32_t i = 1; i < n_nodes; ++i) {
        if (parent_idx[i] < 0 || parent_idx[i] >= i) {
            LLAMA_LOG_ERROR("%s: invalid tree parent[%d]=%d\n", __func__, i, (int) parent_idx[i]);
            return false;
        }
    }
    tree_verify_n_nodes = (uint8_t) n_nodes;
    std::copy_n(parent_idx, n_nodes, tree_verify_parent);
    return true;
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

