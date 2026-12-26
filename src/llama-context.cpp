#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-mmap.h"
#include "llama-moe-slot.h"
#include "llama-moe-prefill-error.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama.h"
#include "q4-rs-dump.h"
#include "q4-gdn-state-probe.h"
#include "q4-indexer-numerics.h"
#include "q4-hc-norm-probe.h"
#include "q4-fa-numerics.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

//
// llama_context
//

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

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

    cparams.embeddings                  = params.embeddings;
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
                if (sched) {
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

    if (runtime_cfg.unified_window_mib) {
        auto * hybrid = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
        if (!moe_slots || !hybrid || cparams.n_seq_max != 1 || model.arch != LLM_ARCH_QWEN4EXP) {
            throw std::runtime_error("unified window requires single-sequence hybrid attention and expert slots");
        }
        moe_slots->unified_window_init(hybrid->get_mem_attn(), hybrid->get_mem_idx(),
                size_t(runtime_cfg.unified_window_mib) << 20, runtime_cfg.physical_verify);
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

uint32_t llama_context::elastic_compute_cap() const {
    if (model.arch == LLM_ARCH_DFLASH || cparams.n_ubatch <= 16) {
        return 0;
    }
    const int32_t val = runtime_cfg.elastic_compute_ubatch;
    if (val <= 0 || (uint32_t) val >= cparams.n_ubatch) {
        return 0;
    }
    return (uint32_t) val;
}

uint32_t llama_context::effective_ubatch_for_n_kv(uint32_t n_kv) const {
    const uint32_t base = cparams.n_ubatch;
    if (!cparams.causal_attn || model.arch == LLM_ARCH_DFLASH || base <= 32u || n_kv <= 16384u) {
        return base;
    }
    if (!runtime_cfg.long_ctx_ubatch_cap) {
        return base;
    }
    const bool has_qsa = (model.arch == LLM_ARCH_QWEN4EXP) || (model.hparams.indexer_head_size > 0);
    // Single-sequence causal Qwen4 uses delta-scattered sliced QSA + sliced FlashAttention inside
    // qwen4exp.cpp (eliminating monolithic [n_kv, ubatch] masks/biases and keeping dynamic compute
    // scratch <= 320 MiB even at 1M context). Keep global n_ubatch wide so the 30 GDN + 40 MoE
    // layers avoid 2x-8x redundant UFS expert sweeps while capping per-layer graph slices <= 8:
    //   <=128K: u1024 | 256K: u512 | 512K: u256 | 1M: u128 | >1M: u64.
    const bool qwen4_sliced_qsa = (model.arch == LLM_ARCH_QWEN4EXP) &&
                                  (cparams.n_seq_max <= 1u) &&
                                  !model.hparams.use_alibi &&
                                  (model.hparams.swa_type == LLAMA_SWA_TYPE_NONE);
    uint32_t cap = base;
    if (qwen4_sliced_qsa) {
        if (n_kv > 1048576u) {
            cap = 64u;
        } else if (n_kv > 524288u) {
            cap = 128u;
        } else if (n_kv > 262144u) {
            cap = 256u;
        } else if (n_kv > 131072u) {
            cap = 512u;
        } else {
            cap = 1024u;
        }
    } else if (has_qsa) {
        // Multi-seq Qwen4 or other QSA/DSA models without delta-scattered mask slicing:
        // keep monolithic [n_kv, ubatch] <= 32M pairs (<= 64 MiB F16 mask) safely below
        // Hexagon's 512 MiB opt_mbuf_dyn ceiling all the way through 1M context.
        if (n_kv > 1048576u) {
            cap = 16u;
        } else if (n_kv > 524288u) {
            cap = 32u;
        } else if (n_kv > 262144u) {
            cap = 64u;
        } else if (n_kv > 131072u) {
            cap = 128u;
        } else if (n_kv > 65536u) {
            cap = 256u;
        } else if (n_kv > 32768u) {
            cap = 512u;
        } else {
            cap = 1024u;
        }
    } else if (n_kv > 65536u) {
        // Non-QSA models at >64K: keep F16 KQ mask <= 64 MiB (<= 32M pairs) through 1M.
        if (n_kv > 1048576u) {
            cap = 16u;
        } else if (n_kv > 524288u) {
            cap = 32u;
        } else if (n_kv > 262144u) {
            cap = 64u;
        } else if (n_kv > 131072u) {
            cap = 128u;
        } else {
            cap = 256u;
        }
    }
    const uint32_t floor_u = std::max<uint32_t>(1u, cparams.n_seq_max);
    return std::min(base, std::max(floor_u, cap));
}

bool llama_context::is_wide_elastic_compute_for_cap(bool has_qsa, uint32_t ec_cap, uint32_t n_tokens, uint32_t n_kv) {
    if (ec_cap == 0) {
        return false;
    }
    if (n_tokens > ec_cap) {
        return true;
    }
    // At 32K-128K, adaptive ubatch steps QSA prefill down to u256/u128 (<= ec_cap),
    // yet QSA [n_kv, ubatch] working sets still require a large compute buffer.
    // Keep elastic compute grown throughout long-context QSA prefill (>= 64 tokens)
    // and shrink only when returning to actual decode / tiny bursts (< 64 tokens).
    return has_qsa && n_kv > 16384u && n_tokens >= 64u;
}

bool llama_context::is_wide_elastic_compute(uint32_t n_tokens, uint32_t n_kv) const {
    const bool has_qsa = (model.arch == LLM_ARCH_QWEN4EXP) || (model.hparams.indexer_head_size > 0);
    return is_wide_elastic_compute_for_cap(has_qsa, elastic_compute_cap(), n_tokens, n_kv);
}

uint32_t llama_context::estimate_upcoming_n_kv(const llama_batch & batch_inp, uint32_t n_tokens_all) const {
    const uint32_t kv_cap = cparams.kv_unified ? cparams.n_ctx : cparams.n_ctx_seq;
    uint32_t est = 0;
    if (memory) {
        // Account for actual high-water occupied cell index (handles fragmented KV
        // after partial seq_rm / multi-seq holes where used_max_p1 > seq_pos_max + 1).
        const uint32_t used_max_p1 = memory->get_used_cells_max_p1();
        if (used_max_p1 > 0) {
            est = std::max(est, used_max_p1);
            if (n_tokens_all > 0) {
                const uint64_t sum = (uint64_t) used_max_p1 + (uint64_t) n_tokens_all;
                est = std::max(est, (uint32_t) std::min<uint64_t>(sum, kv_cap));
            }
        }
        for (uint32_t s = 0; s < cparams.n_seq_max; ++s) {
            const llama_pos pmax = memory->seq_pos_max((llama_seq_id) s);
            if (pmax >= 0) {
                est = std::max(est, (uint32_t) (pmax + 1));
            }
        }
    }
    if (batch_inp.pos != nullptr) {
        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.pos[i] >= 0) {
                est = std::max(est, (uint32_t) (batch_inp.pos[i] + 1));
            }
        }
    } else if (est == 0) {
        est = n_tokens_all;
    }
    // Account for current batch advancing beyond previous pos_max when sequential positions are used.
    est = std::max(est, n_tokens_all);
    const uint32_t padded = GGML_PAD(std::max(est, 256u), 256u);
    return std::min(kv_cap, padded);
}

size_t llama_context::shrink_elastic_compute(const char * reason, bool restore_chunks, bool already_synced) {
    if (!elastic_compute_grown && elastic_compute_lent_bytes == 0) {
        return 0;
    }
    if (!already_synced) {
        sync_backends_no_perf();
    }
    size_t compute_before = 0;
    if (sched) {
        for (ggml_backend_t backend : backend_ptrs) {
            if (backend) {
                compute_before += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            }
        }
        graph_cache_clear();
        const size_t max_nodes = this->graph_max_nodes(std::min(cparams.n_ctx, cparams.n_ubatch));
        sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                max_nodes, cparams.pipeline_parallel, cparams.op_offload));
        graph_cache_init(max_nodes);
    } else {
        graph_cache_invalidate();
    }
    size_t compute_after = 0;
    if (sched) {
        for (ggml_backend_t backend : backend_ptrs) {
            if (backend) {
                compute_after += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            }
        }
    }
    const size_t compute_freed = compute_before > compute_after ? compute_before - compute_after : 0;
    const size_t lent = elastic_compute_lent_bytes;
    elastic_compute_lent_bytes = 0;
    elastic_compute_grown = false;
    if (restore_chunks && lent > 0 && moe_slots) {
        const size_t restored = moe_slots->restore_window_slabs(lent);
        LLAMA_LOG_INFO("%s: elastic compute shrink (%s, compute_freed=%.1f MiB, restored %.1f / %.1f MiB to chunk_paging)\n",
                __func__, reason, compute_freed / (1024.0 * 1024.0),
                restored / (1024.0 * 1024.0), lent / (1024.0 * 1024.0));
        return compute_freed > restored ? compute_freed - restored : 0;
    } else {
        LLAMA_LOG_INFO("%s: elastic compute shrink (%s, compute_freed=%.1f MiB)\n",
                __func__, reason, compute_freed / (1024.0 * 1024.0));
        return compute_freed;
    }
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    sync_backends_no_perf();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    size_t max_nodes = this->graph_max_nodes(std::min(cparams.n_ctx, cparams.n_ubatch));

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    graph_cache_clear();
    gf_res_reserve.reset(new llm_graph_result(max_nodes));

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    graph_cache_init(max_nodes);
    if (elastic_compute_lent_bytes > 0 && moe_slots) {
        (void) moe_slots->restore_window_slabs(elastic_compute_lent_bytes);
        elastic_compute_lent_bytes = 0;
    }
    elastic_compute_grown = false;

    llama_memory_context_ptr mctx;
    if (memory) {
        if (memory->is_evicted() && !memory->ensure_buffers()) {
            throw std::runtime_error("failed to reallocate evicted memory buffers during sched_reserve");
        }
        last_layout_epoch = current_layout_epoch();
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    const uint32_t kv_cap = cparams.kv_unified ? cparams.n_ctx : cparams.n_ctx_seq;
    const uint32_t alloc_n_kv = memory ? memory->get_n_kv_alloc() : 0u;
    const uint32_t fallback_n_kv = cparams.kv_paged
        ? std::min(kv_cap,
                   std::max(256u, (cparams.kv_page_size > 0 ? cparams.kv_page_size : 256u) *
                                  std::max(1u, cparams.kv_paged_init_pages)))
        : kv_cap;
    const uint32_t reserve_n_kv = alloc_n_kv > 0 ? alloc_n_kv : fallback_n_kv;
    const uint32_t n_tokens = std::min(cparams.n_ctx, effective_ubatch_for_n_kv(reserve_n_kv));
    const uint32_t ec_cap = elastic_compute_cap();
    const uint32_t n_tokens_reserve = (ec_cap > 0 && ec_cap < n_tokens) ? ec_cap : n_tokens;

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // resolve automatic Flash Attention use
    if (cparams.auto_fa) {
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to reserve graph for Flash Attention check");
        }

        const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FATTN) + 1;
        bool fa_device_mismatch = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                continue;
            }
            ggml_backend_dev_t device_fa = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

            // TODO: instead of the tensor names, use a map to keep track of which (FA) tensors belong to which layer
            GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FATTN "-", prefix_len) == 0);
            const int il = std::stoi(n->name + prefix_len);
            ggml_backend_dev_t device_kv = model.dev_layer(il);
            if (device_fa != device_kv) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the Flash Attention tensor "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_fa));
                // FIXME: fa_device_mismatch logic is wrong for --no-kv-offload, but this is broken anyways
                fa_device_mismatch = true;
                break;
            }
        }

        if (fa_device_mismatch) {
            cparams.flash_attn = false;
            LLAMA_LOG_WARN("%s: Flash Attention was auto, set to disabled\n", __func__);
        } else {
            cparams.flash_attn = true;
            LLAMA_LOG_INFO("%s: Flash Attention was auto, set to enabled\n", __func__);
        }

        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", __func__);

        if (cparams.fused_gdn_ar) {
            auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (autoregressive)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_AR) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_AR "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ar = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (autoregressive) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (autoregressive) enabled\n", __func__);
            }
        }

        if (cparams.fused_gdn_ch) {
            // more than one token in the batch per sequence in order to take the chunked path
            // note: n_outputs must match n_tokens for embedding models with mean/rank pooling,
            // because build_pooling creates inp_mean with shape [n_tokens, n_seqs] and multiplies
            // it with t_embd which is reduced to [n_outputs, ...] via out_ids. if n_outputs != n_tokens,
            // the ggml_mul_mat assertion fails. this matches the pp reservation below (line ~553).
            const uint32_t n_tokens_ch = 16*n_seqs;
            auto * gf = graph_reserve(n_tokens_ch, n_seqs, n_tokens_ch, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error("failed to reserve graph for fused Gated Delta Net check (chunked)");
            }

            const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FGDN_CH) + 1;
            bool gdn_device_mismatch = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                ggml_tensor * n = ggml_graph_node(gf, i);
                if (n->op != GGML_OP_GATED_DELTA_NET) {
                    continue;
                }
                ggml_backend_dev_t device_gdn = ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched.get(), n));

                GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FGDN_CH "-", prefix_len) == 0);
                const int il = std::stoi(n->name + prefix_len);
                ggml_backend_dev_t device_kv = model.dev_layer(il);
                if (device_gdn != device_kv) {
                    LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the fused Gated Delta Net tensor "
                            "is assigned to device %s (usually due to missing support)\n",
                            __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_gdn));
                    gdn_device_mismatch = true;
                    break;
                }
            }

            if (gdn_device_mismatch) {
                cparams.fused_gdn_ch = false;
                LLAMA_LOG_WARN("%s: fused Gated Delta Net (chunked) not supported, set to disabled\n", __func__);
            } else {
                LLAMA_LOG_INFO("%s: fused Gated Delta Net (chunked) enabled\n", __func__);
            }
        }

        cparams.auto_fgdn = false;

        // If auto_fgdn fell back to unfused GDN, expand max_nodes before reserving the pp graph.
        const size_t post_fgdn_max_nodes = this->graph_max_nodes(std::min(cparams.n_ctx, cparams.n_ubatch));
        if (post_fgdn_max_nodes > max_nodes) {
            max_nodes = post_fgdn_max_nodes;
            LLAMA_LOG_DEBUG("%s: unfused GDN fallback expanded max_nodes = %zu\n", __func__, max_nodes);
            graph_cache_clear();
            gf_res_reserve.reset(new llm_graph_result(max_nodes));
            sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
            graph_cache_init(max_nodes);
        }
    }

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens_reserve, n_seqs, n_tokens_reserve, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                graph_cache_clear();
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                graph_cache_init(max_nodes);
                gf = graph_reserve(n_tokens_reserve, n_seqs, n_tokens_reserve, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg  = ggml_graph_n_nodes(gf);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: not sure if the following graph would be worst case for multi-stream KV caches:
        //
        // auto * gf = graph_reserve(n_tokens, 1, n_tokens, mctx.get());
        //
        auto * gf = graph_reserve(n_tokens_reserve, n_seqs, n_tokens_reserve, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens_reserve, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens_reserve, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();

    // Release one-shot reservation metadata buffer (~4-14 MiB RSS); get_gf_res_reserve()
    // lazily recreates it if K-shift or a later reserve needs it.
    gf_res_reserve.reset();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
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
    if (!memory) {
        return false;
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
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        graph_cache_invalidate();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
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

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    // An argmax-only decode leaves the previous batch's host logits untouched.
    if (greedy_argmax.valid) {
        return nullptr;
    }
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    if (greedy_argmax.valid) {
        return nullptr;
    }
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_pre_norm() {
    output_reorder();

    return embd_pre_norm.data;
}

float * llama_context::get_embeddings_pre_norm_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_pre_norm.data == nullptr) {
            throw std::runtime_error("no pre-norm embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_pre_norm_masked) {
            // unmasked: pre-norm rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_pre_norm.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_pre_norm.size / n_embd));
            }
            return embd_pre_norm.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_pre_norm.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid pre-norm embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    if (lid >= embd_layer_inp.size() || !embd_layer_inp[lid].has_data()) {
        return nullptr;
    }

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (dspark_sl.valid) {
        if (dspark_sl.async_pending) {
            synchronize();
        }
        try {
            const int64_t row = output_resolve_row(idx);
            if (row < 0 || (size_t) row >= dspark_sl.tokens.size()) {
                return LLAMA_TOKEN_NULL;
            }
            const llama_token tok = dspark_sl.tokens[row];
            if (tok < 0 || tok >= (llama_token) model.vocab.n_tokens()) {
                return LLAMA_TOKEN_NULL;
            }
            return tok;
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid DSpark shortlist token id %d, reason: %s\n", __func__, idx, err.what());
            return LLAMA_TOKEN_NULL;
        }
    }

    if (greedy_argmax.valid) {
        if (greedy_argmax.async_pending) {
            synchronize();
        }
        try {
            const int64_t row = output_resolve_row(idx);
            if (row < 0 || (size_t) row >= greedy_argmax.tokens.size()) {
                return LLAMA_TOKEN_NULL;
            }
            const llama_token tok = greedy_argmax.tokens[(size_t) row];
            if (tok < 0 || tok >= (llama_token) model.vocab.n_tokens()) {
                return LLAMA_TOKEN_NULL;
            }
            return tok;
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid greedy argmax token id %d, reason: %s\n", __func__, idx, err.what());
            return LLAMA_TOKEN_NULL;
        }
    }

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (dspark_sl.valid) {
        if (dspark_sl.async_pending) {
            synchronize();
        }
        try {
            const int64_t row = output_resolve_row(idx);
            if (row < 0 || (size_t) row >= dspark_sl.probs.size()) {
                return nullptr;
            }
            return &dspark_sl.probs[row];
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid DSpark shortlist probs id %d, reason: %s\n", __func__, idx, err.what());
            return nullptr;
        }
    }

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (dspark_sl.valid) {
        if (dspark_sl.async_pending) {
            synchronize();
        }
        try {
            const int64_t row = output_resolve_row(idx);
            if (row < 0 || (size_t) row >= dspark_sl.logits.size()) {
                return nullptr;
            }
            return &dspark_sl.logits[row];
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid DSpark shortlist logits id %d, reason: %s\n", __func__, idx, err.what());
            return nullptr;
        }
    }

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    if (dspark_sl.valid) {
        if (dspark_sl.async_pending) {
            synchronize();
        }
        try {
            const int64_t row = output_resolve_row(idx);
            if (row >= 0 && (size_t) row < dspark_sl.tokens.size()) {
                return &dspark_sl.tokens[row];
            }
        } catch (const std::exception & err) {
            GGML_UNUSED(err);
        }
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (dspark_sl.valid) {
        try {
            const int64_t row = output_resolve_row(idx);
            return (row >= 0 && (size_t) row < dspark_sl.tokens.size()) ? 1 : 0;
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid DSpark shortlist candidates count id %d, reason: %s\n", __func__, idx, err.what());
            return 0;
        }
    }

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    if (greedy_argmax.valid) {
        return 0;
    }
    output_reorder();

    if (dspark_sl.valid) {
        try {
            const int64_t row = output_resolve_row(idx);
            return (row >= 0 && (size_t) row < dspark_sl.logits.size()) ? 1 : 0;
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid DSpark shortlist logits count id %d, reason: %s\n", __func__, idx, err.what());
            return 0;
        }
    }

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (dspark_sl.valid) {
        try {
            const int64_t row = output_resolve_row(idx);
            return (row >= 0 && (size_t) row < dspark_sl.probs.size()) ? 1 : 0;
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: invalid DSpark shortlist probs count id %d, reason: %s\n", __func__, idx, err.what());
            return 0;
        }
    }

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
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

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_masked(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings_masked = value;
}

void llama_context::set_embeddings_pre_norm(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    cparams.embeddings_pre_norm        = value;
    cparams.embeddings_pre_norm_masked = masked;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid < model.hparams.n_layer);

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_embeddings_layer_inp_post_hc(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_post_hc != value) {
        cparams.embeddings_layer_inp_post_hc = value;
        sched_need_reserve = true;
    }
}

void llama_context::set_embeddings_layer_inp_tail_rows(uint32_t max_tail_rows) {
    LLAMA_LOG_DEBUG("%s: max_tail_rows = %u\n", __func__, max_tail_rows);

    if (cparams.embeddings_layer_inp_tail_rows != max_tail_rows) {
        cparams.embeddings_layer_inp_tail_rows = max_tail_rows;
        embd_layer_inp_row_offset = 0;
        sched_need_reserve = true;
    }
}

void llama_context::set_qsa_topk_capture(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %u, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid < model.hparams.n_layer);
    if (cparams.qsa_topk_capture[lid] != enable) {
        cparams.qsa_topk_capture[lid] = enable;
        sched_need_reserve = true;
    }
}

const int32_t * llama_context::get_qsa_topk_ith(uint32_t lid, int32_t i, uint32_t * out_width) {
    if (out_width) {
        *out_width = 0;
    }
    output_reorder();

    if (lid >= qsa_topk_out.size()) {
        return nullptr;
    }
    const auto & out = qsa_topk_out[lid];
    if (out.width == 0 || out.n_rows == 0 || out.data.empty()) {
        return nullptr;
    }
    try {
        const int64_t j = output_resolve_row(i);
        if (j < 0 || (uint64_t) j >= (uint64_t) out.n_rows) {
            return nullptr;
        }
        if (out_width) {
            *out_width = out.width;
        }
        return out.data.data() + (size_t) j * out.width;
    } catch (const std::exception &) {
        return nullptr;
    }
}

void llama_context::set_aux_head(uint32_t n_rows) {
    LLAMA_LOG_DEBUG("%s: n_rows = %u\n", __func__, n_rows);

    GGML_ASSERT(n_rows <= LLAMA_MAX_AUX_ROWS);

    if (n_rows > 0 && model.arch != LLM_ARCH_QWEN35MOE) {
        // the aux head rows are implemented in the qwen35moe graph; other archs would silently
        // ignore them (no t_aux_logits, llama_get_aux_logits keeps returning nullptr)
        LLAMA_LOG_WARN("%s: aux head rows are only implemented for the qwen35moe graph (arch = %s)\n",
                __func__, llm_arch_name(model.arch));
    }

    if (aux_head.n_rows == n_rows) {
        return;
    }

    // an async aux-logits/top-k readback may still be in flight into the old host buffers
    if (aux_head.n_rows > 0) {
        synchronize();
    }
    // the old rows (and their row count/stride) are no longer valid for either channel
    std::fill(aux_head.logits_valid.begin(), aux_head.logits_valid.end(), 0);
    std::fill(aux_head.top_k_valid.begin(), aux_head.top_k_valid.end(), 0);

    // The device top-k channel is defined for exactly 3 aux rows. If the new row count is anything
    // else, drop it here: otherwise output_reserve() would skip the host logits buffer (top_k != 0)
    // while the graph no longer emits the top-k ops, leaving both channels unreadable.
    if (aux_head.top_k > 0 && n_rows != 3) {
        aux_head.top_k = 0;
        aux_head.top_k_ids .clear();
        aux_head.top_k_vals.clear();
        aux_head.top_k_valid.clear();
    }

    const int64_t  n_embd    = model.hparams.n_embd;
    const uint32_t n_seq_max = this->n_seq_max();

    aux_head.n_rows = n_rows;

    if (n_rows > 0) {
        // allocate the seq-major host buffer once per row count so that the pointer handed to the
        // graph through llm_graph_params stays stable across decodes (it participates in graph reuse)
        aux_head.hidden.assign((size_t) n_rows*n_embd*n_seq_max, 0.0f);
        aux_head.hidden_valid.assign(n_seq_max, 0);
    } else {
        aux_head.hidden.clear();
        aux_head.hidden.shrink_to_fit();
        aux_head.hidden_valid.clear();

        aux_head.logits = {nullptr, 0};
        aux_head.logits_valid.clear();
    }

    // the LM head shape changed -> rebuild + re-reserve the worst-case graphs
    sched_need_reserve = true;
}

void llama_context::set_aux_top_k(uint32_t k) {
    LLAMA_LOG_DEBUG("%s: k = %u\n", __func__, k);

    if (k > 0) {
        GGML_ASSERT(aux_head.n_rows == 3 && "T20: the device top-k channel is defined for 3 aux rows");
        GGML_ASSERT(k <= 4096);
    }

    if (aux_head.top_k == k) {
        return;
    }

    // a previous decode can still have an async readback in flight into top_k_ids/top_k_vals;
    // reallocating (or freeing) those buffers before the copy completes would write to freed
    // memory. Sequential use from a single thread does not order the backend copy.
    if (aux_head.n_rows > 0) {
        synchronize();
        if (aux_head.top_k > 0) {
            std::fill(aux_head.top_k_valid.begin(), aux_head.top_k_valid.end(), 0);
        }
    }
    // switching either channel invalidates both outputs for this decode generation
    std::fill(aux_head.logits_valid.begin(), aux_head.logits_valid.end(), 0);

    aux_head.top_k = k;

    const size_t n_seq_max = this->n_seq_max();
    if (k > 0) {
        aux_head.top_k_ids .assign(n_seq_max*3*k, 0);
        aux_head.top_k_vals.assign(n_seq_max*4*k, 0.0f);
        aux_head.top_k_valid.assign(n_seq_max, 0);
    } else {
        aux_head.top_k_ids .clear();
        aux_head.top_k_vals.clear();
        aux_head.top_k_valid.clear();
    }

    // the head graph changed (top_k ops added/removed) -> re-reserve
    sched_need_reserve = true;
}

uint32_t llama_context::n_aux_top_k() const {
    return aux_head.top_k;
}

const int32_t * llama_context::get_aux_top_k_ids(llama_seq_id seq_id) {
    synchronize();

    if (aux_head.top_k == 0 || seq_id < 0 || (size_t) seq_id >= aux_head.top_k_valid.size()) {
        return nullptr;
    }
    if (!aux_head.top_k_valid[seq_id]) {
        return nullptr;
    }
    return aux_head.top_k_ids.data() + (size_t) seq_id*3*aux_head.top_k;
}

const float * llama_context::get_aux_top_k_vals(llama_seq_id seq_id) {
    synchronize();

    if (aux_head.top_k == 0 || seq_id < 0 || (size_t) seq_id >= aux_head.top_k_valid.size()) {
        return nullptr;
    }
    if (!aux_head.top_k_valid[seq_id]) {
        return nullptr;
    }
    return aux_head.top_k_vals.data() + (size_t) seq_id*4*aux_head.top_k;
}

bool llama_context::set_aux_hidden(llama_seq_id seq_id, const float * data) {
    if (aux_head.n_rows == 0) {
        return false;
    }

    if (seq_id < 0 || seq_id >= (llama_seq_id) this->n_seq_max()) {
        LLAMA_LOG_ERROR("%s: invalid seq_id = %d (n_seq_max = %u)\n", __func__, seq_id, this->n_seq_max());
        return false;
    }

    const size_t block = (size_t) aux_head.n_rows*model.hparams.n_embd;

    float * dst = aux_head.hidden.data() + (size_t) seq_id*block;

    if (data == nullptr) {
        // clear this sequence's rows, so that a stale upload can never leak into a later decode
        std::fill(dst, dst + block, 0.0f);
        if ((size_t) seq_id < aux_head.hidden_valid.size()) {
            aux_head.hidden_valid[seq_id] = 0;
        }
    } else {
        std::copy(data, data + block, dst);
        if ((size_t) seq_id < aux_head.hidden_valid.size()) {
            aux_head.hidden_valid[seq_id] = 1;
        }
    }

    return true;
}

void llama_context::clear_aux_seq(llama_seq_id seq_id) {
    if (seq_id < 0) {
        return;
    }
    if ((size_t) seq_id < aux_head.hidden_valid.size()) {
        aux_head.hidden_valid[seq_id] = 0;
    }
    if ((size_t) seq_id < aux_head.logits_valid.size()) {
        aux_head.logits_valid[seq_id] = 0;
    }
    if ((size_t) seq_id < aux_head.top_k_valid.size()) {
        aux_head.top_k_valid[seq_id] = 0;
    }
}

void llama_context::aux_decode_abort() {
    std::fill(aux_head.hidden_valid.begin(), aux_head.hidden_valid.end(), 0);
    std::fill(aux_head.logits_valid.begin(), aux_head.logits_valid.end(), 0);
    std::fill(aux_head.top_k_valid.begin(), aux_head.top_k_valid.end(), 0);
}

uint32_t llama_context::n_aux_rows() const {
    return aux_head.n_rows;
}

float * llama_context::get_aux_logits(llama_seq_id seq_id) {
    synchronize();

    if (aux_head.n_rows == 0 || !aux_head.logits.has_data()) {
        return nullptr;
    }

    if (seq_id < 0 || (size_t) seq_id >= aux_head.logits_valid.size()) {
        return nullptr;
    }

    if (!aux_head.logits_valid[seq_id]) {
        // this sequence did not get aux logits from the last decode
        return nullptr;
    }

    return aux_head.logits.data + (size_t) seq_id*aux_head.n_rows*model.vocab.n_tokens();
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

void llama_context::set_moe_lookahead_prefetch_depth(int32_t depth) {
    if (!moe_slots) {
        return;
    }
    if (depth < 0) {
        depth = 0;
    }
    if (depth > 16) {
        depth = 16;
    }
    if (moe_slots->lookahead_prefetch_depth() == depth) {
        return;
    }
    synchronize();
    moe_slots->set_lookahead_prefetch_depth(depth);
    // prefetch on/off and depth change the decode graph (router x hidden + top-k).
    sched_need_reserve = true;
}

int32_t llama_context::get_moe_lookahead_prefetch_depth() const {
    return moe_slots ? moe_slots->lookahead_prefetch_depth() : 0;
}

void llama_context::park_moe_expert_memory() {
    if (!moe_slots) {
        return;
    }
    synchronize();
    shrink_elastic_compute("park_moe_expert_memory", /*restore_chunks=*/false, /*already_synced=*/true);
    moe_slots->park_expert_memory();
}

void llama_context::set_moe_prefill_final(bool value) {
    moe_prefill_final_explicit = true;
    if (!moe_slots) return;
    if (!value && moe_prefill_final) {
        synchronize();
        moe_slots->set_prefill_warm_enabled(false);
    }
    moe_prefill_final = value;
}

void llama_context::prewarm_moe_experts() {
    if (!moe_slots) {
        return;
    }
    synchronize();
    moe_slots->prewarm_experts();
}

void llama_context::set_n_expert_used(int32_t n) {
    const int32_t n_max = (int32_t) model.hparams.n_expert_used;
    if (n < 0) {
        n = 0;
    }
    if (n > n_max) {
        LLAMA_LOG_WARN("%s: n_expert_used %d > hparams max %d; clamping\n", __func__, n, n_max);
        n = n_max;
    }
    if (cparams.n_expert_used == n) {
        return;
    }
    synchronize();
    cparams.n_expert_used = n;
    LLAMA_LOG_DEBUG("%s: n_expert_used = %d (hparams max %d)\n", __func__, n, n_max);
    sched_need_reserve = true;
}

int32_t llama_context::n_expert_used() const {
    if (cparams.n_expert_used > 0) {
        return cparams.n_expert_used;
    }
    return (int32_t) model.hparams.n_expert_used;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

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

llama_graph_layout_epoch llama_context::current_layout_epoch() const {
    const llama_kv_cache * stream_kv = get_attn_kv_cache();
    uint64_t mem_gen = memory ? memory->buffer_generation() : 0;
    bool kv_flash = stream_kv && stream_kv->is_flash_streaming();
    if (model.arch == LLM_ARCH_DSPINE && cparams.ctx_other != nullptr) {
        // DSpine2 cached graphs reference target KV & recurrent state buffers directly;
        // fold target buffer_generation() and flash-streaming state into our epoch so
        // any target paged-KV growth, compaction, or idle eviction invalidates our cache.
        if (const llama_memory_t tgt_mem = cparams.ctx_other->get_memory()) {
            mem_gen ^= tgt_mem->buffer_generation();
        }
        if (const llama_kv_cache * tgt_kv = cparams.ctx_other->get_attn_kv_cache()) {
            kv_flash = kv_flash || tgt_kv->is_flash_streaming();
        }
    }
    return llama_graph_layout_epoch {
        /* .alloc_gen              = */ sched     ? ggml_backend_sched_get_alloc_gen(sched.get()) : 0,
        /* .mem_storage_gen        = */ mem_gen,
        /* .moe_window_gen         = */ moe_slots ? moe_slots->window_generation()                : 0,
        /* .kv_flash_active        = */ kv_flash,
        /* .elastic_compute_active = */ elastic_compute_grown,
    };
}

void llama_context::graph_cache_init(size_t max_nodes) {
    graph_cache_clear();
    graph_cache_max_nodes = max_nodes;
    graph_cache.resize(1);
    graph_cache[0].res.reset(new llm_graph_result(max_nodes));
    graph_cache[0].sched_slot   = nullptr;
    graph_cache[0].layout_epoch = {};
    graph_cache[0].last_used    = 0;
    graph_cache[0].valid        = false;
    active_graph_slot = 0;
}

void llama_context::graph_cache_activate(int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) graph_cache.size());
    if (idx == active_graph_slot) {
        return;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
        if (moe_slots) {
            settle_moe_steps(true);
        }
        ggml_backend_sched_graph_slot_t slot = graph_cache[idx].sched_slot;
        GGML_ASSERT(slot != nullptr);
        ggml_backend_sched_slot_swap(sched.get(), slot);
        graph_cache[active_graph_slot].sched_slot = slot;
        graph_cache[idx].sched_slot = nullptr;
    }
    active_graph_slot = idx;
}

llama_memory_recurrent * llama_context::get_memory_recurrent() const {
    if (!memory) {
        return nullptr;
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        return hyb->get_mem_recr();
    }
    return dynamic_cast<llama_memory_recurrent *>(memory.get());
}

bool llama_context::is_deferred_gdn_commit() const {
    auto * mem_recr = get_memory_recurrent();
    return mem_recr != nullptr && mem_recr->is_deferred_gdn_commit();
}

void llama_context::reset_gdn_commit_cache() {
    if (gdn_commit_sched) {
        ggml_backend_sched_synchronize(gdn_commit_sched.get());
    }
    gdn_commit_graphs.clear();
    gdn_commit_sched.reset();
    gdn_commit_buf_gen = 0;
    gdn_commit_last_n  = 0;
}

bool llama_context::flush_pending_gdn_commit(bool sync_after) {
    GGML_UNUSED(sync_after);
    auto * mem_recr = get_memory_recurrent();
    if (!mem_recr || !mem_recr->has_pending_gdn_commit()) {
        return true;
    }

    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }

    const uint32_t n_commit = mem_recr->get_pending_gdn_commit_tokens();
    const uint32_t max_commit = mem_recr->n_rs_seq + 1u;
    if (n_commit == 0 || n_commit > max_commit) {
        LLAMA_LOG_ERROR("%s: invalid pending GDN commit token count %u (max=%u)\n",
                __func__, n_commit, max_commit);
        mem_recr->clear_pending_gdn_commit();
        return false;
    }

    const auto & hparams = model.hparams;
    const int64_t head_k_dim  = hparams.ssm_d_state;
    const int64_t head_v_dim  = hparams.ssm_d_state;
    const int64_t num_k_heads = hparams.ssm_n_group;
    const int64_t num_v_heads = hparams.ssm_dt_rank;
    const int64_t D           = head_v_dim * head_v_dim * num_v_heads;

    // Rebuild the lightweight commit graph cleanly whenever n_commit changes so
    // ggml_backend_sched_reset + alloc_graph never sees stale compute node->buffer pointers.
    auto build_commit_entry = [&](uint32_t n_tok) -> std::unique_ptr<gdn_commit_graph_entry> {
        size_t n_recr_layers = 0;
        for (const auto * s : mem_recr->s_l) {
            if (s != nullptr) {
                ++n_recr_layers;
            }
        }
        if (n_recr_layers == 0) {
            return nullptr;
        }

        const size_t max_nodes = std::max<size_t>(512, n_recr_layers * 16 + 64);
        auto entry = std::make_unique<gdn_commit_graph_entry>();
        entry->meta.resize(ggml_tensor_overhead() * (n_recr_layers * 20 + 32) + ggml_graph_overhead_custom(max_nodes, false));

        ggml_init_params init_params = {
            /*.mem_size   =*/ entry->meta.size(),
            /*.mem_buffer =*/ entry->meta.data(),
            /*.no_alloc   =*/ true,
        };
        entry->ctx.reset(ggml_init(init_params));
        if (!entry->ctx) {
            return nullptr;
        }

        ggml_context * ctx0 = entry->ctx.get();
        entry->gf = ggml_new_graph_custom(ctx0, max_nodes, false);

        const size_t attn_bytes = (size_t) head_v_dim * (size_t) num_v_heads * (size_t) n_tok * sizeof(float);
        const bool need_repeat = (num_k_heads != num_v_heads) && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch);

        for (size_t il = 0; il < mem_recr->s_l.size(); ++il) {
            ggml_tensor * sl = mem_recr->s_l[il];
            if (sl == nullptr) {
                continue;
            }
            ggml_tensor * tk = mem_recr->s_tape_k_l[il];
            ggml_tensor * tv = mem_recr->s_tape_v_l[il];
            ggml_tensor * tg = mem_recr->s_tape_g_l[il];
            ggml_tensor * tb = mem_recr->s_tape_b_l[il];
            if (!tk || !tv || !tg || !tb) {
                return nullptr;
            }

            ggml_tensor * k_raw = ggml_view_4d(ctx0, tk, head_k_dim, num_k_heads, n_tok, 1,
                    tk->nb[1], tk->nb[2], tk->nb[3], 0);
            // Emit distinct Q/K L2_NORM nodes (both from k_raw) so HTP fuse_l2_gdn fuses
            // identically to verify (Q only affects discarded attn_out; state S depends only on K,V,G,B).
            ggml_tensor * q_norm = ggml_l2_norm(ctx0, k_raw, hparams.f_norm_rms_eps);
            ggml_tensor * k_norm = ggml_l2_norm(ctx0, k_raw, hparams.f_norm_rms_eps);
            if (need_repeat) {
                q_norm = ggml_repeat_4d(ctx0, q_norm, head_k_dim, num_v_heads, n_tok, 1);
                k_norm = ggml_repeat_4d(ctx0, k_norm, head_k_dim, num_v_heads, n_tok, 1);
            }

            ggml_tensor * v_sl = ggml_view_4d(ctx0, tv, head_v_dim, num_v_heads, n_tok, 1,
                    tv->nb[1], tv->nb[2], tv->nb[3], 0);
            ggml_tensor * g_sl = ggml_view_4d(ctx0, tg, 1, num_v_heads, n_tok, 1,
                    tg->nb[1], tg->nb[2], tg->nb[3], 0);
            ggml_tensor * b_sl = ggml_view_4d(ctx0, tb, 1, num_v_heads, n_tok, 1,
                    tb->nb[1], tb->nb[2], tb->nb[3], 0);

            ggml_tensor * s_in = ggml_reshape_4d(ctx0, sl, head_v_dim, head_v_dim, num_v_heads, 1);
            ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q_norm, k_norm, v_sl, g_sl, b_sl, s_in, /*K=*/1);

            ggml_tensor * new_s = ggml_view_2d(ctx0, gdn_out, D, 1,
                    ggml_row_size(gdn_out->type, D), attn_bytes);
            ggml_tensor * dst_s = ggml_view_2d(ctx0, sl, D, 1, sl->nb[1], 0);
            ggml_build_forward_expand(entry->gf, ggml_cpy(ctx0, new_s, dst_s));
        }

        return entry;
    };

    const uint64_t cur_buf_gen = mem_recr->buffer_generation();
    if (!gdn_commit_sched || gdn_commit_buf_gen != cur_buf_gen) {
        reset_gdn_commit_cache();
        gdn_commit_sched.reset(ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                1024, /*parallel=*/ false, /*op_offload=*/ false));
        if (!gdn_commit_sched) {
            LLAMA_LOG_ERROR("%s: failed to create gdn_commit_sched\n", __func__);
            return false;
        }
        gdn_commit_buf_gen = cur_buf_gen;
        auto max_entry = build_commit_entry(max_commit);
        if (!max_entry || !ggml_backend_sched_reserve(gdn_commit_sched.get(), max_entry->gf)) {
            LLAMA_LOG_ERROR("%s: failed to reserve gdn_commit_sched (max_commit=%u)\n", __func__, max_commit);
            reset_gdn_commit_cache();
            return false;
        }
    }

    if (gdn_commit_last_n != n_commit || gdn_commit_graphs.find(n_commit) == gdn_commit_graphs.end()) {
        auto built = build_commit_entry(n_commit);
        if (!built) {
            LLAMA_LOG_ERROR("%s: failed to build GDN commit graph (n_commit=%u)\n", __func__, n_commit);
            return false;
        }
        ggml_backend_sched_reset(gdn_commit_sched.get());
        if (!ggml_backend_sched_alloc_graph(gdn_commit_sched.get(), built->gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate GDN commit graph (n_commit=%u)\n", __func__, n_commit);
            gdn_commit_last_n = 0;
            return false;
        }
        gdn_commit_graphs.clear();
        gdn_commit_graphs.emplace(n_commit, std::move(*built));
        gdn_commit_last_n = n_commit;
    }
    auto * entry = &gdn_commit_graphs.at(n_commit);

    const int n_threads = n_commit > 1 ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = n_commit > 1 ? threadpool_batch : threadpool;
    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    // A backend can reject replay at the final wait after accepting submission.
    // Acknowledge pending tokens only after that wait has succeeded.
    const ggml_status status = ggml_backend_sched_graph_compute(gdn_commit_sched.get(), entry->gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: GDN commit graph failed with status %d (n_commit=%u)\n", __func__, status, n_commit);
        return false;
    }

    mem_recr->clear_pending_gdn_commit();
    return true;
}

void llama_context::graph_cache_invalidate() {
    reset_gdn_commit_cache();
    if (graph_cache.empty()) {
        return;
    }
    if (active_graph_slot != 0) {
        graph_cache_activate(0);
    }
    bool need_rproj_sync = false;
    for (const auto & entry : graph_cache) {
        if (entry.res && entry.res->has_residual_proj()) {
            need_rproj_sync = true;
            break;
        }
    }
    if (need_rproj_sync && sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    for (auto & entry : graph_cache) {
        entry.valid        = false;
        entry.layout_epoch = {};
        if (entry.res) {
            entry.res->reset();
        }
    }
}

void llama_context::graph_cache_clear() {
    reset_gdn_commit_cache();
    if (!graph_cache.empty()) {
        if (active_graph_slot != 0 && sched) {
            graph_cache_activate(0);
        }
        bool need_rproj_sync = false;
        for (const auto & entry : graph_cache) {
            if (entry.res && entry.res->has_residual_proj()) {
                need_rproj_sync = true;
                break;
            }
        }
        if (need_rproj_sync && sched) {
            ggml_backend_sched_synchronize(sched.get());
        }
        for (auto & entry : graph_cache) {
            if (entry.sched_slot) {
                ggml_backend_sched_slot_free(entry.sched_slot);
                entry.sched_slot = nullptr;
            }
            entry.valid = false;
        }
        graph_cache.clear();
    }
    active_graph_slot = 0;
}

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
        const auto stage = llama_kv_cache::unified_staging_tokens(
                stream_n_live_before, runtime_cfg.kv_offload_qsa_min_tokens);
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
    const auto gparams_probe = graph_params(graph_cache[active_graph_slot].res.get(), ubatch, mctx, gtype);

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
        const bool can_multi_cache =
            !graph_reuse_disable &&
            graph_cache_cap > 1 &&
            ubatch.n_tokens <= 16;

        if (can_multi_cache) {
            // Slots 1..graph_cache_cap-1 are dedicated to small decode/draft graphs (n_tokens <= 16)
            // so prefill (slot 0) never evicts hot decode graphs and decode slots stay compact.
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

            const auto gparams = graph_params(res, ubatch, mctx, gtype);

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

            if (moe_slots && moe_slots->prefill_adaptive_io_enabled() && ubatch.n_tokens >= 192) {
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
        if (mctx) {
            mctx->commit_apply();
            if (runtime_cfg.unified_window_mib) {
                moe_slots->engram_finish_admission(true);
            }
        }
        // Early-kick Layer 0 MoE prefill prefetch before PLE/input upload & Layer 0 attention
        // (covers graph-cache hits; cache misses already kicked before sched_alloc_graph when adaptive).
        // At >=192 tokens (192*8 = 1536 activations across 256 experts -> >99% coverage),
        // prefetching Layer 0 immediately overlaps UFS reads with PLE + Layer 0 attention.
        if (moe_slots && !cache_miss_kicked_l0 && ubatch.n_tokens >= 192) {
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
            const uint32_t qsa_min_tokens = runtime_cfg.kv_offload_qsa_min_tokens;
            stream_kv->stream_begin_ubatch(*sinfo_ptr, stream_n_live_before, res->get_gf(),
                    ubatch.n_tokens, qsa_min_tokens, model.hparams);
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
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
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
                    GGML_ABORT("unknown pooling type");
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

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id] = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

static void copy_tensor_async_ints(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & sampled,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        ggml_backend_tensor_get_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<float> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}

// backend of a tensor that may be a view: views are not assigned a backend of their own by the
// scheduler, they live on the backend of their view source (e.g. the aux logits view of the head matmul)
static ggml_backend_t sched_tensor_backend(ggml_backend_sched_t sched, ggml_tensor * t) {
    while (t != nullptr) {
        if (ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, t)) {
            return backend;
        }
        t = t->view_src;
    }
    return nullptr;
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

void llama_context::unified_begin_prompt() {
    if (runtime_cfg.unified_window_mib) {
        moe_slots->engram_begin_turn();
    }
}

int llama_context::decode(const llama_batch & batch_inp) {
    return decode(batch_inp, nullptr, nullptr);
}

int llama_context::decode(const llama_batch & batch_inp, llama_decode_progress_callback callback, void * data, int prompt_phase) {
    const bool prompt = prompt_phase < 0 ? batch_inp.n_tokens > 1 : prompt_phase != 0;
    last_moe_prefill_error = {};
    last_unified_window_shortfall = 0;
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

    // TODO: avoid this workaround in the future
    if (has_samplers && batch_inp.logits) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("decode: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (decode_apply_tree_verify(armed, batch_inp) != 0) {
        return -1;
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("decode: failed to initialize batch\n");
        return -1;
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

    // handle any pending shifts/copies
    memory_update(false);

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

                        if (memory_update(true)) {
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

int llama_context::decode_run_ubatches(llama_memory_context_i * mctx, const decode_batch_info & info,
                                      llama_decode_progress_callback callback, void * data) {
    const uint32_t n_tokens_all  = info.n_tokens_all;
    const uint32_t n_outputs_all = info.n_outputs_all;

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        if (!flush_pending_gdn_commit()) {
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
        const auto revert_unsubmitted = [&]() {
            if (!mctx->revert_apply()) {
                return false;
            }
            if (moe_slots) {
                moe_slots->reset_prefill_turn_tokens();
                if (runtime_cfg.unified_window_mib) {
                    moe_slots->engram_finish_admission(false);
                }
            }
            // Preparation queued the whole batch. Keep accounting for earlier
            // ubatches, but not for rejected rows or the unsubmitted suffix.
            n_queued_tokens -= std::min<int64_t>(n_queued_tokens, n_tokens_all - n_tokens_prev);
            if (!n_queued_tokens) {
                t_compute_start_us = 0;
            }
            return true;
        };
        const llm_graph_result * res = nullptr;
        try {
            res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx, status);
        } catch (const std::bad_alloc &) {
            if (!revert_unsubmitted()) throw;
            return -2;
        } catch (...) {
            if (!revert_unsubmitted()) throw;
            return -3;
        }

        if (!res) {
            if (revert_unsubmitted()) {
                return status == GGML_STATUS_ALLOC_FAILED ? -2 : status == GGML_STATUS_ABORTED ? 2 : -3;
            }
            return decode_rollback_ubatch(ubatch, status);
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
    if (auto * mem_recr = get_memory_recurrent()) {
        mem_recr->clear_pending_gdn_commit();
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

        LLAMA_LOG_WARN("decode: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", s, pos_min[s]);

        memory->seq_rm(s, pos_min[s], -1);
    }

    switch (status) {
        case GGML_STATUS_ABORTED:      return  2;
        case GGML_STATUS_ALLOC_FAILED: return -2;
        case GGML_STATUS_FAILED:       return -3;
        case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
    }
    return -3;
}

int llama_context::decode_extract_outputs(const llm_graph_result * res, const llama_ubatch & ubatch,
        int64_t n_outputs_prev, int64_t n_tokens_prev, int64_t n_outputs, int64_t n_outputs_all, bool has_samplers) {
    // plot the computation graph in dot format (for debugging purposes)
    //if (n_past%100 == 0) {
    //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
    //}

    const bool want_embd = cparams.embeddings ||
            (cparams.embeddings_masked && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE);
    auto * t_embd = want_embd ? res->get_embd() : nullptr;
    // [诊断] MB_DUMP_INP_EMBD=1 时把**输入** embedding 当作输出返回：
    // 用来给 llama_model_token_embd() 的结果取真值做逐位比对。默认关闭。
    if (runtime_cfg.dump_inp_embd && res->get_inp_embd() != nullptr) {
        t_embd = res->get_inp_embd();
    }
    auto * t_h_pre_norm = cparams.embeddings_pre_norm ? res->get_h_pre_norm() : nullptr;

    if (t_embd && res->get_embd_pooled()) {
        t_embd = res->get_embd_pooled();
    }

    const int logits_ret = decode_extract_logits(res, ubatch, n_outputs_prev, n_outputs, n_outputs_all);
    if (logits_ret != 0) {
        return logits_ret;
    }

    // extract aux head logits (draft-pool A4) - independent channel, never mixed with t_logits
    if (aux_head.n_rows > 0) {
        decode_extract_aux(res, ubatch, n_outputs);
    }

    // extract embeddings
    if (embd.data && t_embd && n_outputs > 0) {
        decode_extract_embeddings(t_embd, ubatch, n_outputs_prev, n_outputs, n_outputs_all);
    }

    extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);
    extract_qsa_topk(res, ubatch, n_outputs_prev, n_outputs, n_outputs_all);

    decode_extract_pre_norm(t_h_pre_norm, ubatch, n_outputs_prev, n_tokens_prev, n_outputs);

    if (res->get_dflash_sel_cand() != nullptr) {
        if (!extract_dflash_sel(res, ubatch, n_tokens_prev)) {
            LLAMA_LOG_ERROR("decode: failed to extract DFlash2 host selector outputs\n");
            return -1;
        }
    }

    if (res->get_dspark_sl_tokens() != nullptr && n_outputs > 0) {
        if (!extract_dspark_sl(res, ubatch, n_outputs, n_outputs_prev, n_outputs_all)) {
            LLAMA_LOG_ERROR("decode: failed to extract DSpark shortlist outputs\n");
            return -1;
        }
    }

    decode_copy_sampling(res, ubatch, n_outputs_prev, has_samplers);
    return 0;
}

int llama_context::decode_extract_logits(const llm_graph_result * res, const llama_ubatch & ubatch,
        int64_t n_outputs_prev, int64_t n_outputs, int64_t n_outputs_all) {
    if (auto * t_argmax = res->get_argmax(); t_argmax != nullptr && n_outputs > 0) {
        ggml_backend_t backend_arg = sched_tensor_backend(sched.get(), t_argmax);
        GGML_ASSERT(backend_arg != nullptr);
        if (n_outputs > t_argmax->ne[0]) {
            LLAMA_LOG_ERROR("decode: n_outputs=%d exceeds argmax tensor rows=%" PRId64 "\n",
                    (int) n_outputs, t_argmax->ne[0]);
            return -1;
        }
        if (!greedy_argmax.valid) {
            // The caller may have skipped the previous decode's asynchronous readback.
            // Each ubatch in this decode writes a disjoint slice of the same allocation.
            if (greedy_argmax.async_pending) {
                synchronize();
            }
            greedy_argmax.tokens.assign((size_t) n_outputs_all, LLAMA_TOKEN_NULL);
        }
        GGML_ASSERT((int64_t) greedy_argmax.tokens.size() == n_outputs_all);
        GGML_ASSERT(n_outputs_prev + n_outputs <= n_outputs_all);
        ggml_backend_tensor_get_async(
                backend_arg, t_argmax,
                greedy_argmax.tokens.data() + n_outputs_prev,
                0, (size_t) n_outputs * sizeof(llama_token));
        greedy_argmax.valid         = true;
        greedy_argmax.async_pending = true;
        return 0;
    }
    const int64_t n_vocab = model.vocab.n_tokens();
    auto * t_logits = res->get_logits();

    if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
        // resolve the backend through the view source (t_logits can be a graph output)
        ggml_backend_t backend_res = sched_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        // The graph may intentionally produce fewer rows than the batch requested (A4 head
        // only covers head_k rows). Validate before the copy instead of relying on the caller
        // to keep n_outputs in sync with the tensor shape.
        if (n_outputs > t_logits->ne[1]) {
            LLAMA_LOG_ERROR("decode: n_outputs=%d exceeds logits tensor rows=%" PRId64 "\n",
                    (int) n_outputs, t_logits->ne[1]);
            return -1;
        }

        float * logits_out = logits.data + n_outputs_prev*n_vocab;

        if (n_outputs) {
            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
            GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
            ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
        }
    }
    return 0;
}

void llama_context::decode_extract_aux(const llm_graph_result * res, const llama_ubatch & ubatch, int64_t n_outputs) {
    if (n_outputs > 0) {
        if (aux_head.top_k > 0) {
            // T20: only ids + shared-candidate values cross the bus; the F32 logits stay on device
            if (res->get_aux_top_k_ids() != nullptr) {
                extract_aux_top_k(res, ubatch);
            }
        } else if (aux_head.logits.data != nullptr && res->get_aux_logits() != nullptr) {
            extract_aux_logits(res, ubatch);
        }
    }

    // any decode consumes a pending hidden upload - even one that produced no valid aux
    // output (n_outputs == 0, missing channel, prefill). It must not survive to the next
    // request and be mistaken for a fresh verify source.
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[s];
        if (seq_id >= 0 && (size_t) seq_id < aux_head.hidden_valid.size()) {
            aux_head.hidden_valid[seq_id] = 0;
        }
    }
}

void llama_context::decode_extract_embeddings(ggml_tensor * t_embd, const llama_ubatch & ubatch,
        int64_t n_outputs_prev, int64_t n_outputs, int64_t n_outputs_all) {
    const auto & hparams = model.hparams;
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
    GGML_ASSERT(backend_embd != nullptr);

    switch (cparams.pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                // extract token embeddings
                GGML_ASSERT(embd.data != nullptr);
                const uint32_t n_embd_out = hparams.n_embd_out();
                const uint32_t row_width  = (uint32_t) t_embd->ne[0];
                float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                if (n_outputs) {
                    GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                    GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                    GGML_ASSERT(row_width <= n_embd_out);
                    if (row_width == n_embd_out) {
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                    } else {
                        for (int64_t r = 0; r < n_outputs; ++r) {
                            ggml_backend_tensor_get_async(backend_embd, t_embd,
                                    embd_out + r*n_embd_out,
                                    (size_t) r*row_width*sizeof(float),
                                    (size_t) row_width*sizeof(float));
                        }
                    }
                }
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
        case LLAMA_POOLING_TYPE_RANK:
            {
                // extract sequence embeddings (cleared before processing each batch)
                auto & embd_seq_out = embd_seq;

                // RANK uses n_cls_out rerank scores; pooled modes use n_embd_out (not n_embd_inp),
                // which differs from input dimension for deepstack models (e.g. qwen3vl)
                const uint32_t n_out = cparams.pooling_type == LLAMA_POOLING_TYPE_RANK
                    ? hparams.n_cls_out
                    : hparams.n_embd_out();

                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                    const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                    embd_seq_out[seq_id].resize(n_out);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_out*seq_idx)*sizeof(float), n_out*sizeof(float));
                }
            } break;
        case LLAMA_POOLING_TYPE_UNSPECIFIED:
            {
                GGML_ABORT("unknown pooling type");
            }
    }
}

void llama_context::decode_extract_pre_norm(ggml_tensor * t_h_pre_norm, const llama_ubatch & ubatch,
        int64_t n_outputs_prev, int64_t n_tokens_prev, int64_t n_outputs) {
    // extract pre-norm embeddings (hidden state before the final output norm)
    // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
    const auto & hparams = model.hparams;
    const bool masked    = cparams.embeddings_pre_norm_masked;
    const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
    const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

    if (embd_pre_norm.data && t_h_pre_norm && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_pre_norm);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        float * embd_pre_norm_out = embd_pre_norm.data + offset*n_embd;

        GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_pre_norm.size);
        ggml_backend_tensor_get_async(backend_h, t_h_pre_norm, embd_pre_norm_out, 0, n_rows*n_embd*sizeof(float));
        embd_pre_norm_valid = true;
    }
}

void llama_context::decode_copy_sampling(const llm_graph_result * res, const llama_ubatch & ubatch,
        int64_t n_outputs_prev, bool has_samplers) {
    // Copy backend sampling output if this ubatch produced any sampling tensors.
    if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
        const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
        const auto stride = model.vocab.n_tokens();

        // async copy the sampling data from the backend to the host
        copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

        copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
        copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
        copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
    }
}

void llama_context::decode_publish_outputs(uint32_t n_outputs_all) {
    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }
}

void llama_context::decode_tick_paging() {
    if (moe_slots && moe_slots->chunk_paging_needs_tick()) {
        const int64_t sync_t0 = ggml_time_us();
        synchronize();
        const int64_t sync_us = ggml_time_us() - sync_t0;
        moe_slots->chunk_paging_tick(sync_us);
    }
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits        = model.arch != LLM_ARCH_DSPINE &&
                             !(model.arch == LLM_ARCH_DFLASH &&
                               model.dspark_markov_w1 != nullptr &&
                               model.dflash_shortlist_ids != nullptr);
    bool has_embd          = cparams.embeddings ||
                             (cparams.embeddings_masked && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE);
    bool has_embd_pre_norm = cparams.embeddings_pre_norm;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    // target aux LM-head logits (draft-pool A4): one [n_rows][n_vocab] block per sequence,
    // kept in a channel fully separate from the verify logits above
    // T20: with the device top-k channel the [n_rows][n_vocab] F32 staging buffer is unused
    const bool   has_aux_logits  = aux_head.n_rows > 0 && aux_head.top_k == 0;
    const size_t aux_logits_size = has_aux_logits ? (size_t) n_vocab*aux_head.n_rows*n_seq_max() : 0;

    logits.size        = has_logits        ? n_vocab*n_outputs_max     : 0;
    embd.size          = has_embd          ? n_embd_out*n_outputs_max  : 0;
    embd_pre_norm.size = has_embd_pre_norm ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_pre_norm && !cparams.embeddings_pre_norm_masked) {
        // unmasked: pre-norm row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_pre_norm.size = (size_t) n_embd_out * n_batch;
    }

    const size_t layer_inp_rows = (cparams.embeddings_layer_inp_tail_rows > 0)
            ? std::min<size_t>((size_t) n_batch, (size_t) cparams.embeddings_layer_inp_tail_rows)
            : (size_t) n_batch;

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * layer_inp_rows;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_pre_norm.size + embd_layer_inp_float_count + backend_float_count + aux_logits_size) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            sync_backends_no_perf();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_pre_norm.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
            aux_head.logits = {nullptr, 0};
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        // (skip device host/ION buffer when the output buffer is empty, e.g. zero-logits DSpine draft context)
        if (new_size > 0) {
            auto * output_dev = model.dev_output();
            auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
            if (output_dev_host_buft) {
                buft = output_dev_host_buft;
            }
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, std::max<size_t>(new_size, 64)));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_pre_norm = has_embd_pre_norm ? buffer_view<float>{(float *) (base + offset), embd_pre_norm.size} : buffer_view<float>{nullptr, 0};
    offset += embd_pre_norm.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * layer_inp_rows};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    // aux head logits (draft-pool A4), one [n_rows][n_vocab] block per sequence
    if (has_aux_logits) {
        aux_head.logits = buffer_view<float>{(float *) (base + offset), aux_logits_size};
        offset += aux_logits_size * sizeof(float);

        // the buffer may have been reallocated (stale data) - never report it as valid
        aux_head.logits_valid.assign(n_seq_max(), 0);
    } else {
        aux_head.logits = buffer_view<float>{nullptr, 0};
        aux_head.logits_valid.clear();
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    return n_outputs_max;
}

void llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    if (embeddings_layer_inp_skip) {
        return;
    }
    const bool tail_mode  = cparams.embeddings_layer_inp_tail_rows > 0;
    const size_t tail_start = tail_mode ? (size_t) embd_layer_inp_row_offset : 0;
    const size_t ub_end     = token_offset + n_tokens;
    if (tail_mode && ub_end <= tail_start) {
        return;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);

        if (!tail_mode) {
            GGML_ASSERT(nfloats % n_tokens == 0);
            const size_t row_floats = nfloats / n_tokens;
            const size_t dst_offset = token_offset * row_floats;
            GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);
            ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        } else {
            const size_t t_rows = (size_t) t->ne[1];
            GGML_ASSERT(t_rows > 0 && t_rows <= n_tokens);
            GGML_ASSERT(nfloats % t_rows == 0);
            const size_t row_floats = nfloats / t_rows;
            const size_t row_bytes  = row_floats * sizeof(float);
            const size_t g_start    = ub_end - t_rows;
            const size_t src_row0   = (tail_start > g_start) ? (tail_start - g_start) : 0;
            const size_t dst_row0   = (g_start > tail_start) ? (g_start - tail_start) : 0;
            const size_t n_copy     = t_rows - src_row0;
            if (n_copy == 0) {
                continue;
            }
            GGML_ASSERT((dst_row0 + n_copy) * row_floats <= embd_layer_inp[il].size);
            ggml_backend_tensor_get_async(
                    backend, t,
                    embd_layer_inp[il].data + dst_row0 * row_floats,
                    src_row0 * row_bytes,
                    n_copy * row_bytes);
        }
    }
}

void llama_context::extract_qsa_topk(
        const llm_graph_result * res,
        const llama_ubatch     & ubatch,
        int64_t                  n_outputs_prev,
        int64_t                  n_outputs,
        int64_t                  n_outputs_all) {
    if (embeddings_layer_inp_skip || n_outputs <= 0 || n_outputs_all <= 0) {
        return;
    }
    for (uint32_t il = 0; il < cparams.qsa_topk_capture.size(); ++il) {
        if (!cparams.qsa_topk_capture[il]) {
            continue;
        }
        ggml_tensor * t = res->get_qsa_topk((int) il);
        if (!t || t->type != GGML_TYPE_I32 || t->ne[0] <= 0) {
            continue;
        }
        const uint32_t width = (uint32_t) t->ne[0];
        auto & out = qsa_topk_out[il];
        if (n_outputs_prev > 0 && out.width != 0 && out.width != width) {
            // Mid-batch width change (e.g. dense -> sparse transition across ubatches); skip safely.
            continue;
        }
        const size_t need = (size_t) n_outputs_all * (size_t) width;
        if (out.data.size() < need) {
            if (out.data.capacity() < need && sched) {
                // Synchronize any in-flight async D2H copies into out.data before reallocating.
                ggml_backend_sched_synchronize(sched.get());
            }
            out.data.resize(need);
        }
        out.width  = width;
        out.n_rows = (uint32_t) n_outputs_all;

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);

        const uint32_t t_rows = (uint32_t) ggml_nrows(t);
        const uint32_t t_row0 = (cparams.embeddings_layer_inp_tail_rows > 0 && ubatch.n_tokens > t_rows)
                ? (ubatch.n_tokens - t_rows) : 0u;
        int64_t out_r = 0;
        const size_t row_bytes = (size_t) width * sizeof(int32_t);
        for (uint32_t r = 0; r < ubatch.n_tokens; ++r) {
            if (!ubatch.output || !ubatch.output[r]) {
                continue;
            }
            GGML_ASSERT(n_outputs_prev + out_r < n_outputs_all);
            int32_t * dst_row = out.data.data() + (size_t) (n_outputs_prev + out_r) * width;
            if (r < t_row0) {
                std::fill_n(dst_row, width, -1);
            } else {
                ggml_backend_tensor_get_async(
                        backend, t,
                        dst_row,
                        (size_t) (r - t_row0) * t->nb[1],
                        row_bytes);
            }
            ++out_r;
        }
    }
}

void llama_context::extract_aux_logits(const llm_graph_result * res, const llama_ubatch & ubatch) {
    ggml_tensor * t_aux_logits = res->get_aux_logits();

    if (t_aux_logits == nullptr) {
        return;
    }

    const int64_t  n_vocab = model.vocab.n_tokens();
    const uint32_t n_rows  = aux_head.n_rows;

    GGML_ASSERT(ubatch.n_seqs_unq > 0);
    GGML_ASSERT(t_aux_logits->ne[1] == (int64_t) ubatch.n_seqs_unq*n_rows);

    // t_aux_logits is the independent aux head matmul output
    ggml_backend_t backend = sched_tensor_backend(sched.get(), t_aux_logits);
    GGML_ASSERT(backend != nullptr);

    const size_t row_bytes = (size_t) n_vocab*sizeof(float);
    const size_t seq_bytes = n_rows*row_bytes;

    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[s];

        // the host logits channel is indexed by cparams.n_seq_max, not LLAMA_MAX_SEQ: a unified-KV
        // decode may legally carry a seq_id above that capacity, which has no aux output slot
        if (seq_id < 0 || (size_t) seq_id >= aux_head.logits_valid.size()) {
            continue;
        }

        // only a sequence whose aux rows were uploaded for this verify may publish aux logits;
        // a prefill decode or a stale upload must not become the next pool source
        if ((size_t) seq_id >= aux_head.hidden_valid.size() || !aux_head.hidden_valid[seq_id]) {
            continue;
        }

        const size_t dst_off = (size_t) seq_id*n_rows*n_vocab;
        GGML_ASSERT(dst_off + n_rows*n_vocab <= aux_head.logits.size);

        // row block s of the view <-> sequence seq_id
        ggml_backend_tensor_get_async(backend, t_aux_logits, aux_head.logits.data + dst_off, (size_t) s*seq_bytes, seq_bytes);

        aux_head.logits_valid[seq_id] = 1;
        // the upload has been consumed by this decode; it must not be reused by the next one
        aux_head.hidden_valid[seq_id] = 0;
    }
}

void llama_context::extract_aux_top_k(const llm_graph_result * res, const llama_ubatch & ubatch) {
    ggml_tensor * t_ids  = res->get_aux_top_k_ids();
    ggml_tensor * t_vals = res->get_aux_top_k_vals();

    if (t_ids == nullptr || t_vals == nullptr || aux_head.top_k == 0) {
        return;
    }

    // prototype: the target graph builds the top-k channel for a single sequence only
    GGML_ASSERT(ubatch.n_seqs_unq == 1 && "T20: aux top-k channel supports n_seqs_unq == 1");

    const uint32_t k = aux_head.top_k;
    GGML_ASSERT(t_ids ->ne[0] == 3*(int64_t) k);
    GGML_ASSERT(t_vals->ne[0] == 4*(int64_t) k);

    const llama_seq_id seq_id = ubatch.seq_id_unq[0];
    // the top-k channel has one slot per cparams.n_seq_max; skip legal unified-KV ids above it
    if (seq_id < 0 || (size_t) seq_id >= aux_head.top_k_valid.size()) {
        return;
    }

    // same rule as the F32 channel: only an upload made for this verify may become a pool source
    if ((size_t) seq_id >= aux_head.hidden_valid.size() || !aux_head.hidden_valid[seq_id]) {
        return;
    }

    ggml_backend_t backend_ids  = sched_tensor_backend(sched.get(), t_ids);
    ggml_backend_t backend_vals = sched_tensor_backend(sched.get(), t_vals);
    GGML_ASSERT(backend_ids != nullptr && backend_vals != nullptr);

    ggml_backend_tensor_get_async(backend_ids,  t_ids,  aux_head.top_k_ids .data() + (size_t) seq_id*3*k, 0, (size_t) 3*k*sizeof(int32_t));
    ggml_backend_tensor_get_async(backend_vals, t_vals, aux_head.top_k_vals.data() + (size_t) seq_id*4*k, 0, (size_t) 4*k*sizeof(float));

    aux_head.top_k_valid[seq_id] = 1;
    aux_head.hidden_valid[seq_id] = 0;
}

bool llama_context::extract_dflash_sel(const llm_graph_result * res, const llama_ubatch & ubatch, size_t n_tokens_prev) {
    ggml_tensor * t_cand  = res->get_dflash_sel_cand();
    ggml_tensor * t_unary = res->get_dflash_sel_unary();
    ggml_tensor * t_gate  = res->get_dflash_sel_gate();
    if (t_cand == nullptr || t_unary == nullptr || t_gate == nullptr) {
        dflash_sel.valid = false;
        return false;
    }
    if (ubatch.n_seqs_unq == 0) {
        dflash_sel.valid = false;
        return false;
    }

    const int32_t top_k = (int32_t) model.hparams.dflash_selector_top_k;
    const int32_t rank  = (int32_t) model.hparams.dflash_selector_rank;
    const int32_t n_blocks = (int32_t) ubatch.n_seqs_unq;
    if (top_k <= 0 || rank <= 0 || n_blocks <= 0 || (ubatch.n_tokens % n_blocks) != 0) {
        dflash_sel.valid = false;
        return false;
    }

    const int32_t tokens_per_block = (int32_t) ubatch.n_tokens / n_blocks;
    const int32_t pos_offset = res->dflash_sel_pos_offset;
    const int32_t block_size = res->dflash_sel_block_size;
    const int32_t sel_per_block = pos_offset > 0 ? (block_size - pos_offset) : tokens_per_block;
    const int32_t n_sel_tokens  = sel_per_block * n_blocks;

    if (sel_per_block <= 0 || n_sel_tokens <= 0 ||
        t_cand->type != GGML_TYPE_I32 || t_unary->type != GGML_TYPE_F32 || t_gate->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(t_cand) || !ggml_is_contiguous(t_unary) || !ggml_is_contiguous(t_gate) ||
        t_cand->ne[0] != top_k || t_cand->ne[1] != n_sel_tokens ||
        ggml_nelements(t_unary) != (int64_t) top_k * n_sel_tokens ||
        t_gate->ne[0] != rank || t_gate->ne[1] != n_sel_tokens) {
        dflash_sel.valid = false;
        return false;
    }

    ggml_backend_t b_cand  = sched_tensor_backend(sched.get(), t_cand);
    ggml_backend_t b_unary = sched_tensor_backend(sched.get(), t_unary);
    ggml_backend_t b_gate  = sched_tensor_backend(sched.get(), t_gate);
    if (b_cand == nullptr || b_unary == nullptr || b_gate == nullptr) {
        dflash_sel.valid = false;
        return false;
    }

    // Drain any prior unconsumed async readback before writing or resizing host vectors.
    if (dflash_sel.async_pending) {
        synchronize();
        dflash_sel.async_pending = false;
    }

    size_t sel_offset = 0;
    if (n_tokens_prev > 0) {
        if (!dflash_sel.valid ||
            dflash_sel.sel_per_block != sel_per_block ||
            dflash_sel.block_size    != block_size ||
            dflash_sel.pos_offset    != pos_offset ||
            dflash_sel.logit_scale   != res->dflash_sel_logit_scale) {
            dflash_sel.valid = false;
            return false;
        }
        sel_offset = (size_t) dflash_sel.n_sel_tokens;
    } else {
        dflash_sel.n_sel_tokens  = 0;
        dflash_sel.n_blocks      = 0;
        dflash_sel.sel_per_block = sel_per_block;
        dflash_sel.block_size    = block_size;
        dflash_sel.pos_offset    = pos_offset;
        dflash_sel.logit_scale   = res->dflash_sel_logit_scale;
    }

    const size_t new_sel_tokens = sel_offset + (size_t) n_sel_tokens;
    dflash_sel.cand .resize(new_sel_tokens * (size_t) top_k);
    dflash_sel.unary.resize(new_sel_tokens * (size_t) top_k);
    dflash_sel.gate .resize(new_sel_tokens * (size_t) rank);

    if (b_cand == b_unary && b_cand == b_gate) {
        ggml_backend_synchronize(b_cand);
        ggml_backend_tensor_get(t_cand,  dflash_sel.cand .data() + sel_offset * (size_t) top_k, 0, (size_t) top_k * n_sel_tokens * sizeof(int32_t));
        ggml_backend_tensor_get(t_unary, dflash_sel.unary.data() + sel_offset * (size_t) top_k, 0, (size_t) top_k * n_sel_tokens * sizeof(float));
        ggml_backend_tensor_get(t_gate,  dflash_sel.gate .data() + sel_offset * (size_t) rank,  0, (size_t) rank  * n_sel_tokens * sizeof(float));
        dflash_sel.async_pending = false;
    } else {
        ggml_backend_tensor_get_async(b_cand,  t_cand,  dflash_sel.cand .data() + sel_offset * (size_t) top_k, 0, (size_t) top_k * n_sel_tokens * sizeof(int32_t));
        ggml_backend_tensor_get_async(b_unary, t_unary, dflash_sel.unary.data() + sel_offset * (size_t) top_k, 0, (size_t) top_k * n_sel_tokens * sizeof(float));
        ggml_backend_tensor_get_async(b_gate,  t_gate,  dflash_sel.gate .data() + sel_offset * (size_t) rank,  0, (size_t) rank  * n_sel_tokens * sizeof(float));
        dflash_sel.async_pending = true;
    }

    dflash_sel.n_sel_tokens  = (int32_t) new_sel_tokens;
    dflash_sel.n_blocks     += n_blocks;
    dflash_sel.valid         = true;
    return true;
}

bool llama_context::extract_dspark_sl(
        const llm_graph_result * res,
        const llama_ubatch & ubatch,
        int64_t n_outputs,
        int64_t n_outputs_prev,
        int64_t n_outputs_all) {
    ggml_tensor * t_tok = res->get_dspark_sl_tokens();
    ggml_tensor * t_log = res->get_dspark_sl_logits();
    if (t_tok == nullptr || t_log == nullptr || n_outputs <= 0 || n_outputs_all <= 0) {
        dspark_sl.valid = false;
        return false;
    }
    if (t_tok->type != GGML_TYPE_I32 || t_log->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(t_tok) || !ggml_is_contiguous(t_log) ||
        ggml_nelements(t_tok) != (int64_t) ubatch.n_tokens ||
        ggml_nelements(t_log) != (int64_t) ubatch.n_tokens ||
        n_outputs > (int64_t) ubatch.n_tokens ||
        n_outputs_prev + n_outputs > n_outputs_all) {
        dspark_sl.valid = false;
        return false;
    }

    ggml_backend_t b_tok = sched_tensor_backend(sched.get(), t_tok);
    ggml_backend_t b_log = sched_tensor_backend(sched.get(), t_log);
    if (b_tok == nullptr || b_log == nullptr) {
        dspark_sl.valid = false;
        return false;
    }

    // Drain any prior unconsumed async readback before resizing/writing host vectors.
    if (dspark_sl.async_pending) {
        synchronize();
    }

    if (n_outputs_prev == 0 || (int64_t) dspark_sl.tokens.size() < n_outputs_all) {
        dspark_sl.tokens.resize((size_t) n_outputs_all, LLAMA_TOKEN_NULL);
        dspark_sl.logits.resize((size_t) n_outputs_all, 0.0f);
        dspark_sl.probs .resize((size_t) n_outputs_all, 1.0f);
    }

    bool prefix_outputs = (n_outputs == (int64_t) ubatch.n_tokens);
    if (!prefix_outputs && ubatch.output != nullptr) {
        prefix_outputs = true;
        for (int64_t i = 0; i < n_outputs; ++i) {
            if (!ubatch.output[i]) {
                prefix_outputs = false;
                break;
            }
        }
    }

    if (prefix_outputs) {
        ggml_backend_tensor_get_async(b_tok, t_tok, dspark_sl.tokens.data() + n_outputs_prev, 0, (size_t) n_outputs * sizeof(llama_token));
        ggml_backend_tensor_get_async(b_log, t_log, dspark_sl.logits.data() + n_outputs_prev, 0, (size_t) n_outputs * sizeof(float));
        std::fill_n(dspark_sl.probs.data() + n_outputs_prev, (size_t) n_outputs, 1.0f);
        dspark_sl.async_pending = true;
    } else {
        std::vector<llama_token> all_tok(ubatch.n_tokens);
        std::vector<float>       all_log(ubatch.n_tokens);
        ggml_backend_tensor_get_async(b_tok, t_tok, all_tok.data(), 0, (size_t) ubatch.n_tokens * sizeof(llama_token));
        ggml_backend_tensor_get_async(b_log, t_log, all_log.data(), 0, (size_t) ubatch.n_tokens * sizeof(float));
        synchronize();
        int64_t dst_i = n_outputs_prev;
        for (uint32_t i = 0; i < ubatch.n_tokens && dst_i < n_outputs_prev + n_outputs; ++i) {
            if (ubatch.output == nullptr || ubatch.output[i]) {
                dspark_sl.tokens[dst_i] = all_tok[i];
                dspark_sl.logits[dst_i] = all_log[i];
                dspark_sl.probs [dst_i] = 1.0f;
                ++dst_i;
            }
        }
        if (dst_i != n_outputs_prev + n_outputs) {
            dspark_sl.valid = false;
            return false;
        }
    }

    dspark_sl.valid = true;
    return true;
}

static const float * dflash_sel_dequant_row(const ggml_tensor * t, int32_t row_idx, std::vector<float> & scratch) {
    const uint8_t * raw = (const uint8_t *) t->data + (size_t) row_idx * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        return reinterpret_cast<const float *>(raw);
    }
    const auto * traits = ggml_get_type_traits(t->type);
    GGML_ASSERT(traits != nullptr && traits->to_float != nullptr);
    traits->to_float(raw, scratch.data(), (int64_t) t->ne[0]);
    return scratch.data();
}

static float dflash_sel_dot_f32(const float * a, const float * b, int32_t n) {
    int32_t d = 0;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n; d += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d + 0), vld1q_f32(b + d + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; d < n; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

#if defined(__aarch64__)
// 0-ULP bit-exact fused Q8_0 dequantize * gate -> cond_buf (matches dequantize_row_q8_0 + mul).
static void dflash_sel_mul_q8_0_f32(float * dst, const uint8_t * raw_q8_0, const float * gate, int32_t n) {
    const int32_t nb = n >> 5;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q8_0 + (size_t) b * 34u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const int8x16_t q01 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2u));
        const int8x16_t q23 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18u));
        const int16x8_t s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        vst1q_f32(dst + off +  0, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd), vld1q_f32(gate + off +  0)));
        vst1q_f32(dst + off +  4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd), vld1q_f32(gate + off +  4)));
        vst1q_f32(dst + off +  8, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd), vld1q_f32(gate + off +  8)));
        vst1q_f32(dst + off + 12, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd), vld1q_f32(gate + off + 12)));
        vst1q_f32(dst + off + 16, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd), vld1q_f32(gate + off + 16)));
        vst1q_f32(dst + off + 20, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd), vld1q_f32(gate + off + 20)));
        vst1q_f32(dst + off + 24, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd), vld1q_f32(gate + off + 24)));
        vst1q_f32(dst + off + 28, vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd), vld1q_f32(gate + off + 28)));
    }
}

// 0-ULP bit-exact fused Q8_0 x F32 dot product (matches dequantize_row_q8_0 + dflash_sel_dot_f32).
static float dflash_sel_dot_q8_0_f32(const float * a, const uint8_t * raw_q8_0, int32_t n) {
    const int32_t nb = n >> 5;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * blk = raw_q8_0 + (size_t) b * 34u;
        ggml_fp16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float32x4_t vd = vdupq_n_f32(ggml_fp16_to_fp32(d_bits));

        const int8x16_t q01 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2u));
        const int8x16_t q23 = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18u));
        const int16x8_t s0  = vmovl_s8(vget_low_s8(q01));
        const int16x8_t s1  = vmovl_s8(vget_high_s8(q01));
        const int16x8_t s2  = vmovl_s8(vget_low_s8(q23));
        const int16x8_t s3  = vmovl_s8(vget_high_s8(q23));

        const int32_t off = b << 5;
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  0), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off +  4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off +  8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + off + 24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + off + 28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

static inline void dflash_sel_prefetch_row(const uint8_t * ptr, size_t nbytes) {
#if defined(__GNUC__) || defined(__clang__)
    for (size_t off = 0; off < nbytes; off += 64u) {
        __builtin_prefetch(ptr + off, 0, 0);
    }
#else
    (void) ptr;
    (void) nbytes;
#endif
}

int32_t llama_context::dflash_selector_decode_chain(
        int32_t       block_idx,
        llama_token   anchor_token,
        float         p_min,
        llama_token * out_tokens,
        int32_t       max_tokens,
        int32_t       n_base,
        float         p_min_ext) {
    if (dflash_sel.async_pending) {
        synchronize();
        dflash_sel.async_pending = false;
    }

    if (!dflash_sel.valid) {
        return -1;
    }
    if (out_tokens == nullptr || max_tokens <= 0) {
        return 0;
    }
    if (block_idx < 0 || block_idx >= dflash_sel.n_blocks) {
        return -1;
    }

    const ggml_tensor * prev_t = model.dflash_selector_prev;
    const ggml_tensor * next_t = model.dflash_selector_next;
    if (prev_t == nullptr || next_t == nullptr ||
        prev_t->data == nullptr || next_t->data == nullptr ||
        prev_t->extra != nullptr || next_t->extra != nullptr) {
        return -1;
    }

    const int32_t top_k = (int32_t) model.hparams.dflash_selector_top_k;
    const int32_t rank  = (int32_t) model.hparams.dflash_selector_rank;
    if (top_k <= 0 || rank <= 0 || prev_t->ne[0] != rank || next_t->ne[0] != rank) {
        return -1;
    }
    if (anchor_token < 0 || anchor_token >= prev_t->ne[1]) {
        return -1;
    }

    const int32_t * shortlist = nullptr;
    int64_t n_shortlist = 0;
    if (model.dflash_shortlist_ids != nullptr) {
        if (model.dflash_shortlist_ids->data == nullptr ||
            model.dflash_shortlist_ids->extra != nullptr ||
            model.dflash_shortlist_ids->type != GGML_TYPE_I32) {
            return -1;
        }
        shortlist   = (const int32_t *) model.dflash_shortlist_ids->data;
        n_shortlist = model.dflash_shortlist_ids->ne[0];
    }

    auto & prev_buf = dflash_sel.prev_buf;
    auto & next_buf = dflash_sel.next_buf;
    auto & cond_buf = dflash_sel.cond_buf;
    auto & scores   = dflash_sel.scores_buf;
    auto & cands    = dflash_sel.cands_buf;
    prev_buf.resize(rank);
    next_buf.resize(rank);
    cond_buf.resize(rank);
    scores  .resize(top_k);
    cands   .resize(top_k);

    const float scale = dflash_sel.logit_scale != 0.0f ? dflash_sel.logit_scale : 1.0f;
    const uint8_t * next_base = (const uint8_t *) next_t->data;
    const size_t    next_nb1  = next_t->nb[1];
#if defined(__aarch64__)
    const uint8_t * prev_base = (const uint8_t *) prev_t->data;
    const size_t    prev_nb1  = prev_t->nb[1];
    const bool prev_fast_q8_0 = (prev_t->type == GGML_TYPE_Q8_0) && ((rank & 31) == 0);
    const bool next_fast_q8_0 = (next_t->type == GGML_TYPE_Q8_0) && ((rank & 31) == 0);
#endif
    llama_token pred_tok = anchor_token;
    float cum_p = 1.0f;
    int32_t n_out = 0;

    for (int32_t i = 1; i < dflash_sel.block_size && n_out < max_tokens; ++i) {
        const int32_t rel = i - dflash_sel.pos_offset;
        if (rel < 0 || rel >= dflash_sel.sel_per_block) {
            break;
        }
        const size_t sel_idx = (size_t) block_idx * dflash_sel.sel_per_block + (size_t) rel;
        const int32_t * cand_row  = dflash_sel.cand .data() + sel_idx * (size_t) top_k;
        const float   * unary_row = dflash_sel.unary.data() + sel_idx * (size_t) top_k;
        const float   * gate_row  = dflash_sel.gate .data() + sel_idx * (size_t) rank;

        if (pred_tok < 0 || pred_tok >= prev_t->ne[1]) {
            return -1;
        }

        // Resolve candidate IDs up front and prefetch the first few next_t rows while building cond_buf.
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t tok_id = cand_row[k];
            if (shortlist != nullptr) {
                if (tok_id < 0 || tok_id >= n_shortlist) {
                    return -1;
                }
                tok_id = shortlist[tok_id];
            }
            if (tok_id < 0 || tok_id >= next_t->ne[1]) {
                return -1;
            }
            cands[k] = (llama_token) tok_id;
        }
        for (int32_t k = 0; k < top_k && k < 3; ++k) {
            dflash_sel_prefetch_row(next_base + (size_t) cands[k] * next_nb1, next_nb1);
        }

#if defined(__aarch64__)
        if (prev_fast_q8_0) {
            dflash_sel_mul_q8_0_f32(cond_buf.data(), prev_base + (size_t) pred_tok * prev_nb1, gate_row, rank);
        } else {
            const float * prev_f32 = dflash_sel_dequant_row(prev_t, (int32_t) pred_tok, prev_buf);
            int32_t d = 0;
            for (; d + 4 <= rank; d += 4) {
                vst1q_f32(cond_buf.data() + d, vmulq_f32(vld1q_f32(prev_f32 + d), vld1q_f32(gate_row + d)));
            }
            for (; d < rank; ++d) {
                cond_buf[d] = prev_f32[d] * gate_row[d];
            }
        }
#else
        const float * prev_f32 = dflash_sel_dequant_row(prev_t, (int32_t) pred_tok, prev_buf);
        for (int32_t d = 0; d < rank; ++d) {
            cond_buf[d] = prev_f32[d] * gate_row[d];
        }
#endif

        int32_t best_k = 0;
        for (int32_t k = 0; k < top_k; ++k) {
            if (k + 3 < top_k) {
                dflash_sel_prefetch_row(next_base + (size_t) cands[k + 3] * next_nb1, next_nb1);
            }
            const int32_t tok_id = (int32_t) cands[k];
#if defined(__aarch64__)
            const float dot = next_fast_q8_0
                ? dflash_sel_dot_q8_0_f32(cond_buf.data(), next_base + (size_t) tok_id * next_nb1, rank)
                : dflash_sel_dot_f32(cond_buf.data(), dflash_sel_dequant_row(next_t, tok_id, next_buf), rank);
            scores[k] = dot + unary_row[k] * scale;
#else
            const float * next_f32 = dflash_sel_dequant_row(next_t, tok_id, next_buf);
            scores[k] = dflash_sel_dot_f32(cond_buf.data(), next_f32, rank) + unary_row[k] * scale;
#endif
            if (k > 0 && scores[k] > scores[best_k]) {
                best_k = k;
            }
        }

        if (p_min > 0.0f || p_min_ext > 0.0f) {
            float sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                sum += std::exp(scores[k] - scores[best_k]);
            }
            cum_p *= 1.0f / sum;
            if (i >= 2) {
                const float thr = (n_base > 0 && i > n_base && p_min_ext > 0.0f)
                    ? std::max(p_min, p_min_ext)
                    : p_min;
                if (thr > 0.0f && cum_p < thr) {
                    break;
                }
            }
        }

        pred_tok = cands[best_k];
        out_tokens[n_out++] = pred_tok;
    }

    return n_out;
}

int32_t llama_context::dflash_selector_score_step(
        int32_t       block_idx,
        int32_t       step_pos,
        llama_token   pred_token,
        llama_token * out_tokens,
        float       * out_scores,
        int32_t       max_k) {
    if (dflash_sel.async_pending) {
        synchronize();
        dflash_sel.async_pending = false;
    }

    if (!dflash_sel.valid) {
        return -1;
    }
    if (out_tokens == nullptr || out_scores == nullptr || max_k <= 0) {
        return 0;
    }
    if (block_idx < 0 || block_idx >= dflash_sel.n_blocks) {
        return -1;
    }
    if (step_pos <= 0 || step_pos >= dflash_sel.block_size) {
        return 0;
    }

    const int32_t rel = step_pos - dflash_sel.pos_offset;
    if (rel < 0 || rel >= dflash_sel.sel_per_block) {
        return 0;
    }

    const ggml_tensor * prev_t = model.dflash_selector_prev;
    const ggml_tensor * next_t = model.dflash_selector_next;
    if (prev_t == nullptr || next_t == nullptr ||
        prev_t->data == nullptr || next_t->data == nullptr ||
        prev_t->extra != nullptr || next_t->extra != nullptr) {
        return -1;
    }

    const int32_t top_k = (int32_t) model.hparams.dflash_selector_top_k;
    const int32_t rank  = (int32_t) model.hparams.dflash_selector_rank;
    if (top_k <= 0 || rank <= 0 || prev_t->ne[0] != rank || next_t->ne[0] != rank) {
        return -1;
    }
    if (pred_token < 0 || pred_token >= prev_t->ne[1]) {
        return -1;
    }

    const int32_t * shortlist = nullptr;
    int64_t n_shortlist = 0;
    if (model.dflash_shortlist_ids != nullptr) {
        if (model.dflash_shortlist_ids->data == nullptr ||
            model.dflash_shortlist_ids->extra != nullptr ||
            model.dflash_shortlist_ids->type != GGML_TYPE_I32) {
            return -1;
        }
        shortlist   = (const int32_t *) model.dflash_shortlist_ids->data;
        n_shortlist = model.dflash_shortlist_ids->ne[0];
    }

    auto & prev_buf = dflash_sel.prev_buf;
    auto & next_buf = dflash_sel.next_buf;
    auto & cond_buf = dflash_sel.cond_buf;
    prev_buf.resize(rank);
    next_buf.resize(rank);
    cond_buf.resize(rank);

    const float scale = dflash_sel.logit_scale != 0.0f ? dflash_sel.logit_scale : 1.0f;
    const uint8_t * next_base = (const uint8_t *) next_t->data;
    const size_t    next_nb1  = next_t->nb[1];
#if defined(__aarch64__)
    const uint8_t * prev_base = (const uint8_t *) prev_t->data;
    const size_t    prev_nb1  = prev_t->nb[1];
    const bool prev_fast_q8_0 = (prev_t->type == GGML_TYPE_Q8_0) && ((rank & 31) == 0);
    const bool next_fast_q8_0 = (next_t->type == GGML_TYPE_Q8_0) && ((rank & 31) == 0);
#endif

    const size_t sel_idx = (size_t) block_idx * dflash_sel.sel_per_block + (size_t) rel;
    const int32_t * cand_row  = dflash_sel.cand .data() + sel_idx * (size_t) top_k;
    const float   * unary_row = dflash_sel.unary.data() + sel_idx * (size_t) top_k;
    const float   * gate_row  = dflash_sel.gate .data() + sel_idx * (size_t) rank;

    const int32_t n_emit = std::min<int32_t>(top_k, max_k);
    for (int32_t k = 0; k < n_emit; ++k) {
        int32_t tok_id = cand_row[k];
        if (shortlist != nullptr) {
            if (tok_id < 0 || tok_id >= n_shortlist) {
                return -1;
            }
            tok_id = shortlist[tok_id];
        }
        if (tok_id < 0 || tok_id >= next_t->ne[1]) {
            return -1;
        }
        out_tokens[k] = (llama_token) tok_id;
    }
    for (int32_t k = 0; k < n_emit && k < 3; ++k) {
        dflash_sel_prefetch_row(next_base + (size_t) out_tokens[k] * next_nb1, next_nb1);
    }

#if defined(__aarch64__)
    if (prev_fast_q8_0) {
        dflash_sel_mul_q8_0_f32(cond_buf.data(), prev_base + (size_t) pred_token * prev_nb1, gate_row, rank);
    } else {
        const float * prev_f32 = dflash_sel_dequant_row(prev_t, (int32_t) pred_token, prev_buf);
        int32_t d = 0;
        for (; d + 4 <= rank; d += 4) {
            vst1q_f32(cond_buf.data() + d, vmulq_f32(vld1q_f32(prev_f32 + d), vld1q_f32(gate_row + d)));
        }
        for (; d < rank; ++d) {
            cond_buf[d] = prev_f32[d] * gate_row[d];
        }
    }
#else
    const float * prev_f32 = dflash_sel_dequant_row(prev_t, (int32_t) pred_token, prev_buf);
    for (int32_t d = 0; d < rank; ++d) {
        cond_buf[d] = prev_f32[d] * gate_row[d];
    }
#endif

    for (int32_t k = 0; k < n_emit; ++k) {
        if (k + 3 < n_emit) {
            dflash_sel_prefetch_row(next_base + (size_t) out_tokens[k + 3] * next_nb1, next_nb1);
        }
        const int32_t tok_id = (int32_t) out_tokens[k];
#if defined(__aarch64__)
        const float dot = next_fast_q8_0
            ? dflash_sel_dot_q8_0_f32(cond_buf.data(), next_base + (size_t) tok_id * next_nb1, rank)
            : dflash_sel_dot_f32(cond_buf.data(), dflash_sel_dequant_row(next_t, tok_id, next_buf), rank);
        out_scores[k] = dot + unary_row[k] * scale;
#else
        const float * next_f32 = dflash_sel_dequant_row(next_t, tok_id, next_buf);
        out_scores[k] = dflash_sel_dot_f32(cond_buf.data(), next_f32, rank) + unary_row[k] * scale;
#endif
    }

    return n_emit;
}

void llama_context::output_reorder() {
    if (output_swaps.empty()) {
        return;
    }

    if ((dspark_sl.valid && dspark_sl.async_pending) ||
        (greedy_argmax.valid && greedy_argmax.async_pending)) {
        synchronize();
    }

    const uint64_t n_vocab = model.vocab.n_tokens();
    const uint64_t n_embd  = model.hparams.n_embd;

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0 && !greedy_argmax.valid) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd; k++) {
                std::swap(embd.data[i0*n_embd + k], embd.data[i1*n_embd + k]);
            }
        }

        if (embd_pre_norm.size > 0) {
            const uint64_t n_embd_out = model.hparams.n_embd_out();
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_pre_norm.data[i0*n_embd_out + k], embd_pre_norm.data[i1*n_embd_out + k]);
            }
        }

        if (embd_layer_inp.size() > 0 && cparams.embeddings_layer_inp_tail_rows == 0) {
            for (int lid = 0; lid < (int) embd_layer_inp.size(); ++lid) {
                if (embd_layer_inp[lid].size > 0) {
                    for (uint64_t k = 0; k < n_embd; ++k) {
                        std::swap(embd_layer_inp[lid].data[i0*n_embd + k], embd_layer_inp[lid].data[i1*n_embd + k]);
                    }
                }
            }
        }

        for (auto & qt : qsa_topk_out) {
            if (qt.width > 0 && i0 < qt.n_rows && i1 < qt.n_rows) {
                for (uint64_t k = 0; k < qt.width; ++k) {
                    std::swap(qt.data[i0 * qt.width + k], qt.data[i1 * qt.width + k]);
                }
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }

        if (greedy_argmax.valid) {
            if (i0 < greedy_argmax.tokens.size() && i1 < greedy_argmax.tokens.size()) {
                std::swap(greedy_argmax.tokens[i0], greedy_argmax.tokens[i1]);
            }
        }

        if (dspark_sl.valid) {
            if (i0 < dspark_sl.tokens.size() && i1 < dspark_sl.tokens.size()) {
                std::swap(dspark_sl.tokens[i0], dspark_sl.tokens[i1]);
                std::swap(dspark_sl.logits[i0], dspark_sl.logits[i1]);
                std::swap(dspark_sl.probs [i0], dspark_sl.probs [i1]);
            }
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) {
        if (cparams.fused_gdn_ar && cparams.fused_gdn_ch) {
            // Fused GDN uses a single op per layer regardless of n_tokens (~5.4K nodes on 40L Qwen4);
            // 10 * n_tensors (~10.2K) keeps ~1.9x headroom at <=32K while cutting sched/graph_cache RSS >3x.
            // Above 32K on Qwen4, compact sliced QSA+FA (up to 16-32 slices/layer x 10 FA layers up to 1M)
            // adds ~6-9K graph nodes; reserve 20 * n_tensors (~20.4K) so 64K-1M never overflows ctx0.
            const uint32_t mult = (model.arch == LLM_ARCH_QWEN4EXP && cparams.n_ctx > 32768u) ? 20u : 10u;
            return std::max<uint32_t>(8192u, mult * model.n_tensors());
        }
        return std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_DSPINE) {
        return std::max<uint32_t>(4096u, 16u * model.n_tensors());
    }
    uint32_t res = std::max<uint32_t>(1024u, (model.hparams.dflash_selector_rank ? 12u : 8u)*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }
    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    if (!gf_res_reserve) {
        const size_t max_nodes = this->graph_max_nodes(std::min(cparams.n_ctx, cparams.n_ubatch));
        gf_res_reserve.reset(new llm_graph_result(max_nodes));
    }
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        n_outputs = std::max(n_outputs, n_tokens);

        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // when the scheduler is reset, we cannot reuse the old graph, so we invalidate all cached graphs and restore slot 0
    graph_cache_invalidate();
    ggml_backend_sched_reset(sched.get());

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // set one output token per sequence in order to activate all backend samplers
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_ids[i];
        ubatch.output[i] = true;
    }

    auto * res = get_gf_res_reserve();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type), /*reserve=*/ true);

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                          bool             reserve) const {
    const auto rproj_snap = model.get_residual_proj_snapshot();

    return {
        /*.arch        =*/ model.arch,
        /*.ctx         =*/ this,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.moe_slots   =*/ moe_slots.get(),
        // MoE-SSD 阶段：批宽落在窗口覆盖范围内时才是「窗口阶段」。
        //
        // 判据必须与 llama-moe-slot 的 window_mode **逐字一致** —— 它同时决定运行期
        // 往哪段槽位写、以及建图用哪套张量（每层 `.dec` 视图 vs prefill 共享视图）。
        // 两处不一致 → 张量所指的槽段与实际写入的槽段错位 → 静默读错专家权重。
        // n_tokens 本身不足以判断（单 token 的 prefill 与 decode 都是 1），
        // 所以用运行期解析出来的同一个 window_max_rows。
        /*.moe_decode_phase =*/ moe_slots != nullptr &&
                                (moe_slots->full_resident_identity() ||
                                 (moe_slots->decode_window() > 0 &&
                                  (int64_t) ubatch.n_tokens <= moe_slots->window_max_rows())),
        /*.moe_window_max_rows =*/ moe_slots != nullptr && moe_slots->decode_window() > 0 &&
                                   !moe_slots->full_resident_identity()
                                   ? moe_slots->window_max_rows() : 0,
        /*.moe_prefill_warmed =*/ moe_slots != nullptr && moe_slots->prefill_cache_warmed(),
        /*.moe_prefill_pf_all_rows =*/ moe_slots != nullptr ? moe_slots->prefill_prefetch_all_rows_for_chunk() : -1,
        /*.moe_prefill_pf_topk =*/ moe_slots != nullptr
            ? moe_slots->prefill_prefetch_topk_for_chunk((int32_t) ubatch.n_tokens, (int32_t) model.hparams.n_expert_used)
            : 0,
        /*.moe_window_generation =*/ moe_slots != nullptr ? moe_slots->window_generation() : 0,
        /*.moe_dsp_fastpath_generation =*/ moe_slots != nullptr ? moe_slots->dsp_fastpath_generation() : 0,
        /*.residual_proj_generation =*/ rproj_snap.gen,
        /*.residual_proj_scale =*/ rproj_snap.scale,
        /*.residual_proj =*/ rproj_snap.proj,
        /*.cross       =*/ &cross,
        // draft-pool A4: aux head rows. The rows are not part of the batch; the graph only needs
        // the row count and the stable host buffer pointer. Both are part of allow_reuse(), so
        // enabling/disabling aux rows (or reallocating the host buffer) rebuilds the graph.
        /*.aux_rows    =*/ aux_head.n_rows,
        /*.aux_hidden  =*/ aux_head.n_rows > 0 && !aux_head.hidden.empty() ? aux_head.hidden.data() : nullptr,
        /*.aux_n_seq_max =*/ (uint32_t) this->n_seq_max(),
        /*.aux_valid   =*/ aux_head.n_rows > 0 && !aux_head.hidden_valid.empty() ? aux_head.hidden_valid.data() : nullptr,
        /*.aux_top_k   =*/ aux_head.top_k,
        // draft-pool A4 topology: context-owned, part of allow_reuse(). The mutable pool contents
        // (ids/anchor/mode) are read by the graph input from the same context at set_input().
        /*.a4_armed     =*/ dflash_a4_state.armed,
        // Only the real draft decode may carry the per-decode marker. graph_reserve() builds a
        // dummy batch (cparams.n_ubatch rows); passing the marker there would make DFlash reject
        // the reservation graph before the actual A4 block is ever decoded.
        /*.a4_decode    =*/ !reserve && dflash_a4_state.decode_active,
        /*.a4_pool_mode =*/ dflash_a4_state.pool_mode,
        /*.a4_n_pool    =*/ dflash_a4_state.n_pool,
        /*.a4_head_k    =*/ dflash_a4_state.head_k,
        /*.a4_aux_rows  =*/ dflash_a4_state.aux_rows,
        /*.a4_block_rows=*/ dflash_a4_state.block_rows,
        /*.dflash_fused_inject =*/ !reserve && dflash_fused_inject,
        /*.greedy_argmax       =*/ !reserve && greedy_argmax_enabled && model.arch != LLM_ARCH_DFLASH && sampling.samplers.empty() && n_outputs > 0,
        /*.embeddings_layer_inp_skip      =*/ !reserve && embeddings_layer_inp_skip,
        /*.embeddings_layer_inp_tail_rows =*/ cparams.embeddings_layer_inp_tail_rows,
        /*.dspine_active           =*/ !reserve && dspine_step_state.active,
        /*.dspine_n_seq            =*/ dspine_step_state.n_seq,
        /*.dspine_n_prop_active    =*/ dspine_step_state.n_prop_active,
        /*.dspine_valid_prev       =*/ dspine_step_state.valid_prev,
        /*.dspine_qsa_n_kv         =*/ dspine_step_state.qsa_n_kv_cap,
        /*.dspine_tail_steps       =*/ dspine_step_state.tail_steps,
        /*.dspine_pass1_topk       =*/ dspine_step_state.pass1_topk,
        /*.dspine_no_bridge        =*/ dspine_step_state.no_bridge,
        /*.dspine_use_ext_clsm     =*/ dspine_step_state.use_ext_clsm,
        /*.dspine_capture_debug    =*/ dspine_step_state.capture_debug,
        /*.dspine_has_gdn_state    =*/ dspine_step_state.has_gdn_state,
        /*.dspine_gdn_from_snap    =*/ dspine_step_state.gdn_from_snap,
        /*.dspine_qsa_fa_mode      =*/ dspine_step_state.qsa_fa_mode,
        /*.dspine_qsa_rot_k_n      =*/ dspine_step_state.qsa_rot_k_n,
        /*.dspine_qsa_rot_v_n      =*/ dspine_step_state.qsa_rot_v_n,
        /*.dspine_tgt_kv_gen       =*/ dspine_step_state.tgt_kv_gen,
        /*.dspine_tgt_recr_gen     =*/ dspine_step_state.tgt_recr_gen,
        /*.dspine_tgt_kv_alloc     =*/ dspine_step_state.tgt_kv_alloc,
        /*.dspine_tgt_kv_n_stream  =*/ dspine_step_state.tgt_kv_n_stream,
        /*.dspine_has_core_cache   =*/ dspine_step_state.t_lm_core != nullptr &&
                                       (model.dspine.bridge_cluster_toks == nullptr || dspine_step_state.t_emb_core_t != nullptr),
        /*.dspine_has_tok_embd_dev =*/ dspine_step_state.t_tok_embd_dev != nullptr,
        /*.dspine_use_host_embd    =*/ dspine_step_state.use_host_embd,
        /*.dspine_use_selector     =*/ dspine_step_state.use_selector,
        /*.dspine_use_minitail     =*/ dspine_step_state.use_minitail,
        /*.dspine_sel_topk         =*/ dspine_step_state.sel_topk,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        if (moe_slots) {
            ggml_backend_sched_synchronize(sched.get());
            moe_slots->discard_deferred();
        }
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

static inline bool tensor_supports_direct_host_io(const ggml_tensor * tensor) {
    return tensor != nullptr &&
           tensor->buffer != nullptr &&
           tensor->data != nullptr &&
           ggml_backend_buffer_is_host_addressable(tensor->buffer) &&
           ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static size_t state_io_thread_count(size_t n_slices, size_t total_bytes, int32_t configured_threads) {
    if (n_slices <= 1u || total_bytes < 4u * 1024u * 1024u) {
        return 1u;
    }
    if (configured_threads >= 1) {
        return std::min<size_t>(n_slices, (size_t) std::min<int32_t>(configured_threads, 16));
    }
    const size_t hw = (size_t) std::max(1u, std::thread::hardware_concurrency());
    const size_t cap = (hw >= 6u) ? std::min<size_t>(hw - 2u, 6u) : hw;
    return std::min<size_t>({ n_slices, cap, 6u });
}

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size == 0) {
            return;
        }
        // Fast zero-copy path for host-addressable non-weight tensors (CPU / Hexagon rpcmem / Metal shared).
        // Callers synchronize backends before state serialization so tensor->data is coherent.
        if (tensor_supports_direct_host_io(tensor)) {
            write((const uint8_t *) tensor->data + offset, size);
            return;
        }
        // Bounded chunk streaming (<= 4 MiB) to avoid large transient heap spikes under mobile memory pressure.
        constexpr size_t kChunkBytes = 4 * 1024 * 1024;
        const size_t buf_cap = std::min(size, kChunkBytes);
        if (temp_buffer.size() < buf_cap) {
            temp_buffer.resize(buf_cap);
        }
        size_t done = 0;
        while (done < size) {
            const size_t cur = std::min(buf_cap, size - done);
            ggml_backend_tensor_get(tensor, temp_buffer.data(), offset + done, cur);
            write(temp_buffer.data(), cur);
            done += cur;
        }
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    explicit llama_io_read_file(llama_file * f, int32_t io_threads = 0) : file(f), configured_io_threads(io_threads) {
        cursor = file->tell();
        if (cursor > file->size()) {
            throw std::runtime_error("state data starts past end of file");
        }
        remaining = file->size() - cursor;
        use_pread = file->pread_supported() && !file->has_direct_io();
        if (use_pread) {
            file->advise_sequential();
        }
    }

    void read(void * dst, size_t size) override {
        if (size == 0) {
            return;
        }
        // Tensor reads require exact lengths, even when the file backend permits a short read.
        if (size > remaining) {
            throw std::runtime_error("unexpected end of state file");
        }
        if (!use_pread) {
            file->read_raw(dst, size);
            cursor    += size;
            remaining -= size;
            size_read += size;
            return;
        }

        uint8_t * out = reinterpret_cast<uint8_t *>(dst);
        while (size > 0) {
            if (cursor >= meta_off && cursor < meta_off + meta_len) {
                const size_t avail = std::min(size, (meta_off + meta_len) - cursor);
                std::memcpy(out, meta_buf.data() + (cursor - meta_off), avail);
                out       += avail;
                cursor    += avail;
                remaining -= avail;
                size_read += avail;
                size      -= avail;
                continue;
            }
            constexpr size_t kDirectThreshold = 32u * 1024u;
            if (size >= kDirectThreshold) {
                if (!file->pread_raw(out, size, cursor)) {
                    throw std::runtime_error("unexpected end of state file");
                }
                cursor    += size;
                remaining -= size;
                size_read += size;
                size       = 0;
                break;
            }
            const size_t want = std::min(remaining, std::max(size, meta_window));
            meta_buf.resize(want);
            if (!file->pread_raw(meta_buf.data(), want, cursor)) {
                throw std::runtime_error("unexpected end of state file");
            }
            meta_off    = cursor;
            meta_len    = want;
            meta_window = std::min<size_t>(meta_window * 2u, 64u * 1024u);
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size == 0) {
            return;
        }
        if (size > remaining) {
            throw std::runtime_error("unexpected end of state file");
        }
        // Fast zero-copy path for host-addressable non-weight tensors (CPU / Hexagon rpcmem / Metal shared).
        if (tensor_supports_direct_host_io(tensor)) {
            constexpr size_t kMinDeferBytes = 64u * 1024u;
            if (use_pread && size >= kMinDeferBytes) {
                pending_reads.push_back({ cursor, reinterpret_cast<uint8_t *>(tensor->data) + offset, size });
                pending_bytes += size;
                cursor        += size;
                remaining     -= size;
                size_read     += size;
                // Keep inter-tensor metadata probes compact (1 page) instead of reading ahead 64 KiB.
                meta_len       = 0;
                meta_window    = 4096u;
                return;
            }
            read(reinterpret_cast<uint8_t *>(tensor->data) + offset, size);
            return;
        }
        // Bounded chunk streaming (<= 4 MiB) to avoid large transient heap spikes on restore.
        constexpr size_t kChunkBytes = 4 * 1024 * 1024;
        const size_t buf_cap = std::min(size, kChunkBytes);
        if (temp_buffer.size() < buf_cap) {
            temp_buffer.resize(buf_cap);
        }
        size_t done = 0;
        while (done < size) {
            const size_t cur = std::min(buf_cap, size - done);
            read(temp_buffer.data(), cur);
            ggml_backend_tensor_set(tensor, temp_buffer.data(), offset + done, cur);
            done += cur;
        }
    }

    void flush() override {
        if (pending_reads.empty()) {
            return;
        }
        constexpr size_t kSliceBytes = 2u * 1024u * 1024u;
        std::vector<pending_read> slices;
        slices.reserve(pending_reads.size() + pending_bytes / kSliceBytes + 1u);
        for (const auto & pr : pending_reads) {
            size_t off = 0;
            while (off < pr.size) {
                const size_t cur = std::min(kSliceBytes, pr.size - off);
                slices.push_back({ pr.file_off + off, pr.dst + off, cur });
                off += cur;
            }
        }
        const size_t n_threads = state_io_thread_count(slices.size(), pending_bytes, configured_io_threads);
        pending_reads.clear();
        pending_bytes = 0;

        std::atomic<size_t> next_idx{ 0 };
        std::atomic<bool>   failed{ false };
        auto worker = [&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= slices.size()) {
                    break;
                }
                const auto & s = slices[i];
                if (!file->pread_raw(s.dst, s.size, s.file_off)) {
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
        };

        if (n_threads <= 1u) {
            worker();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_threads - 1u);
            for (size_t t = 1u; t < n_threads; ++t) {
                try {
                    workers.emplace_back(worker);
                } catch (const std::system_error &) {
                    break;
                }
            }
            worker();
            for (auto & th : workers) {
                th.join();
            }
        }

        if (failed.load(std::memory_order_acquire)) {
            throw std::runtime_error("parallel pread failed while restoring state tensors");
        }
    }

    void finish() {
        flush();
        if (use_pread) {
            file->seek(cursor, SEEK_SET);
        }
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    struct pending_read {
        size_t    file_off;
        uint8_t * dst;
        size_t    size;
    };

    llama_file * file;
    int32_t configured_io_threads = 0;
    size_t cursor      = 0;
    size_t remaining   = 0;
    size_t size_read   = 0;
    bool   use_pread   = false;

    std::vector<uint8_t>      meta_buf;
    size_t                    meta_off    = 0;
    size_t                    meta_len    = 0;
    size_t                    meta_window = 4096u;
    std::vector<pending_read> pending_reads;
    size_t                    pending_bytes = 0;
    std::vector<uint8_t>      temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = winfo.size/ggml_element_size(winfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }

                    // release_buffers() + ensure_buffers() frees and reallocates the backing
                    // buffer while reusing the same ggml_tensor* struct in entry.ctx.
                    // Verify live buffer & data pointers so cached views never UAF freed memory.
                    const auto * src1 = org1->view_src;
                    const void * expected_data = (src1 && src1->data)
                        ? (const void *) ((const char *) src1->data + org1->view_offs)
                        : nullptr;
                    if (org0->buffer != (src1 ? src1->buffer : nullptr) || org0->data != expected_data) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = rinfo.size/ggml_element_size(rinfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.n_tensors != mbuf.n_tensors || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
            }
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        synchronize();
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io(&file, runtime_cfg.state_io_threads);
        const size_t n_read = state_read_data(io);
        try {
            io.finish();
        } catch (...) {
            if (memory) {
                memory->clear(true);
            }
            throw;
        }

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    synchronize();
    llama_file file(filepath, "wb", /*use_direct_io=*/ false, /*buffer_size=*/ 2u * 1024u * 1024u);

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);
    file.flush();

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out, llama_state_seq_flags flags, bool already_synced) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        if (n_token_count > 0 && tokens_out != nullptr) {
            file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        } else if (n_token_count > 0) {
            file.seek(sizeof(llama_token) * n_token_count, SEEK_CUR);
        }
        if (n_token_count_out != nullptr) {
            *n_token_count_out = n_token_count;
        }
    }

    // restore the context state
    {
        if (!already_synced) {
            sync_backends_no_perf();
        }
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file, runtime_cfg.state_io_threads);
        const size_t nread = state_seq_read_data(io, seq_id, flags);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        try {
            io.finish();
        } catch (...) {
            if (memory) {
                if (seq_id < 0) {
                    memory->clear(true);
                } else {
                    memory->seq_rm(seq_id, -1, -1);
                    bool any_live = memory->get_used_cells_max_p1() != 0;
                    for (llama_seq_id s = 0; !any_live && s < (llama_seq_id) cparams.n_seq_max; ++s) {
                        if (memory->seq_pos_max(s) >= 0) {
                            any_live = true;
                        }
                    }
                    if (!any_live) {
                        memory->clear(true);
                    }
                }
            }
            throw;
        }
        GGML_ASSERT(nread <= state_size);
        const size_t expected_toks = n_token_count_out ? *n_token_count_out : 0;
        if (n_token_count_out != nullptr) {
            GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * expected_toks == file.tell());
        }
    }

    const size_t pos_end = file.tell();
    if (runtime_cfg.state_io_drop_cache && file.size() >= 32u * 1024u * 1024u) {
        file.advise_dontneed();
    }

    return pos_end;
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count, llama_state_seq_flags flags, size_t prealloc_bytes, bool atomic_rename, bool already_synced) {
    const std::string write_path = atomic_rename ? (std::string(filepath) + ".tmp") : std::string(filepath);
    size_t res = 0;

    if (!already_synced) {
        synchronize();
    }

    try {
        {
            llama_file file(write_path.c_str(), "wb", /*use_direct_io=*/ false, /*buffer_size=*/ 2u * 1024u * 1024u);
            if (prealloc_bytes > 0) {
                file.preallocate(prealloc_bytes);
            }

            file.write_u32(LLAMA_STATE_SEQ_MAGIC);
            file.write_u32(LLAMA_STATE_SEQ_VERSION);

            // save the prompt
            file.write_u32((uint32_t) n_token_count);
            if (n_token_count > 0) {
                file.write_raw(tokens, sizeof(llama_token) * n_token_count);
            }

            // save the context state using stream saving
            llama_io_write_file io(&file);
            state_seq_write_data(io, seq_id, flags);
            file.flush();

            res = file.tell();
            GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());
        }

        if (atomic_rename && std::rename(write_path.c_str(), filepath) != 0) {
            std::remove(write_path.c_str());
            throw std::runtime_error(format("failed to atomically rename '%s' to '%s'", write_path.c_str(), filepath));
        }
    } catch (...) {
        std::remove(write_path.c_str());
        throw;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_RELEASE_BUFFERS) != 0 && memory != nullptr) {
        memory->release_buffers();
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
    }

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        if (!ensure_kv_resident_from_idle_offload()) {
            throw std::runtime_error("failed to restore idle-offloaded KV state before state_write");
        }
        if (!flush_pending_gdn_commit(/*sync_after=*/ true)) {
            throw std::runtime_error("failed to flush deferred GDN state before state_write");
        }
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        if (memory->is_evicted()) {
            if (!memory->ensure_buffers()) {
                throw std::runtime_error("failed to reallocate memory buffers before state_read");
            }
            graph_cache_invalidate();
            last_layout_epoch = current_layout_epoch();
        }
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        if (!ensure_kv_resident_from_idle_offload()) {
            throw std::runtime_error("failed to restore idle-offloaded KV state before state_seq_write");
        }
        if (!flush_pending_gdn_commit(/*sync_after=*/ true)) {
            throw std::runtime_error("failed to flush deferred GDN state before state_seq_write");
        }
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        if (seq_id >= 0) {
            if (!ensure_kv_resident_from_idle_offload()) {
                throw std::runtime_error("failed to restore idle-offloaded KV state before state_seq_read");
            }
        }
        if (memory->is_evicted()) {
            if (!memory->ensure_buffers()) {
                throw std::runtime_error("failed to reallocate memory buffers before state_seq_read");
            }
            graph_cache_invalidate();
            last_layout_epoch = current_layout_epoch();
        }
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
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

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            graph_cache_invalidate();
            auto * res = graph_cache[0].res.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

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

int32_t llama_context::moe_prefill_warm_rows() const {
    return moe_slots ? moe_slots->prefill_warm_rows() : 0;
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

int32_t llama_context::moe_window_width() const {
    return moe_slots ? moe_slots->decode_window() : 0;
}

uint64_t llama_context::moe_window_generation() const {
    return moe_slots ? moe_slots->window_generation() : 0;
}

int64_t llama_context::moe_total_unique() const {
    return moe_slots ? moe_slots->total_unique() : 0;
}

int64_t llama_context::moe_total_miss() const {
    return moe_slots ? moe_slots->total_miss() : 0;
}

int32_t llama_context::moe_window_max_rows() const {
    return (moe_slots && moe_slots->decode_window() > 0 && !moe_slots->full_resident_identity())
        ? moe_slots->window_max_rows()
        : 0;
}

bool llama_context::moe_get_io_telemetry(llama_moe_io_telemetry * out) const {
    if (!moe_slots || !out || moe_slots->full_resident_identity()) {
        return false;
    }
    const int32_t win_w = (int32_t) moe_slots->decode_window();
    out->total_unique      = moe_slots->total_unique();
    out->total_miss        = moe_slots->total_demand_miss();
    out->total_wait_ns     = moe_slots->total_wait_ns();
    out->total_pread_bytes = moe_slots->total_pread_bytes();
    out->window_width      = win_w;
    out->window_max_rows   = win_w > 0 ? (int32_t) moe_slots->window_max_rows() : 0;
    return true;
}

size_t llama_context::moe_pool_bytes() const {
    return moe_slots ? moe_slots->pool_bytes() : 0;
}

size_t llama_context::moe_pressure_full_bytes() const {
    return moe_slots ? moe_slots->pressure_full_bytes() : 0;
}

size_t llama_context::moe_window_bytes() const {
    return moe_slots ? moe_slots->decode_window_bytes() : 0;
}

bool llama_context::moe_resize_window(int32_t width) {
    if (!moe_slots) {
        return false;
    }
    if (!moe_step_ledger.empty()) {
        synchronize();
    }
    return moe_slots->resize_decode_window((int) width);
}

bool llama_context::moe_resize_window_layers(const int32_t * widths, int32_t n_widths) {
    if (!moe_slots || !widths || n_widths <= 0) {
        return false;
    }
    if (!moe_step_ledger.empty()) {
        synchronize();
    }
    return moe_slots->resize_decode_window_layers(
        std::vector<int32_t>(widths, widths + n_widths));
}

int32_t llama_context::moe_layer_cached_experts(int32_t layer) const {
    return moe_slots ? moe_slots->layer_cached_experts(layer) : -1;
}

size_t llama_context::moe_release_window_slabs(size_t target_bytes) {
    if (!moe_slots || moe_slots->decode_in_flight()) {
        return 0;
    }
    synchronize();
    return moe_slots->release_window_slabs(target_bytes);
}

size_t llama_context::moe_restore_window_slabs(size_t target_bytes) {
    if (!moe_slots || moe_slots->decode_in_flight()) {
        return 0;
    }
    synchronize();
    return moe_slots->restore_window_slabs(target_bytes);
}

namespace {
static int64_t kv_pressure_now_us() {
    // Dynamic per-step test-clock hook (mutated mid-lifetime by pressure-ladder tests).
    int64_t ms = 0;
    if (llama_ctx_env::try_parse_int64_exact(std::getenv("LLAMA_MOE_TEST_NOW_MS"), ms)) {
        return ms * 1000;
    }
    return (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long kv_pressure_read_avail_kb() {
    // Dynamic per-step test-meminfo hook (mutated mid-lifetime by pressure-ladder tests).
    int64_t kb_override = 0;
    if (llama_ctx_env::try_parse_int64_exact(std::getenv("LLAMA_MOE_TEST_MEMAVAIL_KB"), kb_override)) {
        return (long) kb_override;
    }
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return -1;
    }
    char line[128];
    long avail_kb = -1;
    while (std::fgets(line, sizeof(line), f)) {
        long kb = 0;
        if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
            avail_kb = kb;
            break;
        }
    }
    std::fclose(f);
    return avail_kb;
}

static size_t kv_memory_live_bytes(const llama_memory_i * mem) {
    if (!mem) {
        return 0;
    }
    size_t total = 0;
    for (const auto & kv : mem->memory_breakdown()) {
        total += kv.second;
    }
    return total;
}

static std::atomic<uint64_t> g_kv_offload_file_seq{ 1 };
} // namespace

llama_kv_cache * llama_context::get_attn_kv_cache() const {
    if (!memory) {
        return nullptr;
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        return hyb->get_mem_attn();
    }
    return dynamic_cast<llama_kv_cache *>(memory.get());
}

std::string llama_context::resolve_kv_offload_dir() const {
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        if (!kv_pressure.offload_dir.empty()) {
            return kv_pressure.offload_dir;
        }
    }
    if (!runtime_cfg.kv_offload_dir.empty()) {
        return runtime_cfg.kv_offload_dir;
    }
    if (!runtime_cfg.tmpdir.empty()) {
        return runtime_cfg.tmpdir;
    }
    return "/tmp";
}

void llama_context::set_kv_offload_dir(const char * dir) {
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.offload_dir = (dir && *dir) ? std::string(dir) : std::string();
    }
    maybe_auto_enable_kv_streaming();
}

bool llama_context::should_auto_enable_kv_streaming() const {
    if (runtime_cfg.kv_streaming == 0) {
        return false;
    }
    if (runtime_cfg.kv_streaming == 1) {
        return true;
    }
    const bool arch_eligible = (model.arch == LLM_ARCH_QWEN4EXP) ||
            (model.arch == LLM_ARCH_QWEN35MOE) ||
            (model.arch == LLM_ARCH_QWEN35) ||
            runtime_cfg.kv_offload_all_arch;
    return arch_eligible && cparams.n_ctx > 131072u;
}

bool llama_context::maybe_auto_enable_kv_streaming() {
    if (!memory || memory->is_evicted() || !should_auto_enable_kv_streaming()) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        if (kv_pressure.mode != LLAMA_KV_OFFLOAD_MODE_NONE) {
            return false;
        }
    }
    llama_kv_cache * attn_kv = get_attn_kv_cache();
    if (!attn_kv || !attn_kv->can_enable_flash_streaming()) {
        return false;
    }
    const std::string dir = resolve_kv_offload_dir();
    if (dir.empty()) {
        return false;
    }
#if !defined(_WIN32)
    if (::access(dir.c_str(), W_OK) != 0) {
        // Defer quietly (e.g. Android before set_kv_offload_dir provides app cache dir).
        return false;
    }
#endif
    const size_t saved = kv_flash_offload(/*idle_full_evict=*/false);
    if (saved > 0) {
        LLAMA_LOG_INFO("%s: auto-activated Flash KV streaming for n_ctx=%u (saved=%.2f MiB, dir=%s)\n",
                __func__, cparams.n_ctx, saved / (1024.0 * 1024.0), dir.c_str());
        return true;
    }
    return false;
}

void llama_context::set_pressure_idle(bool idle) {
    std::lock_guard<std::mutex> lk(pressure_stats_mu);
    kv_pressure.pressure_idle = idle;
}

void llama_context::set_moe_pressure_test_delegate(moe_pressure_test_delegate delegate) {
    std::lock_guard<std::mutex> lk(pressure_stats_mu);
    kv_pressure.moe_test_delegate = std::move(delegate);
}

size_t llama_context::sync_live_kv_offload_state() {
    llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
    size_t stored_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_cur     = kv_pressure.mode;
        stored_bytes = kv_pressure.offloaded_bytes;
    }
    if (mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        const llama_kv_cache * attn_kv = get_attn_kv_cache();
        if (!attn_kv || !attn_kv->is_flash_streaming()) {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
            return 0;
        }
        const size_t live_saved = attn_kv->flash_streaming_saved_bytes();
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.offloaded_bytes = live_saved;
        return live_saved;
    }
    if (mode_cur == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
        if (memory && !memory->is_evicted()) {
            std::string stale_path;
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                stale_path                  = std::move(kv_pressure.idle_file_path);
                kv_pressure.idle_file_path.clear();
                kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
                kv_pressure.offloaded_bytes = 0;
                if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                    kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                }
            }
            if (!stale_path.empty()) {
                std::remove(stale_path.c_str());
            }
            return 0;
        }
        return stored_bytes;
    }
    return 0;
}

bool llama_context::is_tier3_moe_shrunk() const {
    if (moe_slots) {
        const size_t full   = moe_slots->pressure_full_bytes();
        const size_t mapped = moe_slots->chunk_paging_mapped_bytes();
        const size_t cur    = mapped > 0 ? mapped : moe_slots->decode_window_bytes();
        return full > 0 && cur < full;
    }
    std::function<bool()> fn;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        fn = kv_pressure.moe_test_delegate.is_shrunk;
    }
    if (fn) {
        return fn();
    }
    return false;
}

int64_t llama_context::run_tier3_moe_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) {
    if (moe_slots) {
        return moe_slots->pressure_step(low_mb, high_mb, need_mb, cooldown_ms);
    }
    std::function<int64_t(int32_t, int32_t, int32_t, int32_t)> fn;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        fn = kv_pressure.moe_test_delegate.step;
    }
    if (fn) {
        return fn(low_mb, high_mb, need_mb, cooldown_ms);
    }
    return 0;
}

bool llama_context::ensure_kv_resident_from_idle_offload() {
    llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
    uint64_t saved_clear_gen = 0;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_cur        = kv_pressure.mode;
        saved_clear_gen = kv_pressure.offload_clear_gen;
    }
    if (mode_cur != LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
        return true;
    }
    if (memory && (!memory->is_evicted() || memory->clear_generation() != saved_clear_gen)) {
        // User cleared or externally reloaded memory while idle-evicted: discard the stale Flash snapshot.
        std::string stale_path;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            stale_path                  = std::move(kv_pressure.idle_file_path);
            kv_pressure.idle_file_path.clear();
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
        }
        if (!stale_path.empty()) {
            std::remove(stale_path.c_str());
        }
        return true;
    }
    return kv_flash_restore();
}

size_t llama_context::kv_flash_offload(bool idle_full_evict, bool already_synced) {
    if (!memory) {
        return 0;
    }
    if (!already_synced) {
        sync_backends_no_perf();
    }
    (void) sync_live_kv_offload_state();

    const std::string dir = resolve_kv_offload_dir();
    const uint64_t seq    = g_kv_offload_file_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string sep = (!dir.empty() && dir.back() == '/') ? "" : "/";

    llama_kv_offload_mode cur_mode = LLAMA_KV_OFFLOAD_MODE_NONE;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        cur_mode = kv_pressure.mode;
    }

    const size_t shared_before = moe_slots && runtime_cfg.unified_window_mib ? moe_slots->shared_kv_bytes() : 0;
    auto physical_saved = [&](size_t logical) {
        if (!shared_before) return logical;
        const size_t remaining = moe_slots->shared_kv_bytes();
        const size_t detached = shared_before - std::min(shared_before, remaining);
        const size_t released = moe_slots->release_unused_frames();
        return logical + released - std::min(logical + released, detached);
    };
    if (idle_full_evict) {
        if (cur_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT || memory->is_evicted()) {
            return 0;
        }
        llama_kv_cache * attn_kv = get_attn_kv_cache();
        const auto usage = attn_kv ? attn_kv->flash_streaming_usage() : llama_kv_cache::stream_usage{};
        const size_t backend_before = kv_memory_live_bytes(memory.get());
        // Idle frees the current streaming footprint. The equivalent resident
        // state excludes temporary host buffers, even when net savings hit zero.
        const size_t live_before = backend_before + usage.host;
        const size_t total_offloaded = backend_before + usage.backend_saved;
        if (live_before == 0) {
            return 0;
        }
        const std::string path = dir + sep + "llama_kv_idle_" + std::to_string((long long) getpid()) +
                "_" + std::to_string((unsigned long long) seq) + ".bin";
        const bool compact_recr = runtime_cfg.kv_offload_idle_compact;
        const llama_state_seq_flags flags =
                LLAMA_STATE_SEQ_FLAGS_RELEASE_BUFFERS |
                (compact_recr ? LLAMA_STATE_SEQ_FLAGS_COMPACT_RECURRENT : 0u);
        size_t written = 0;
        try {
            written = state_seq_save_file(/*seq_id=*/ -1, path.c_str(), nullptr, 0, flags,
                    /*prealloc_bytes=*/ 0, /*atomic_rename=*/ true, /*already_synced=*/ true);
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("%s: Tier 2 idle Flash KV offload failed at '%s': %s\n",
                    __func__, path.c_str(), e.what());
            std::remove(path.c_str());
            return 0;
        }
        if (written == 0 || !memory->is_evicted()) {
            std::remove(path.c_str());
            return 0;
        }
        std::string old_idle_path;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            if (!kv_pressure.idle_file_path.empty() && kv_pressure.idle_file_path != path) {
                old_idle_path = std::move(kv_pressure.idle_file_path);
            }
            kv_pressure.idle_file_path    = path;
            kv_pressure.mode              = LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT;
            kv_pressure.offloaded_bytes   = total_offloaded;
            kv_pressure.offload_clear_gen = memory->clear_generation();
        }
        if (!old_idle_path.empty()) {
            std::remove(old_idle_path.c_str());
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
        LLAMA_LOG_INFO("%s: Tier 2 idle Flash KV offload succeeded (freed=%.2f MiB, total_offloaded=%.2f MiB, "
                       "file=%.2f MiB, compact=%d, path=%s)\n",
                       __func__, live_before / (1024.0 * 1024.0),
                       total_offloaded / (1024.0 * 1024.0),
                       written / (1024.0 * 1024.0), compact_recr ? 1 : 0, path.c_str());
        return physical_saved(live_before);
    }

    // Active inference mode: activate 2-slot double-buffered Flash KV streamer on Full-Attn KV cache
    if (cur_mode != LLAMA_KV_OFFLOAD_MODE_NONE || memory->is_evicted()) {
        return 0;
    }
    llama_kv_cache * attn_kv = get_attn_kv_cache();
    if (!attn_kv || !attn_kv->can_enable_flash_streaming()) {
        return 0;
    }
    const std::string path = dir + sep + "llama_kv_stream_" + std::to_string((long long) getpid()) +
            "_" + std::to_string((unsigned long long) seq) + ".bin";
    const size_t saved = attn_kv->enable_flash_streaming(path);
    if (saved == 0) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_STREAMING;
        kv_pressure.offloaded_bytes = saved;
    }
    graph_cache_invalidate();
    last_layout_epoch = current_layout_epoch();
    return physical_saved(saved);
}

bool llama_context::kv_flash_restore(bool already_synced) {
    (void) sync_live_kv_offload_state();
    llama_kv_offload_mode cur_mode = LLAMA_KV_OFFLOAD_MODE_NONE;
    std::string idle_path;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        cur_mode  = kv_pressure.mode;
        idle_path = kv_pressure.idle_file_path;
    }
    if (cur_mode == LLAMA_KV_OFFLOAD_MODE_NONE) {
        return true;
    }
    if (!memory) {
        return false;
    }
    if (!already_synced) {
        sync_backends_no_perf();
    }

    if (cur_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        llama_kv_cache * attn_kv = get_attn_kv_cache();
        if (!attn_kv) {
            return false;
        }
        if (!attn_kv->disable_flash_streaming()) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
        return true;
    }

    if (cur_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT) {
        if (idle_path.empty()) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        size_t n_tok_dummy = 0;
        size_t n_read = 0;
        bool load_failed = false;
        try {
            n_read = state_seq_load_file(/*seq_id=*/ -1, idle_path.c_str(),
                    nullptr, 0, &n_tok_dummy, /*flags=*/ 0, /*already_synced=*/ true);
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: failed to reload idle Flash KV state from '%s': %s\n",
                    __func__, idle_path.c_str(), e.what());
            load_failed = true;
        }
        if (load_failed || n_read == 0 || memory->is_evicted()) {
            if (!load_failed) {
                LLAMA_LOG_ERROR("%s: reload of idle Flash KV state returned 0 bytes from '%s'\n",
                        __func__, idle_path.c_str());
            }
            if (!memory->is_evicted()) {
                // Buffers were reallocated before mid-read failure (e.g. truncated/corrupt file).
                // Wipe any partially populated KV/RS cells so callers never observe half-corrupt state.
                memory->clear(false);
                graph_cache_invalidate();
                last_layout_epoch = current_layout_epoch();
                std::remove(idle_path.c_str());
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.idle_file_path.clear();
                    kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
                    kv_pressure.offloaded_bytes = 0;
                    if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                    }
                }
            }
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        LLAMA_LOG_INFO("%s: restored idle Flash KV state (file=%.2f MiB, ram=%.2f MiB, elapsed=%.2f ms)\n",
                __func__, n_read / (1024.0 * 1024.0),
                kv_memory_live_bytes(memory.get()) / (1024.0 * 1024.0), ms);
        std::remove(idle_path.c_str());
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.idle_file_path.clear();
            kv_pressure.mode            = LLAMA_KV_OFFLOAD_MODE_NONE;
            kv_pressure.offloaded_bytes = 0;
            if (kv_pressure.last_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
            }
        }
        graph_cache_invalidate();
        last_layout_epoch = current_layout_epoch();
        return true;
    }

    return true;
}

bool llama_context::can_restore_qsa_cache(int64_t headroom_kb) const {
    if (headroom_kb <= 0) {
        return false;
    }
    const auto * kv = get_attn_kv_cache();
    const size_t bytes = kv ? kv->flash_streaming_qsa_cache_restore_bytes() : 0;
    return bytes > 0 && (uint64_t) headroom_kb >= (bytes - 1) / 1024 + 1;
}

llama_pressure_stats llama_context::get_pressure_stats() const {
    llama_pressure_stats st{};
    llama_kv_offload_mode mode_snap = LLAMA_KV_OFFLOAD_MODE_NONE;
    std::function<std::pair<int32_t, int32_t>()> slots_fn;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        mode_snap                  = kv_pressure.mode;
        st.pressure_tier           = kv_pressure.last_tier;
        st.kv_offload_mode         = (int32_t) mode_snap;
        st.kv_trimmed_bytes        = kv_pressure.kv_trimmed_total;
        st.kv_offloaded_bytes      = kv_pressure.offloaded_bytes;
        st.last_kv_trimmed_bytes   = kv_pressure.last_kv_trimmed;
        st.last_kv_offloaded_bytes = kv_pressure.last_kv_offloaded;
        st.last_moe_freed_bytes    = kv_pressure.last_moe_freed;
        st.last_step_us            = kv_pressure.last_step_us;
        slots_fn                   = kv_pressure.moe_test_delegate.slots;
    }

    if (moe_slots) {
        const int32_t max_w = moe_slots->decode_window();
        const size_t full   = moe_slots->pressure_full_bytes();
        const size_t mapped = moe_slots->chunk_paging_mapped_bytes();
        const size_t cur    = mapped > 0 ? mapped : moe_slots->decode_window_bytes();
        st.moe_window_slots_max = max_w;
        if (full > 0 && max_w > 0) {
            st.moe_window_slots_cur = (int32_t) std::llround((double) max_w * (double) std::min(cur, full) / (double) full);
        } else {
            st.moe_window_slots_cur = max_w;
        }
    } else if (slots_fn) {
        const auto p = slots_fn();
        st.moe_window_slots_cur = p.first;
        st.moe_window_slots_max = p.second;
    }

    const llama_kv_cache * attn_kv = get_attn_kv_cache();
    if (attn_kv) {
        llama_kv_cache::stream_usage usage;
        const auto sst = attn_kv->flash_streaming_stats(
                mode_snap == LLAMA_KV_OFFLOAD_MODE_STREAMING ? &usage : nullptr);
        if (mode_snap == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
            if (attn_kv->is_flash_streaming()) {
                st.kv_offloaded_bytes = usage.saved();
            } else {
                st.kv_offload_mode    = LLAMA_KV_OFFLOAD_MODE_NONE;
                st.kv_offloaded_bytes = 0;
                if (st.pressure_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD) {
                    st.pressure_tier = LLAMA_PRESSURE_TIER_NONE;
                }
            }
        }
        st.streamer_prefetch_io_us    = sst.prefetch_io_us;
        st.streamer_acquire_stall_us  = sst.acquire_stall_us;
        st.streamer_qsa_gather_us     = sst.qsa_gather_us;
        st.streamer_bytes_read        = sst.prefetch_bytes + sst.qsa_gather_bytes;
        st.streamer_prefetch_reqs     = sst.prefetch_reqs;
        st.streamer_qsa_gather_calls  = sst.qsa_gather_calls;
    } else if (mode_snap == LLAMA_KV_OFFLOAD_MODE_STREAMING) {
        st.kv_offload_mode    = LLAMA_KV_OFFLOAD_MODE_NONE;
        st.kv_offloaded_bytes = 0;
    }
    return st;
}

int64_t llama_context::moe_pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) {
    if (low_mb <= 0 || high_mb <= low_mb) {
        return 0;
    }
    if (moe_slots && moe_slots->decode_in_flight()) {
        return 0;
    }
    bool has_test_step = false;
    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        has_test_step = (bool) kv_pressure.moe_test_delegate.step;
    }
    const bool has_tier3 = (moe_slots != nullptr) || has_test_step;
    if (!has_tier3 && !memory) {
        return 0;
    }

    const auto wall_t0 = std::chrono::steady_clock::now();
    const bool kv_first = runtime_cfg.kv_first_pressure;
    if (!kv_first) {
        if (!has_tier3) {
            return 0;
        }
        synchronize();
        if (elastic_compute_grown) {
            shrink_elastic_compute("pressure_step", /*restore_chunks=*/false, /*already_synced=*/true);
        }
        const int64_t rc = run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms);
        const bool shrunk_now = is_tier3_moe_shrunk();
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_kv_trimmed   = 0;
            kv_pressure.last_kv_offloaded = 0;
            kv_pressure.last_moe_freed    = rc > 0 ? (uint64_t) rc : 0;
            kv_pressure.last_tier         = rc > 0 ? LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK :
                                            (shrunk_now ? LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK : LLAMA_PRESSURE_TIER_NONE);
            kv_pressure.last_step_us      = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - wall_t0).count();
        }
        return rc;
    }

    const long avail_kb = kv_pressure_read_avail_kb();
    if (avail_kb < 0) {
        return 0;
    }
    const int64_t now_us   = kv_pressure_now_us();
    const int64_t avail_mb = avail_kb / 1024;
    const int64_t restore_high_mb = (int64_t) high_mb + std::max(0, need_mb);

    // Refresh live streaming/evicted state before making tier decisions.
    const size_t live_offloaded = sync_live_kv_offload_state();

    {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.last_kv_trimmed   = 0;
        kv_pressure.last_kv_offloaded = 0;
        kv_pressure.last_moe_freed    = 0;
    }

    auto finish = [&](int64_t delta) -> int64_t {
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_step_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - wall_t0).count();
        }
        if (delta != 0) {
            const auto st = get_pressure_stats();
            LLAMA_LOG_INFO("pressure-ladder: avail=%lldMB low=%d high=%d need=%d tier=%d mode=%d "
                           "delta=%lld kv_trim=%zu kv_offload=%zu moe_freed=%zu moe_slots=%d/%d "
                           "step_ms=%.2f streamer(io_us=%llu stall_us=%llu qsa_us=%llu read_bytes=%llu)\n",
                           (long long) avail_mb, low_mb, high_mb, need_mb,
                           st.pressure_tier, st.kv_offload_mode, (long long) delta,
                           (size_t) st.last_kv_trimmed_bytes, (size_t) st.kv_offloaded_bytes,
                           (size_t) st.last_moe_freed_bytes,
                           st.moe_window_slots_cur, st.moe_window_slots_max,
                           st.last_step_us / 1000.0,
                           (unsigned long long) st.streamer_prefetch_io_us,
                           (unsigned long long) st.streamer_acquire_stall_us,
                           (unsigned long long) st.streamer_qsa_gather_us,
                           (unsigned long long) st.streamer_bytes_read);
        }
        return delta;
    };

    auto reset_kv_restore_timer = [&]() {
        std::lock_guard<std::mutex> lk(pressure_stats_mu);
        kv_pressure.kv_restore_high_since_us = 0;
    };

    // ------------------------------------------------------------------
    // SHRINK PATH (avail_mb < low_mb): Strict Tier 1 -> Tier 2 -> Tier 3
    // ------------------------------------------------------------------
    if (avail_mb < low_mb) {
        reset_kv_restore_timer();
        synchronize();

        const size_t deficit_bytes = (size_t) ((int64_t) low_mb * 1024 - avail_kb) * 1024ULL;

        // Tier 1: Lossless zero-slowdown reclaim (elastic compute buffer + unused paged KV pages)
        size_t tier1_compute_freed = 0;
        if (elastic_compute_grown) {
            tier1_compute_freed = shrink_elastic_compute("pressure_step_tier1", /*restore_chunks=*/false, /*already_synced=*/true);
        }
        size_t tier1_kv_freed = 0;
        if (memory && !memory->is_evicted()) {
            tier1_kv_freed = memory->trim();
            if (moe_slots && runtime_cfg.unified_window_mib) {
                tier1_kv_freed += moe_slots->release_unused_frames();
            }
        }
        const size_t tier1_freed = tier1_compute_freed + tier1_kv_freed;
        if (tier1_freed > 0) {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.kv_trimmed_total += tier1_kv_freed;
            kv_pressure.last_kv_trimmed   = tier1_kv_freed;
            kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_TRIM;
        }
        if (tier1_freed > 0 && tier1_freed >= deficit_bytes) {
            // Tier 1 completely satisfied memory deficit: 0% decode slowdown, MoE slots untouched!
            return finish((int64_t) tier1_freed);
        }

        // Tier 2B (pre-Tier 3): If active Flash KV streaming is already enabled and pressure escalates
        // further, immediately release the QSA hot-block RAM LRU cache back to 0 bytes before
        // shrinking MoE expert slots (skipped only when we are about to perform full IDLE_EVICT).
        size_t tier2_qsa_cache_freed = 0;
        if (llama_kv_cache * attn_kv = get_attn_kv_cache(); attn_kv && attn_kv->is_flash_streaming()) {
            bool want_idle_now = false;
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                want_idle_now = kv_pressure.pressure_idle;
            }
            if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::idle) {
                want_idle_now = true;
            } else if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::streaming) {
                want_idle_now = false;
            }
            if (!want_idle_now) {
                tier2_qsa_cache_freed = attn_kv->release_flash_qsa_cache();
                if (tier2_qsa_cache_freed > 0) {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.kv_trimmed_total += tier2_qsa_cache_freed;
                    kv_pressure.last_kv_trimmed  += tier2_qsa_cache_freed;
                    kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
                }
                if (tier1_freed + tier2_qsa_cache_freed >= deficit_bytes) {
                    return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed));
                }
            }
        }

        // Tier 2: Hybrid GDN (Qwen4 / Qwen3.5) Flash KV priority offload (STRICTLY BEFORE MoE expert slot shrink!)
        const bool arch_eligible = (model.arch == LLM_ARCH_QWEN4EXP) ||
                (model.arch == LLM_ARCH_QWEN35MOE) ||
                (model.arch == LLM_ARCH_QWEN35) ||
                runtime_cfg.kv_offload_all_arch;
        if (arch_eligible && memory && !memory->is_evicted()) {
            bool want_idle_evict = false;
            llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                want_idle_evict = kv_pressure.pressure_idle;
                mode_cur        = kv_pressure.mode;
            }
            if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::idle) {
                want_idle_evict = true;
            } else if (runtime_cfg.kv_offload_force_mode == llama_kv_offload_force_mode::streaming) {
                want_idle_evict = false;
            }

            const bool can_try_tier2 = want_idle_evict
                ? (mode_cur != LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT)
                : (mode_cur == LLAMA_KV_OFFLOAD_MODE_NONE);

            if (can_try_tier2) {
                const size_t   min_bytes  = runtime_cfg.kv_offload_min_bytes;
                const uint32_t min_tokens = runtime_cfg.kv_offload_min_tokens;

                llama_kv_cache * attn_kv = get_attn_kv_cache();
                const uint32_t n_kv_live = attn_kv ? attn_kv->get_used_cells_max_p1() : 0;
                const size_t reclaimable = want_idle_evict
                    ? (kv_memory_live_bytes(memory.get()) + (attn_kv ? attn_kv->flash_streaming_host_bytes() : 0))
                    : (attn_kv ? attn_kv->estimate_flash_streaming_savings() : 0);

                const bool meets_threshold = reclaimable > 0 &&
                        (reclaimable >= min_bytes || n_kv_live >= min_tokens);

                if (meets_threshold) {
                    const size_t tier2_freed = kv_flash_offload(want_idle_evict, /*already_synced=*/true);
                    if (tier2_freed > 0) {
                        {
                            std::lock_guard<std::mutex> lk(pressure_stats_mu);
                            kv_pressure.last_kv_offloaded = tier2_freed;
                            kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
                        }
                        // Return before Tier 3 so MoE expert slots remain 100% protected!
                        return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed + tier2_freed));
                    }
                    LLAMA_LOG_WARN("%s: Tier 2 Flash KV offload (%s) unavailable/failed; falling back to Tier 3 MoE shrink\n",
                            __func__, want_idle_evict ? "idle" : "streaming");
                }
            }
        }

        // If still streaming (e.g. IDLE_EVICT failed or below threshold), ensure QSA hot-block RAM
        // cache is released to 0 bytes before Tier 3 shrinks MoE expert slots.
        if (llama_kv_cache * attn_kv = get_attn_kv_cache(); attn_kv && attn_kv->is_flash_streaming()) {
            const size_t extra_qsa_freed = attn_kv->release_flash_qsa_cache();
            if (extra_qsa_freed > 0) {
                tier2_qsa_cache_freed += extra_qsa_freed;
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                kv_pressure.kv_trimmed_total += extra_qsa_freed;
                kv_pressure.last_kv_trimmed  += extra_qsa_freed;
                kv_pressure.last_tier         = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
            }
        }

        // Tier 3: MoE expert slot shrink (LAST RESORT when Tier 1 + Tier 2 are exhausted/ineligible/failed)
        const int64_t moe_rc = has_tier3 ? run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms) : 0;
        if (moe_rc > 0) {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_moe_freed = (uint64_t) moe_rc;
            kv_pressure.last_tier      = LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK;
        }
        return finish((int64_t) (tier1_freed + tier2_qsa_cache_freed) + moe_rc);
    }

    // ------------------------------------------------------------------
    // RESTORE PATH (avail_mb >= high_mb + need_mb):
    // Strict reverse order: MoE expert slots FIRST, Flash KV SECOND!
    // ------------------------------------------------------------------
    if (avail_mb >= restore_high_mb) {
        bool synced = false;
        auto ensure_synced = [&]() {
            if (!synced) {
                synchronize();
                synced = true;
            }
        };

        // Step R1: Restore MoE expert slots FIRST (largest decode tok/s recovery)
        const int64_t reserve_kb = restore_high_mb * 1024;
        const bool moe_shrunk_before = is_tier3_moe_shrunk();
        if (has_tier3) {
            ensure_synced();
            const int64_t moe_rc = run_tier3_moe_step(low_mb, high_mb, need_mb, cooldown_ms);
            if (moe_rc < 0) {
                const bool shrunk_after = is_tier3_moe_shrunk();
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    kv_pressure.kv_restore_high_since_us = 0;
                    if (shrunk_after) {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK;
                    } else if (kv_pressure.mode != LLAMA_KV_OFFLOAD_MODE_NONE) {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD;
                    } else {
                        kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                    }
                }
                return finish(moe_rc);
            }
            if (moe_shrunk_before || is_tier3_moe_shrunk()) {
                // A shared pager may stay below its nominal maximum while KV
                // owns borrowed frames. Permit only the LRU space left after
                // pricing experts at the last synchronized graph boundary.
                reset_kv_restore_timer();
                if (can_restore_qsa_cache(avail_kb - reserve_kb)) {
                    get_attn_kv_cache()->restore_flash_qsa_cache(/*require_window=*/true);
                }
                return finish(0);
            }
        }

        // Step R2: MoE slots are at 100% full capacity — now restore Flash KV back into RAM if headroom allows.
        // Keep streaming pinned when auto-enabled for ultra-long contexts (>128K) or LLAMA_KV_STREAMING=1
        // so background pressure polls never pull a multi-GB 1M KV cache back into RAM.
        llama_kv_offload_mode mode_cur = LLAMA_KV_OFFLOAD_MODE_NONE;
        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            mode_cur = kv_pressure.mode;
        }
        const bool streaming_pinned =
            (mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING) && should_auto_enable_kv_streaming();
        // Restore pressure-released QSA hot-block LRU capacity whenever streaming is active and
        // headroom covers the default QSA cache budget (including when streaming_pinned == true
        // and even when full resident KV restore cannot yet fit).
        if (mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING && can_restore_qsa_cache(avail_kb - reserve_kb)) {
            get_attn_kv_cache()->restore_flash_qsa_cache();
        }
        if (mode_cur != LLAMA_KV_OFFLOAD_MODE_NONE && !streaming_pinned) {
            const auto * attn_kv = mode_cur == LLAMA_KV_OFFLOAD_MODE_STREAMING ? get_attn_kv_cache() : nullptr;
            if (attn_kv && !attn_kv->full_kv_fits_unified_window()) {
                reset_kv_restore_timer();
                return finish(0);
            }
            const size_t peak_bytes = attn_kv ? attn_kv->flash_streaming_restore_peak_bytes() : live_offloaded;
            const int64_t need_kv_kb = (int64_t) ((peak_bytes + 1023) / 1024);
            if (avail_kb < reserve_kb + need_kv_kb) {
                reset_kv_restore_timer();
                return finish(0);
            }
            const int64_t cooldown_us = (int64_t) std::max(0, cooldown_ms) * 1000;
            if (cooldown_us > 0) {
                bool cooldown_pending = false;
                {
                    std::lock_guard<std::mutex> lk(pressure_stats_mu);
                    if (kv_pressure.kv_restore_high_since_us == 0) {
                        kv_pressure.kv_restore_high_since_us = now_us;
                        cooldown_pending = true;
                    } else if (now_us - kv_pressure.kv_restore_high_since_us < cooldown_us) {
                        cooldown_pending = true;
                    }
                }
                if (cooldown_pending) {
                    return finish(0);
                }
            }
            ensure_synced();
            const bool restored = kv_flash_restore(/*already_synced=*/true);
            {
                std::lock_guard<std::mutex> lk(pressure_stats_mu);
                kv_pressure.kv_restore_high_since_us = 0;
                if (restored) {
                    kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
                }
            }
            if (restored) {
                return finish(-(int64_t) live_offloaded);
            }
            return finish(0);
        }

        {
            std::lock_guard<std::mutex> lk(pressure_stats_mu);
            kv_pressure.last_tier = LLAMA_PRESSURE_TIER_NONE;
        }
        return finish(0);
    }

    // Hysteresis band (low_mb <= avail_mb < high_mb + need_mb): preserve existing pool pre-grow / idle pool trim
    reset_kv_restore_timer();
    if (moe_slots) {
        synchronize();
        return finish(moe_slots->pressure_step(low_mb, high_mb, need_mb, cooldown_ms));
    }
    return finish(0);
}

uint64_t llama_context::moe_layer_generation(int32_t layer) const {
    return moe_slots ? moe_slots->layer_generation(layer) : 0;
}

uint64_t llama_context::moe_layer_cache_digest(int32_t layer) const {
    return moe_slots ? moe_slots->layer_cache_digest(layer) : 0;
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

size_t llama_context::moe_chunk_paging_mapped_bytes() const {
    return moe_slots ? moe_slots->chunk_paging_mapped_bytes() : 0;
}

int32_t llama_context::moe_chunk_paging_resident_chunks() const {
    return moe_slots ? moe_slots->chunk_paging_resident_chunks() : -1;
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

bool llama_context::moe_progressive_boot_pending() const {
    return moe_slots ? moe_slots->progressive_boot_pending() : false;
}

int64_t llama_context::moe_progressive_boot_step(int32_t max_chunks, int32_t max_ms) {
    if (!moe_slots || !moe_slots->progressive_boot_pending()) {
        return 0;
    }
    synchronize();
    return moe_slots->progressive_boot_step(max_chunks, max_ms);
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

void llama_context::get_kv_attn_rot_dims(int32_t * out_rot_k, int32_t * out_rot_v) const {
    int32_t rk = 0;
    int32_t rv = 0;
    if (const llama_kv_cache * attn_kv = get_attn_kv_cache()) {
        rk = std::max<int32_t>(0, attn_kv->get_attn_rot_k_n());
        rv = std::max<int32_t>(0, attn_kv->get_attn_rot_v_n());
    }
    if (out_rot_k != nullptr) {
        *out_rot_k = rk;
    }
    if (out_rot_v != nullptr) {
        *out_rot_v = rv;
    }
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

void llama_context::moe_spec_feedback(int32_t n_accepted) {
    if (moe_slots) {
        moe_slots->spec_feedback(n_accepted);
    }
}

void llama_moe_spec_feedback(struct llama_context * ctx, int32_t n_accepted) {
    if (ctx) {
        ctx->moe_spec_feedback(n_accepted);
    }
}

void llama_context::moe_prefetch_anchor(const llama_token * tokens, int32_t n_tokens) {
    if (moe_slots && tokens && n_tokens > 0) {
        moe_slots->prefetch_anchor(tokens, n_tokens);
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

bool llama_memory_reserve(llama_memory_t mem, uint32_t min_cells) {
    if (!mem) {
        return true;
    }

    return mem->reserve(min_cells);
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

void llama_unified_begin_prompt(llama_context * ctx) {
    ctx->unified_begin_prompt();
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
