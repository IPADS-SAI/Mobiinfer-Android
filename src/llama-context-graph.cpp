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
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-moe-slot.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <stdexcept>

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
        ggml_backend_sched_reset(gdn_commit_sched.get());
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
        /*.dflash_fused_inject_n    =*/ !reserve ? dflash_fused_inject_n : 0,
        /*.dflash_fused_inject_feat =*/ !reserve && dflash_fused_inject_n > 0 ? &dflash_fused_inject_feat : nullptr,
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
            return;
        }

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

