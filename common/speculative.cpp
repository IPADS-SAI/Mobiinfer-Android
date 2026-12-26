#include <cmath>
#include "speculative.h"
#include "speculative-adaptive.h"
#include "speculative-ngram.h"
#include "common-runtime-config.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "../src/llama-ext.h" // staging API: llama_set_embeddings_pre_norm / llama_get_embeddings_pre_norm_ith (used by MTP)
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <numeric>
#include <unordered_set>
#include <cstring>
#include <iomanip>
#include <stdexcept>

#include <limits>
#include <map>
#include <set>
#include <cinttypes>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// ---------------------------------------------------------------------------
// G2-A4 (draft-pool) interfaces
//
// The aux head channel (llama_set_aux_head / llama_set_aux_hidden / llama_get_aux_logits) and the
// draft-side arm/pool API (llama_dflash_a4_*) are all declared in ../src/llama-ext.h and defined
// by the owning translation units; there are no weak stubs or process-global slots here.
//
// The per-decode pool ids / anchor / mode are owned by the draft context (dflash_a4 state), so
// they cannot leak between two draft contexts and they take part in graph reuse.
// ---------------------------------------------------------------------------

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dspine",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

// true if any device of the model is the Hexagon/HTP backend (device names are "HTP0", ...).
// Layers actually executed by the ordinary qwen35moe verify graph. NextN/MTP tail blocks are
// loaded as extra decoder blocks but skipped in the main pass, so a DSpark target_layer_ids entry
// pointing at them must be rejected even though it is inside llama_model_n_layer().
static int32_t common_a4_target_layer_limit(const llama_model * model_tgt) {
    char arch[64] = {};
    if (llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) < 0) {
        return 0;
    }
    const std::string key = std::string(arch) + ".nextn_predict_layers";
    char buf[32] = {};
    int32_t nextn = 0;
    if (llama_model_meta_val_str(model_tgt, key.c_str(), buf, sizeof(buf)) >= 0) {
        nextn = std::atoi(buf);
    }
    int32_t n_layer = llama_model_n_layer(model_tgt);
    if (nextn > 0 && nextn < n_layer) {
        n_layer -= nextn;
    }
    return n_layer;
}

static bool common_speculative_model_is_htp(const llama_model * model) {
    if (model == nullptr) {
        return false;
    }
    const int32_t n_devices = llama_model_n_devices(model);
    for (int32_t i = 0; i < n_devices; ++i) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);
        const char * name = dev != nullptr ? ggml_backend_dev_name(dev) : nullptr;
        if (name != nullptr && std::strncmp(name, "HTP", 3) == 0) {
            return true;
        }
    }
    return false;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const bool vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const bool vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_WRN("%s: draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", __func__, vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        LOG_WRN("%s: draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_WRN("%s: draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_DBG("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_DBG("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_DBG("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_DBG("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin   = 0; // number of times this implementation was called for refresh.
    size_t n_call_process = 0; // number of times this implementation was called for process().
    size_t n_call_draft   = 0; // number of times this implementation was called for generation.
    size_t n_call_accept  = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us   = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_process_us = 0; // total time spent in process() of this implementation in microseconds.
    int64_t t_draft_us   = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us  = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    // Optional row-gathered variant of process(): `src_rows[0..batch.n_tokens-1]` maps each row
    // in `batch` to its row index in the most recent target llama_decode() output embeddings
    // (used by DDTree to gather non-contiguous winning-path rows without encoding rejected branches).
    virtual bool process_rows(const llama_batch & batch, const int32_t * /*src_rows*/) {
        return process(batch);
    }

    virtual void record_ddtree_branch_win() {}

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // Actual number of proposals sent to the verifier after every caller-side truncation.
    virtual void set_verified(llama_seq_id /*seq_id*/, uint16_t /*n_verified*/) {}
    // A drafting cycle that produced no proposal (budget/block-fit/guard); no accept() follows.
    virtual void draft_empty(llama_seq_id /*seq_id*/) {}

    // true if this implementation requires the target context to extract post-norm embeddings
    virtual bool need_embd() const = 0;

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_pre_norm() const { return false; }

    // optional implementation-specific extra statistics line (e.g. adaptive-len / ngram pre-match)
    virtual void print_extra_stats() const {}

    // true if process() can safely run after target verify sampling on only the accepted prefix rows
    virtual bool can_defer_process() const { return false; }
};

// Safe maximum context length (positions [0, limit)) supported by a draft context.
// Combines draft context capacity, draft model n_ctx_train, and optional LLAMA_DRAFT_MAX_CTX.
static int32_t common_speculative_draft_safe_ctx(const llama_context * ctx_dft) {
    if (ctx_dft == nullptr) {
        return 0;
    }
    int32_t limit = (int32_t) llama_n_ctx_seq(ctx_dft);
    const llama_model * model_dft = llama_get_model(ctx_dft);
    if (model_dft != nullptr) {
        const int32_t n_ctx_train = (int32_t) llama_model_n_ctx_train(model_dft);
        if (n_ctx_train > 0 && n_ctx_train < limit) {
            limit = n_ctx_train;
        }
    }
    if (const int32_t v = common_runtime_config::draft_max_ctx_from_env(); v > 0 && v < limit) {
        limit = v;
    }
    return std::max<int32_t>(0, limit);
}

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;
    std::vector<bool> ctx_guard_suspended;

    // Intra-step entropy-adaptive verify length (LLAMA_SPEC_ADAPTIVE_LEN, default OFF)
    common_speculative_adaptive_len_config adapt_len_cfg;
    common_speculative_adaptive_len_stats  adapt_len_stats;

    // Zero-cost prompt N-gram pre-matcher (LLAMA_SPEC_NGRAM_PREMATCH, default OFF)
    common_speculative_ngram_config              ngram_cfg;
    std::vector<common_speculative_ngram_state>  ngram_state;
    std::vector<uint8_t>                         ngram_last_step;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        LOG_INF("%s: adding speculative implementation 'draft-simple'\n", __func__);
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n", __func__,
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("%s: vocab_cmpt = %d\n", __func__, vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_ERR("%s: the target and draft vocabs are not compatible\n", __func__);

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            LOG_ERR("%s: n_seq mismatch: %d != %d\n", __func__, n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }

        ctx_guard_suspended.assign(n_seq, false);

        adapt_len_cfg = common_speculative_resolve_adaptive_len_config();
        if (this->params.n_max < 2) {
            adapt_len_cfg.enabled = false;
        }
        ngram_cfg = common_speculative_resolve_ngram_prematch_config();
        if (this->params.n_max < 1) {
            ngram_cfg.enabled = false;
        }
        ngram_state.resize(n_seq);
        ngram_last_step.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        ngram_last_step[seq_id] = 0;
        if (ngram_cfg.enabled) {
            ngram_state[seq_id].reset(ngram_cfg, prompt);
        }
        const int32_t safe_ctx = common_speculative_draft_safe_ctx(params.ctx_dft);
        const int32_t n_prompt = (int32_t) prompt.size();
        if (ctx_guard_suspended[seq_id] && n_prompt + 1 + std::max(1, params.n_max) <= safe_ctx) {
            const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
            if (n_prompt == 0 || pos_max >= n_prompt - 1) {
                ctx_guard_suspended[seq_id] = false;
            }
        }
    }

    bool process(const llama_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);
        bool any_active = false;
        bool any_suspended = false;
        std::vector<bool> active_seqs(n_seq, false);
        int32_t max_seq_per_tok = 1;

        for (int32_t k = 0; k < batch_in.n_tokens; ++k) {
            const int32_t ns = batch_in.n_seq_id ? batch_in.n_seq_id[k] : 1;
            max_seq_per_tok = std::max(max_seq_per_tok, ns);
            const llama_pos pos = batch_in.pos ? batch_in.pos[k] : (llama_pos) k;
            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_in.seq_id ? batch_in.seq_id[k][s] : 0;
                if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                    continue;
                }
                if (ctx_guard_suspended[seq_id]) {
                    const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (pos == 0 || (dft_pos_max >= 0 && dft_pos_max + 1 == pos)) {
                        ctx_guard_suspended[seq_id] = false;
                    }
                }
                if (pos + 1 >= safe_ctx) {
                    if (!ctx_guard_suspended[seq_id]) {
                        LOG_WRN("[spec] draft-simple seq %d pos %d exceeds draft safe context (%d); "
                                "suspending draft and falling back to lossless target decoding\n",
                                (int) seq_id, (int) pos, safe_ctx);
                        ctx_guard_suspended[seq_id] = true;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                    any_suspended = true;
                } else if (ctx_guard_suspended[seq_id]) {
                    any_suspended = true;
                } else {
                    any_active = true;
                    active_seqs[seq_id] = true;
                }
            }
        }

        if (!any_active) {
            return true;
        }
        if (any_suspended) {
            if (batch_in.token == nullptr) {
                // Embedding batch containing suspended sequence(s): cannot safely slice embd rows
                // without model-specific stride, so suspend active seqs in this batch for lossless fallback.
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (active_seqs[seq_id]) {
                        LOG_WRN("[spec] draft-simple seq %d suspending on mixed embedding batch; "
                                "falling back to lossless target decoding\n", (int) seq_id);
                        ctx_guard_suspended[seq_id] = true;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
                return true;
            }
            // Mixed token batch: filter out suspended sequences while preserving all active seq_ids per token.
            llama_batch filtered = llama_batch_init(batch_in.n_tokens, 0, max_seq_per_tok);
            std::vector<llama_seq_id> keep_seqs;
            keep_seqs.reserve((size_t) max_seq_per_tok);
            for (int32_t k = 0; k < batch_in.n_tokens; ++k) {
                keep_seqs.clear();
                const int32_t ns = batch_in.n_seq_id ? batch_in.n_seq_id[k] : 1;
                for (int32_t s = 0; s < ns; ++s) {
                    const llama_seq_id seq_id = batch_in.seq_id ? batch_in.seq_id[k][s] : 0;
                    if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && !ctx_guard_suspended[seq_id]) {
                        keep_seqs.push_back(seq_id);
                    }
                }
                if (keep_seqs.empty()) {
                    continue;
                }
                const llama_pos pos = batch_in.pos ? batch_in.pos[k] : (llama_pos) k;
                const bool want_logits = batch_in.logits ? (batch_in.logits[k] != 0) : false;
                common_batch_add(filtered, batch_in.token[k], pos, keep_seqs, want_logits);
            }
            const int ret = filtered.n_tokens > 0 ? llama_decode(ctx_dft, filtered) : 0;
            llama_batch_free(filtered);
            if (ret != 0) {
                LOG_WRN("%s: filtered draft batch decode failed (ret=%d); suspending active draft seqs\n", __func__, ret);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (active_seqs[seq_id]) {
                        ctx_guard_suspended[seq_id] = true;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            return true;
        }

        const int ret = llama_decode(ctx_dft, batch_in);

        if (ret != 0) {
            LOG_WRN("%s: failed to decode draft batch, ret = %d; suspending draft for lossless target fallback\n", __func__, ret);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                ctx_guard_suspended[seq_id] = true;
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
            }
            return true;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;
        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);
        std::vector<std::vector<float>> draft_probs;
        if (adapt_len_cfg.enabled) {
            draft_probs.resize(n_seq);
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            ngram_last_step[seq_id] = 0;

            if (!dp.drafting) {
                continue;
            }

            const int32_t req_draft = dp.n_max > 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
            const int32_t needed_end = (int32_t) dp.n_past + 1 + std::max(1, req_draft);
            if (ctx_guard_suspended[seq_id] || needed_end > safe_ctx) {
                if (!ctx_guard_suspended[seq_id]) {
                    LOG_WRN("[spec] draft-simple seq %d n_past=%d (+%d) exceeds draft safe context (%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            (int) seq_id, (int) dp.n_past, 1 + std::max(1, req_draft), safe_ctx);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
                dp.result->clear();
                continue;
            }

            // Feature #2: Zero-cost prompt N-gram pre-matcher (skips neural draft when hit).
            if (ngram_cfg.enabled && dp.prompt != nullptr && req_draft > 0) {
                common_speculative_ngram_context ng_ctx{};
                ng_ctx.n_kv = std::max<int32_t>(
                        std::max<int32_t>(0, (int32_t) dp.n_past),
                        static_cast<int32_t>(dp.prompt->size()));
                if (ngram_state[seq_id].try_draft(ngram_cfg, *dp.prompt, dp.id_last, req_draft, *dp.result, ng_ctx)) {
                    ngram_last_step[seq_id] = 1;
                    continue;
                }
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        if (n_drafting == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (adapt_len_cfg.enabled) {
                    draft_probs[seq_id].push_back(cur_p->data[0].p);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d\n", __func__, i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (adapt_len_cfg.enabled && !ngram_last_step[seq_id] && !dp.result->empty() &&
                draft_probs[seq_id].size() == dp.result->size()) {
                const int32_t req_draft = dp.n_max > 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
                const auto dec = common_speculative_adaptive_len_select(
                        adapt_len_cfg, draft_probs[seq_id].data(),
                        static_cast<int32_t>(draft_probs[seq_id].size()), req_draft,
                        /*probs_are_cumulative=*/false);
                adapt_len_stats.record(dec);
                if (dec.k_selected >= 0 && static_cast<size_t>(dec.k_selected) < dp.result->size()) {
                    dp.result->resize(static_cast<size_t>(dec.k_selected));
                }
            }

            if (!ngram_last_step[seq_id] && dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void set_verified(llama_seq_id seq_id, uint16_t n_verified) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified(static_cast<int32_t>(n_verified));
        }
    }

    void draft_empty(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified(0);
            ngram_last_step[seq_id] = 0;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!is_other && ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_accept(ngram_cfg, static_cast<int32_t>(n_accepted));
            ngram_last_step[seq_id] = 0;
        }
    }

    void print_extra_stats() const override {
        if (adapt_len_cfg.enabled && adapt_len_stats.n_calls > 0) {
            LOG_INF("statistics %16s: adaptive-len calls=%" PRIu64 " trunc=%" PRIu64 " avg_k=%.2f rows_saved=%.1f%%\n",
                    "draft-simple",
                    adapt_len_stats.n_calls, adapt_len_stats.n_truncated,
                    adapt_len_stats.avg_k_selected(), adapt_len_stats.draft_rows_saved_ratio() * 100.0);
        }
        if (ngram_cfg.enabled) {
            common_speculative_ngram_stats agg{};
            for (const auto & st : ngram_state) {
                agg.add_from(st.stats);
            }
            if (agg.n_queries > 0) {
                LOG_INF("statistics %16s: ngram-prematch queries=%" PRIu64 " hits=%" PRIu64 " (%.1f%% skip, k0_hits=%" PRIu64 ") "
                        "draft=%" PRIu64 " acc=%" PRIu64 " (%.1f%%) cd_skips=%" PRIu64 " rej_sig=%" PRIu64 " long_skips=%" PRIu64 "\n",
                        "draft-simple",
                        agg.n_queries, agg.n_hits, agg.hit_rate() * 100.0, agg.n_k0_hits,
                        agg.n_draft_tokens, agg.n_accepted_tokens, agg.accept_rate() * 100.0,
                        agg.n_cooldown_skips, agg.n_reject_sig_skips, agg.n_long_ctx_skips + agg.n_ev_skips);
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq)
        , params(params.draft)
    {
        LOG_INF("%s: adding speculative implementation 'draft-eagle3'\n", __func__);
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%f\n", __func__, params.draft.n_max, params.draft.n_min, params.draft.p_min);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        llama_sched_reserve(ctx_tgt);

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_pre_norm(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 2);
        }
    }

    bool process(const llama_batch & batch_in) override {
        return process_rows(batch_in, nullptr);
    }

    bool process_rows(const llama_batch & batch_in, const int32_t * src_rows) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                const int32_t feat_row = src_rows ? src_rows[i] : i;
                GGML_ASSERT(feat_row >= 0);
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) feat_row * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                LOG_ERR("%s: llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_pre_norm(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        __func__, rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_pre_norm_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d\n", __func__, i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    bool need_embd() const override {
        return false;
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    // G2-A4 freezes the confidence truncation off (p_min == 0): a fixed-size block with a
    // truncated candidate list would desync the proposal count from the block layout.
    bool p_min_is_greedy() const { return params.p_min == 0.0f; }

    common_params_speculative_draft params;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool is_mrope = false;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    int32_t selector_top_k = 0;
    const bool is_dspark;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;

    // dynamic adaptive speculative length / confidence state (non-A4 DFlash2 / DSpark)
    common_speculative_adaptive_config              adapt_cfg;
    std::vector<common_speculative_adaptive_state>  adapt_state;
    std::vector<common_speculative_step_plan>       adapt_plan;

    // Intra-step entropy-adaptive verify length (LLAMA_SPEC_ADAPTIVE_LEN, default OFF)
    common_speculative_adaptive_len_config          adapt_len_cfg;
    common_speculative_adaptive_len_stats           adapt_len_stats;

    // MoE I/O-aware online adaptive speculative depth controller (LLAMA_SPEC_IO_ADAPTIVE, default ON for MoE)
    common_speculative_io_adaptive_config              io_adapt_cfg;
    std::vector<common_speculative_io_adaptive_state>  io_adapt_state;
    std::vector<int64_t>                               io_step_start_us;
    std::vector<llama_moe_io_telemetry>                io_step_snap;
    std::vector<int32_t>                               io_step_caller_cap;
    std::vector<int32_t>                               io_step_k_planned;
    std::vector<float>                                 io_step_pruned_prob;
    std::vector<int32_t>                               io_last_verified;
    std::vector<uint8_t>                               io_step_active;
    std::vector<float>                                 io_step_draft_ms;
    std::vector<int32_t>                               io_step_n_kv;
    std::vector<uint8_t>                               io_zero_step_active;

    // Zero-cost prompt N-gram pre-matcher (LLAMA_SPEC_NGRAM_PREMATCH, default OFF)
    common_speculative_ngram_config                 ngram_cfg;
    std::vector<common_speculative_ngram_state>     ngram_state;
    std::vector<uint8_t>                            ngram_last_step;

    // Conditional Dynamic DDTree (LLAMA_SPEC_DDTREE, default OFF)
    common_speculative_ddtree_config                ddtree_cfg;
    bool                                            ddtree_active = false;
    common_speculative_ddtree_stats                 ddtree_stats;

    // per-instance cached env flags (evaluated once in constructor, avoiding per-step getenv)
    bool use_fused_inject_cfg     = true;
    bool defer_process_cfg        = true;
    bool fused_inject_denoise_cfg = false;

    struct pending_inject_state {
        std::vector<float>     features;
        std::vector<llama_pos> pos;
        int32_t                n_inj = 0;
    };
    std::vector<pending_inject_state> pending_inject;

    // per-seq guard: true once sequence exceeds draft safe context and falls back to target-only decoding
    std::vector<bool> ctx_guard_suspended;

    // -----------------------------------------------------------------------
    // G2-A4 (draft-pool) state
    // -----------------------------------------------------------------------
    struct a4_seq_state {
        int32_t last_accepted = -1; // accepted drafts of the last verify (-1 = none yet)
        int32_t last_n_draft  = 0;  // drafts proposed in the last cycle (may be < proposal_k when the budget/ctx is tight)
        bool    have_pool     = false;
        bool    pool_from_target = false; // true if the pool logits came from the target aux head

        std::vector<int32_t> pool_first;  // [pool_size] vocab ids, first-candidate pool
        std::vector<int32_t> pool_shared; // [pool_size] vocab ids, shared 2nd/3rd pool

        // draft post-norm hidden of the lookahead rows, [aux_rows * n_embd_dec], row-major
        std::vector<float> aux_hidden;
    };

    int32_t a4_block_rows  = 0;
    int32_t a4_proposal_k  = 0;
    int32_t a4_head_k      = 0;
    int32_t a4_aux_rows    = 0;
    int32_t a4_pool_size   = 0;
    bool    a4_armed       = false;
    bool    a4_pool_src_draft = false; // DEV ONLY fallback: pool from the draft's own full-vocab rows

    std::vector<a4_seq_state> a4;

    // cycle statistics (prototype observability: proves the pool/full switching happens)
    // T13 consumes the LLAMA_SPEC_A4_STATS=1 per-cycle lines:
    //   A4STAT seq=.. cycle=.. mode=pool|full n_draft=.. a_k=.. committed=.. trunc=.. src=target|draft
    bool    a4_stats = false;
    bool    a4_timing = false;           // LLAMA_SPEC_A4_TIMING=1: per-cycle stage timings (A4TIME lines)
    int64_t a4_n_pool_cycles = 0;
    int64_t a4_n_full_cycles = 0;
    int64_t a4_n_pool_target = 0;        // pool cycles whose logits came from the target aux head
    int64_t a4_n_trunc_cycles = 0;       // cycles where the caller truncated the draft (budget/ctx)
    int64_t a4_n_valid_cycles = 0;       // completed, non-truncated verify cycles
    int64_t a4_n_empty_cycles = 0;       // cycles that produced no proposal and never called accept()
    int64_t a4_sum_a_valid   = 0;        // accepted tokens, only for non-truncated cycles
    std::vector<int64_t> a4_hist_a_k;    // [proposal_k+1]
    std::vector<int64_t> a4_hist_n_draft;// [proposal_k+1]
    // pending per-cycle record, filled by draft() and emitted by accept() (which gets a_k)
    int64_t a4_last_pool_us = 0;         // pool construction (aux logits read + top-k), set by a4_prepare

    // Per-instance snapshot of MobiInfer common/ speculative runtime knobs.
    common_runtime_config rt_cfg;

    // ---- task-22 roadmap knobs (both default OFF) -------------------------------------------
    // (1a) LLAMA_A4_RESYNC_AFTER_REJECT=1: after an all-reject cycle (last_accepted == 0) emit no
    //      proposals for the next cycle, so that the next commit is decided by a 1-row decode
    //      (numerically identical to the plain sync decode).
    // (2)  LLAMA_A4_GUARD_TAU=<float>: read the target's verify-row margins (already on the host) and
    //      if min(top1-top2) over rows 0..3 is below tau, emit no proposals this cycle and force a
    //      full (no-pool) draft next cycle. tau = 0 disables the guard.
    bool a4_resync_after_reject() const { return rt_cfg.a4_resync_after_reject; }
    bool a4_guard_log() const           { return rt_cfg.a4_guard_log; }
    float a4_guard_tau() const          { return rt_cfg.a4_guard_tau; }
    bool a4_allow_htp_pool() const      { return rt_cfg.a4_allow_htp_pool; }

    int64_t a4_last_nospec_cycle = -100; // last cycle where we emitted 0 proposals (anti-stickiness)
    bool a4_guard_force_full = false;    // pending full request for the NEXT draft(), set by the guard
    bool a4_force_full_cycle = false;    // effective full request for THIS draft(), consumed from the pending flag
    bool a4_guard_unsafe     = false;    // set by the guard for THIS cycle (emit no proposals)
    bool a4_warned_htp_pool  = false;    // instance-local warning throttle (no cross-context races)
    bool a4_warned_htp_env   = false;    // invalid LLAMA_A4_ALLOW_HTP_POOL value warned once
    bool a4_warned_aux_logits = false;   // instance-local warning throttle
    bool a4_have_verify      = false;    // a target verify batch with output rows was processed
    std::vector<int32_t> a4_verify_rows; // batch token indices that actually have logits this verify
    int64_t a4_last_draft_end_us = 0;    // end of the previous draft(): the next entry measures the caller gap
    // per-mode cumulative stage sums for the A4TIME means
    int64_t a4tm_n_pool = 0, a4tm_n_full = 0;
    int64_t a4tm_draft_pool = 0, a4tm_draft_full = 0;
    int64_t a4tm_target_pool = 0, a4tm_target_full = 0;
    int64_t a4tm_pool_us_sum = 0, a4tm_aux_pool = 0, a4tm_aux_full = 0, a4tm_full_us_sum = 0;
    std::vector<int32_t> a4_pend_mode;     // [n_seq]
    std::vector<int32_t> a4_pend_ndraft;   // [n_seq] proposals produced by draft()
    std::vector<int32_t> a4_pend_verified; // [n_seq] proposals actually sent to the verifier

    int32_t a4_n_vocab = 0;              // target vocab size (pool ids / aux logits width)
    bool    a4_htp = false;              // HTP backend: the pool graph has a known divergence
    bool    a4_ctx_armed = false;        // the borrowed contexts were modified (needs restore)
    std::vector<int32_t> a4_idx_buf;     // [n_vocab] top-k scratch
    std::vector<float>   a4_merged_buf;  // [n_vocab] per-token max scratch

    // Reusable per-draft() sequence bookkeeping vectors (avoid 4 heap allocs per speculative step).
    std::vector<int32_t> draft_i_block_beg;
    std::vector<int32_t> draft_n_block;
    std::vector<int32_t> draft_a4_block_idx;
    std::vector<uint8_t> draft_a4_pool_mode;

    bool a4_active() const { return a4_armed; }

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
        , rt_cfg(common_runtime_config::from_env())
    {
        // If anything below throws after the A4 arm touched the borrowed contexts, undo it before
        // the object is considered constructed (the destructor will not run in that case).
        struct a4_arm_guard {
            common_speculative_impl_draft_dflash * self;
            bool committed = false;
            ~a4_arm_guard() {
                if (!committed) {
                    self->a4_restore_contexts();
                }
            }
        } a4_guard{this};

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        // Validate A4 model eligibility before touching target_layer_ids: a plain GGUF paired
        // with draft-dspark must fail with a diagnostic, not a GGML_ASSERT during construction.
        if (this->params.a4()) {
            if (!is_dspark) {
                throw std::invalid_argument("G2-A4 (--spec-block-rows > 0) requires the DSpark Markov head");
            }
            if (!llama_dflash_a4_supported(ctx_dft)) {
                throw std::invalid_argument("G2-A4: the draft model did not load DSpark Markov weights "
                        "(a plain GGUF/DFlash model cannot run the pool chain)");
            }
        }

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n == 0) {
            throw std::invalid_argument("DFlash draft model has no target_layer_ids metadata "
                    "(not a DFlash/DSpark draft)");
        }
        if (this->params.a4()) {
            const int32_t n_layer_tgt = common_a4_target_layer_limit(model_tgt);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const int32_t id = target_layer_ids[k];
                if (id < 0 || id >= n_layer_tgt) {
                    throw std::invalid_argument("G2-A4: draft target_layer_ids[" + std::to_string(k) +
                            "]=" + std::to_string(id) + " is outside target layer range [0, " +
                            std::to_string(n_layer_tgt) + ") - the draft does not match this target");
                }
            }
        }

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        if (selector_top_k && is_dspark) {
            throw std::invalid_argument("DFlash2 requires the dflash speculative type");
        }

        // read the trained block size from GGUF metadata. Keep causal_attn=false
        // by default because Hexagon HTP DFlash2 attention currently drops ~12 pp
        // when causal_attn=true; opt in via LLAMA_DFLASH_CAUSAL=1 for diagnostics.
        block_size = 16;
        bool causal_attn = false;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (rt_cfg.dflash_causal) {
                if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                    causal_attn = std::strcmp(buf, "true") == 0 || std::strcmp(buf, "1") == 0;
                }
            }
        }
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, causal_attn=%d, mask_token_id=%d, n_extract=%u\n",
                __func__, block_size, causal_attn ? 1 : 0, mask_token_id, target_layer_ids_n);
        if (const std::string cfg_summary = rt_cfg.format_summary(); !cfg_summary.empty()) {
            LOG_INF("[spec-cfg] %s\n", cfg_summary.c_str());
        }

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, DSpark yield a full block_size draft tokens
        const int32_t n_draft_max = is_dspark ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }

        // -------------------------------------------------------------------
        // G2-A4 (draft-pool): split of the runtime knobs
        //   block_rows=7 [anchor, MASK x 6] / proposal_k=3 / head_k=3 / aux_rows=3,
        //   pool_size=256. The block is decoded in a single ubatch and only the first
        //   proposal_k rows are read as candidates.
        // -------------------------------------------------------------------
        if (this->params.a4()) {
            if (!is_dspark) {
                throw std::invalid_argument("G2-A4 (--spec-block-rows > 0) requires the DSpark Markov head");
            }
            if (!p_min_is_greedy()) {
                throw std::invalid_argument("G2-A4 fixes p_min = 0 (confidence truncation is frozen off)");
            }
            if (n_embd_dec != n_embd_tgt) {
                throw std::invalid_argument("G2-A4: aux hidden needs the draft hidden size == target n_embd");
            }
            if (n_seq != 1 || llama_n_seq_max(ctx_dft) != 1) {
                throw std::invalid_argument("G2-A4: the draft-pool arm supports exactly one drafting "
                        "sequence (use --parallel 1)");
            }

            // Validate the *actually loaded* models before touching either context. The enum
            // `draft-dspark` only names the requested implementation; a plain DFlash GGUF has no
            // Markov weights and would otherwise abort in the pool graph.
            if (!llama_dflash_a4_supported(ctx_dft)) {
                throw std::invalid_argument("G2-A4: the draft model did not load DSpark Markov weights "
                        "(a plain DFlash GGUF cannot run the pool chain)");
            }

            char arch_tgt[64] = {};
            if (llama_model_meta_val_str(model_tgt, "general.architecture", arch_tgt, sizeof(arch_tgt)) < 0 ||
                std::strcmp(arch_tgt, "qwen35moe") != 0) {
                throw std::invalid_argument(std::string("G2-A4: the aux head is only implemented for the "
                        "qwen35moe target graph (target arch = ") + arch_tgt + ")");
            }

            const int32_t n_vocab_tgt = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            const int32_t n_vocab_dft = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
            if (n_vocab_tgt != n_vocab_dft) {
                throw std::invalid_argument("G2-A4: target and draft vocab sizes must be identical "
                        "(the target pool ids are used verbatim in the draft gathers): " +
                        std::to_string(n_vocab_tgt) + " != " + std::to_string(n_vocab_dft));
            }

            // Resolve the final shape before validating it. In particular, clamp block_rows to the
            // trained block size FIRST and derive aux_rows from that final value, otherwise a
            // clamped block can pass validation with stale derived dimensions.
            const int32_t block_rows = std::min(this->params.block_rows, n_draft_max);
            if (block_rows != this->params.block_rows) {
                LOG_WRN("%s: A4 block_rows=%d exceeds the trained block size %d -- clamping to %d\n",
                        __func__, this->params.block_rows, n_draft_max, block_rows);
            }

            // The raw shape was already validated during argument parsing / need_n_rs_seq; resolve
            // it again against the *clamped* trained block size. Both paths use the same helper, so
            // proposal/head/aux and the 2*head_k test cannot drift apart.
            common_a4_shape shape;
            try {
                shape = common_a4_resolve_shape(this->params, block_rows, this->params.n_max);
            } catch (const std::invalid_argument & err) {
                throw std::invalid_argument(std::string("G2-A4 invalid shape after block clamp: ") + err.what());
            }
            const int32_t proposal_k = shape.proposal_k;
            const int32_t head_k     = shape.head_k;
            const int32_t aux_rows   = shape.aux_rows;
            const int32_t pool_size  = this->params.pool_size;

            auto invalid = [&](const char * why) {
                throw std::invalid_argument(std::string("G2-A4 invalid shape (") +
                        "block_rows=" + std::to_string(block_rows) +
                        ", proposal_k=" + std::to_string(proposal_k) +
                        ", head_k=" + std::to_string(head_k) +
                        ", aux_rows=" + std::to_string(aux_rows) + "): " + why);
            };
            if (aux_rows > LLAMA_MAX_AUX_ROWS) {
                invalid("aux_rows exceeds LLAMA_MAX_AUX_ROWS");
            }
            if (pool_size > n_embd_dec) {
                invalid("pool larger than n_embd cannot be published");
            }
            if (pool_size > n_vocab_tgt) {
                invalid("pool larger than the vocabulary (pool ids would be out of range)");
            }

            a4_block_rows = block_rows;
            a4_proposal_k = proposal_k;
            a4_head_k     = head_k;
            a4_aux_rows   = aux_rows;
            a4_pool_size  = pool_size;

            // n_max is the legacy "candidate count"; keep it aligned with proposal_k
            this->params.n_max = a4_proposal_k;
            this->params.n_min = std::min(this->params.n_min, a4_proposal_k);

            a4_armed = true;

            // The real A4 arm builds the pool from the target aux head logits (T10). Until that
            // channel exists a DEV ONLY fallback can build the pool from the draft's own
            // full-vocab rows; it must be requested explicitly (flag or env) and is logged.
            a4_pool_src_draft = this->params.pool_src == COMMON_SPECULATIVE_POOL_SRC_DRAFT ||
                (this->params.pool_src == COMMON_SPECULATIVE_POOL_SRC_AUTO && rt_cfg.dspark_a4_dev_pool);
            if (a4_pool_src_draft) {
                // the A4 full arm now runs the full-vocab head only on the head_k candidate rows, so the
                // lookahead rows (head_k+1..) have no draft logits any more -> the dev-only source cannot
                // be built; the target aux head (T10) is the real path
                a4_pool_src_draft = false;
                LOG_WRN("%s: G2-A4: the DEV ONLY draft-logits pool source is no longer available "
                        "(the full head only covers head_k rows) - using the target aux channel\n", __func__);
            }

            a4.resize(n_seq);
            for (auto & s : a4) {
                s.pool_first .assign(a4_pool_size, 0);
                s.pool_shared.assign(a4_pool_size, 0);
                s.aux_hidden.assign((size_t) a4_aux_rows * n_embd_dec, 0.0f);
            }
            a4_n_vocab = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
            a4_htp = common_speculative_model_is_htp(model_tgt) || common_speculative_model_is_htp(model_dft);
            if (!rt_cfg.a4_allow_htp_pool_raw.empty() && !rt_cfg.a4_allow_htp_pool && !a4_warned_htp_env) {
                a4_warned_htp_env = true;
                LOG_WRN("%s: LLAMA_A4_ALLOW_HTP_POOL='%s' is not exactly '1' - HTP pool stays "
                        "disabled\n", __func__, rt_cfg.a4_allow_htp_pool_raw.c_str());
            }
            a4_idx_buf   .assign(a4_n_vocab, 0);
            a4_merged_buf.assign(a4_n_vocab, 0.0f);

            a4_stats  = rt_cfg.spec_a4_stats;
            a4_timing = rt_cfg.spec_a4_timing;
            a4_hist_a_k    .assign(a4_proposal_k + 1, 0);
            a4_hist_n_draft.assign(a4_proposal_k + 1, 0);
            a4_pend_mode    .assign(n_seq, 0);
            a4_pend_ndraft  .assign(n_seq, -1);
            a4_pend_verified.assign(n_seq, -1);
            if (a4_stats) {
                LOG_INF("%s: G2-A4 per-cycle stats enabled (LLAMA_SPEC_A4_STATS)\n", __func__);
            }

            LOG_INF("%s: G2-A4 draft-pool arm: n_rs_seq=%u (LLAMA_A4_RS_SEQ override = %s)\n", __func__,
                    llama_n_rs_seq(ctx_tgt), rt_cfg.a4_rs_seq_present ? rt_cfg.a4_rs_seq_raw.c_str() : "-");
            LOG_INF("%s: G2-A4 draft-pool arm: block_rows=%d proposal_k=%d head_k=%d aux_rows=%d pool_size=%d mode=%s src=%s\n",
                    __func__, a4_block_rows, a4_proposal_k, a4_head_k, a4_aux_rows, a4_pool_size,
                    this->params.pool_mode == COMMON_SPECULATIVE_POOL_MODE_POOL ? "pool" :
                    this->params.pool_mode == COMMON_SPECULATIVE_POOL_MODE_FULL ? "full" : "auto",
                    this->params.pool_src  == COMMON_SPECULATIVE_POOL_SRC_TARGET ? "target" :
                    this->params.pool_src  == COMMON_SPECULATIVE_POOL_SRC_DRAFT  ? "draft(DEV ONLY)" : "auto");

            llama_dflash_a4_arm(ctx_dft, a4_pool_size, a4_head_k, a4_aux_rows, a4_block_rows);
            a4_ctx_armed = true;

            // reserve the aux rows on the target context (T10)
            llama_set_aux_head(ctx_tgt, (uint32_t) a4_aux_rows);

            // T20 (device top-k over the aux rows) is a measured **NO-GO** on the phone: the HTP
            // TOP_K whole-row select/sort moves the cost into the target decode
            // (dev-host per-pair +1.4/+4.7/+2.2/+5.4/+6.7/+9.9 ms => +5.05 +- 3.25 ms/cycle,
            //  target_us +4.88, pool_us -1.54, total +3.45) - it does NOT pay for the 3 MB D2H it
            // removes. Default is therefore the host top-k path; the device channel stays behind an
            // explicit opt-in for reproduction only.
            const bool aux_topk_dev  = rt_cfg.aux_topk_dev;
            const bool aux_topk_host = rt_cfg.aux_topk_host; // legacy override: force the host path
            // the device channel is only defined for 3 aux rows and k <= 4096 - anything else must
            // explicitly fall back to the host F32 channel instead of hitting the setter assert
            const bool dev_topk_supported = a4_aux_rows == 3 && a4_pool_size <= 4096;
            const bool use_dev_topk = aux_topk_dev && !aux_topk_host && dev_topk_supported;
            if (aux_topk_dev && !aux_topk_host && !dev_topk_supported) {
                LOG_WRN("%s: G2-A4: LLAMA_AUX_TOPK_DEV ignored (aux_rows=%d, pool_size=%d; the "
                        "device channel needs aux_rows == 3 and k <= 4096) - using host top-k\n",
                        __func__, a4_aux_rows, a4_pool_size);
            }
            if (use_dev_topk) {
                llama_set_aux_top_k(ctx_tgt, (uint32_t) a4_pool_size);
            }
            LOG_INF("%s: G2-A4 pool source: %s (top_k channel = %u)\n", __func__,
                    use_dev_topk ? "device top-k ids+vals [T20 NO-GO, opt-in]" : "host top-k over F32 aux logits (default)",
                    llama_n_aux_top_k(ctx_tgt));

            if (a4_htp) {
                LOG_WRN("%s: G2-A4: HTP backend detected - the pool graph has an unexplained output "
                        "divergence there, so pool cycles fall back to the full-vocab head "
                        "(set LLAMA_A4_ALLOW_HTP_POOL=1 only for experiments)\n", __func__);
            }
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0,          n_seq);
        batch_inject = llama_batch_init(llama_n_batch(ctx_dft), n_embd_dec, n_seq);

        // embd batches on an M-RoPE draft need 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;
        if (is_mrope) {
            free(batch_inject.pos);
            batch_inject.pos = (llama_pos *) malloc(sizeof(llama_pos) * 4 * llama_n_batch(ctx_dft));
        }

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 1;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        llama_sched_reserve(ctx_tgt);

        // A4 publishes aux hidden / z through the pre-norm channel for *all* block rows, but the copy
        // length of the masked mode is n_outputs (only the head_k rows request logits) -> use the
        // unmasked mode for A4 so every block row shows up in the channel.
        llama_set_embeddings_pre_norm(ctx_dft, true, /*masked*/ !a4_armed && !selector_top_k);
        llama_set_causal_attn(ctx_dft, causal_attn);
        llama_sched_reserve(ctx_dft);

        // Cache per-instance runtime flags once at construction time.
        use_fused_inject_cfg = !rt_cfg.q4_rs_rows && rt_cfg.dflash_fused_inject;
        defer_process_cfg    = rt_cfg.dflash_defer_process;
        {
            const char * v = std::getenv("LLAMA_DFLASH_FUSED_INJECT_DENOISE");
            fused_inject_denoise_cfg = use_fused_inject_cfg && v && v[0] == '1' && v[1] == '\0';
        }
        pending_inject.resize(n_seq);

        // Resolve MoE I/O-aware adaptive speculative depth config first so unified
        // LLAMA_SPEC_DEPTH_MODE (auto|io|legacy|off) governs both outer controllers cleanly.
        io_adapt_cfg = common_speculative_resolve_io_adaptive_config();
        if (a4_armed || this->params.n_max < 1) {
            io_adapt_cfg.enabled = false;
        }

        // Configure dynamic adaptive speculative length controller (non-A4 DFlash2 / DSpark).
        bool adapt_on = this->params.adaptive;
        if (rt_cfg.spec_adaptive >= 0) {
            adapt_on = rt_cfg.spec_adaptive != 0;
        }
        if (io_adapt_cfg.depth_mode_explicit) {
            if (io_adapt_cfg.depth_mode == COMMON_SPEC_DEPTH_MODE_LEGACY) {
                adapt_on = true;
            } else if (io_adapt_cfg.depth_mode == COMMON_SPEC_DEPTH_MODE_OFF) {
                adapt_on = false;
            }
        }
        adapt_cfg.enabled     = adapt_on && !a4_armed && this->params.n_max >= 2;
        adapt_cfg.n_max_cap   = std::max<int32_t>(1, this->params.n_max);
        adapt_cfg.n_base      = this->params.n_base > 0
            ? std::clamp(this->params.n_base, 1, adapt_cfg.n_max_cap)
            : adapt_cfg.n_max_cap;
        adapt_cfg.n_min_adapt = std::min<int32_t>(3, adapt_cfg.n_base);
        adapt_cfg.p_min_base  = this->params.p_min;
        adapt_cfg.p_min_low   = std::max(this->params.p_min, selector_top_k ? 0.25f : 0.40f);
        adapt_cfg.p_min_ext   = this->params.p_min_ext >= 0.0f
            ? this->params.p_min_ext
            : (selector_top_k ? 0.40f : 0.45f);
        adapt_state.resize(n_seq);
        adapt_plan.resize(n_seq);
        for (auto & st : adapt_state) {
            st.reset(adapt_cfg);
        }
        if (adapt_cfg.enabled) {
            LOG_INF("%s: - adaptive spec enabled: n_min=%d, n_base=%d, n_max_cap=%d, p_min_base=%.2f, p_min_low=%.2f, p_min_ext=%.2f\n",
                    __func__, adapt_cfg.n_min_adapt, adapt_cfg.n_base, adapt_cfg.n_max_cap,
                    adapt_cfg.p_min_base, adapt_cfg.p_min_low, adapt_cfg.p_min_ext);
        }

        // Configure intra-step entropy-adaptive verify length (non-A4 DFlash2 / DSpark, default OFF).
        adapt_len_cfg = common_speculative_resolve_adaptive_len_config();
        if (a4_armed || this->params.n_max < 2) {
            adapt_len_cfg.enabled = false;
        }
        if (adapt_len_cfg.enabled) {
            LOG_INF("%s: - entropy-adaptive verify length enabled: min_draft=%d, max_draft=%d, p_surv_min=%.3f, row_cost=%.3f, buckets=0x%x\n",
                    __func__, adapt_len_cfg.min_draft, adapt_len_cfg.effective_max_draft(this->params.n_max),
                    (double) adapt_len_cfg.effective_p_surv_min(), (double) adapt_len_cfg.effective_row_cost_ratio(),
                    adapt_len_cfg.allowed_k_mask);
        }

        // Initialize MoE I/O-aware adaptive speculative depth state (complete no-op on non-MoE models).
        io_adapt_state.resize(n_seq);
        io_step_start_us.assign(n_seq, 0);
        io_step_snap.assign(n_seq, llama_moe_io_telemetry{});
        io_step_caller_cap.assign(n_seq, 0);
        io_step_k_planned.assign(n_seq, 0);
        io_step_pruned_prob.assign(n_seq, -1.0f);
        io_last_verified.assign(n_seq, 0);
        io_step_active.assign(n_seq, 0);
        io_step_draft_ms.assign(n_seq, 0.0f);
        io_step_n_kv.assign(n_seq, 0);
        io_zero_step_active.assign(n_seq, 0);
        for (auto & st : io_adapt_state) {
            st.reset();
        }
        if (io_adapt_cfg.enabled) {
            llama_moe_io_telemetry io_probe{};
            if (llama_moe_get_io_telemetry(this->params.ctx_tgt, &io_probe)) {
                LOG_INF("%s: - io-adaptive spec enabled: min=%d, win_cap=%d (W=%d, max_rows=%d), hyst=%.2f, high_hit=%.2f, miss_exp=%.2f\n",
                        __func__, io_adapt_cfg.min_draft, io_adapt_cfg.win_cap_enabled ? 1 : 0,
                        io_probe.window_width, io_probe.window_max_rows,
                        (double) io_adapt_cfg.hysteresis, (double) io_adapt_cfg.high_hit_bypass,
                        (double) io_adapt_cfg.miss_exp);
            }
        }

        // Configure zero-cost prompt N-gram pre-matcher (non-A4 DFlash2 / DSpark, default OFF).
        ngram_cfg = common_speculative_resolve_ngram_prematch_config();
        if (a4_armed || this->params.n_max < 1) {
            ngram_cfg.enabled = false;
        }
        ngram_state.resize(n_seq);
        ngram_last_step.assign(n_seq, 0);
        if (ngram_cfg.enabled) {
            LOG_INF("%s: - prompt n-gram pre-matcher enabled: n_min=%d, n_max_gram=%d, min_draft=%d, window=%d, "
                    "cooldown=%d, unique=%d, long_ctx_kv=%d (min=%d, ambig=%d, k0_fb=%d)\n",
                    __func__, ngram_cfg.effective_n_min(), ngram_cfg.effective_n_max_gram(),
                    ngram_cfg.effective_min_draft(), ngram_cfg.effective_window_pow2(),
                    ngram_cfg.cooldown_steps, ngram_cfg.require_unique ? 1 : 0,
                    ngram_cfg.long_ctx_n_kv, ngram_cfg.effective_long_ctx_n_min(),
                    ngram_cfg.effective_long_ctx_ambig_min(), ngram_cfg.fallback_on_k0 ? 1 : 0);
        }

        // Configure Stage-3 Conditional Dynamic DDTree (default OFF, gated on LLAMA_SPEC_DDTREE=1).
        ddtree_cfg = common_speculative_resolve_ddtree_config(this->params);
        if (ddtree_cfg.enabled) {
            if (a4_armed) {
                LOG_WRN("%s: LLAMA_SPEC_DDTREE=1 ignored because G2-A4 pool mode is active\n", __func__);
            } else if (!selector_top_k) {
                LOG_WRN("%s: LLAMA_SPEC_DDTREE=1 requested on non-selector draft model; keeping linear chain drafting\n",
                        __func__);
            } else if (common_speculative_ddtree::can_use_single_seq_tree(
                    model_tgt, ctx_tgt, ddtree_cfg.effective_max_rows())) {
                ddtree_active = true;
                if (adapt_len_cfg.enabled) {
                    LOG_INF("%s: LLAMA_SPEC_DDTREE=1 + LLAMA_SPEC_ADAPTIVE_LEN=1 both set; "
                            "DDTree takes precedence on DFlash2 steps (adaptive-len bypassed during tree expansion)\n",
                            __func__);
                }
                LOG_INF("%s: - DFlash2 DDTree active: max_rows=%d, temp=%.2f, top_k=%d, max_depth=%d, min_prob=%.3f\n",
                        __func__, ddtree_cfg.effective_max_rows(), (double) ddtree_cfg.effective_temp(),
                        ddtree_cfg.effective_top_k(), ddtree_cfg.effective_max_depth(),
                        (double) ddtree_cfg.min_cum_prob);
            }
        }
        ctx_guard_suspended.assign(n_seq, false);

        a4_guard.committed = true;
    }

    // Undo everything the A4 arm changed on the borrowed target/draft contexts. Called both from
    // the destructor and from the constructor's failure path, so a failed arm cannot leave the
    // target with the aux LM-head shape or the device top-k channel configured.
    void a4_restore_contexts() {
        if (!a4_ctx_armed) {
            return;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        if (ctx_tgt != nullptr) {
            // top_k first: it may still hold host buffers tied to the aux row count
            llama_set_aux_top_k(ctx_tgt, 0);
            llama_set_aux_head (ctx_tgt, 0);
        }
        if (ctx_dft != nullptr) {
            llama_dflash_a4_disarm(ctx_dft);
            // restore the legacy masked pre-norm channel (A4 had switched it to unmasked)
            llama_set_embeddings_pre_norm(ctx_dft, true, true);
        }
        a4_ctx_armed = false;
    }

    ~common_speculative_impl_draft_dflash() override {
        // emit the summary of the trailing (partial) 8-cycle batch, otherwise a short run that
        // stops between two summary points would report nothing
        if (a4_armed && a4_stats) {
            const int64_t n_cycles = a4_n_pool_cycles + a4_n_full_cycles;
            if (n_cycles > 0 && n_cycles % 8 != 0) {
                a4_emit_summary(n_cycles);
            }
        }
        a4_restore_contexts();

        llama_batch_free(batch);
        llama_batch_free(batch_inject);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        adapt_state[seq_id].reset(adapt_cfg);
        pending_inject[seq_id].n_inj = 0;
        pending_inject[seq_id].features.clear();
        pending_inject[seq_id].pos.clear();
        io_adapt_state[seq_id].reset();
        io_step_start_us[seq_id] = 0;
        io_step_caller_cap[seq_id] = 0;
        io_step_k_planned[seq_id] = 0;
        io_step_pruned_prob[seq_id] = -1.0f;
        io_last_verified[seq_id] = 0;
        io_step_active[seq_id] = 0;
        io_step_draft_ms[seq_id] = 0.0f;
        io_step_n_kv[seq_id] = 0;
        io_zero_step_active[seq_id] = 0;
        ngram_last_step[seq_id] = 0;
        if (ngram_cfg.enabled) {
            ngram_state[seq_id].reset(ngram_cfg, prompt);
        }

        // Reset all per-request A4 state even for a BOS-only prompt (prompt.size() == 0): the
        // guard/resync/verify-row state must never leak into the next request.
        if (a4_armed) {
            a4_guard_force_full = false;
            a4_force_full_cycle = false;
            a4_guard_unsafe     = false;
            a4_have_verify      = false;
            a4_verify_rows.clear();
            a4_last_nospec_cycle = -100;
            a4_pend_mode    [seq_id] = 0;
            a4_pend_ndraft  [seq_id] = -1;
            a4_pend_verified[seq_id] = -1;
            // discard any pending aux upload / readback from the previous request
            llama_aux_clear_seq(params.ctx_tgt, seq_id);

            // a new generation invalidates the pool and the acceptance history of this sequence
            auto & st = a4[seq_id];
            st.last_accepted  = -1;
            st.have_pool      = false;
            st.pool_from_target = false;
            llama_dflash_a4_set_pool(params.ctx_dft, seq_id,
                    st.pool_first.data(), st.pool_shared.data(), a4_pool_size, -1, false);
            // begin() only resets the pool contents; the preceding prompt/feature decodes are not
            // the A4 draft block, so do not leave the per-decode marker armed.
            llama_dflash_a4_clear_decode(params.ctx_dft);
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            ctx_guard_suspended[seq_id] = false;
            return;
        }

        const int32_t safe_ctx = common_speculative_draft_safe_ctx(params.ctx_dft);
        const int32_t block_need = a4_armed ? a4_block_rows : (params.n_max + (is_dspark ? 0 : 1));
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (ctx_guard_suspended[seq_id]) {
            if (N + block_need <= safe_ctx && pos_max >= N - 1) {
                ctx_guard_suspended[seq_id] = false;
            } else {
                return;
            }
        }

        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        return process_rows(batch_in, nullptr);
    }

    bool process_rows(const llama_batch & batch_in, const int32_t * src_rows) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        const bool media_features_enabled = rt_cfg.dspark_media_features;
        // A vision model with mmproj prefills even text prompts as one embedding
        // batch ("route A"). DFlash must process those too, otherwise its KV is
        // never populated during prefill (ctx_dft pos_max == -1) and drafting
        // degrades / llama_decode fails. The injection logic below only uses
        // media_features to pick the M-RoPE position rows, so it is valid for
        // both DFlash and DSpark.
        const bool media_features = media_features_enabled &&
            batch_in.token == nullptr && batch_in.embd != nullptr;
        if (!media_features && (batch_in.token == nullptr || batch_in.embd != nullptr)) {
            return true;
        }

        // Remember which rows of the target verify batch actually requested logits. The next
        // draft() may only query those indices; llama_get_logits_ith() aborts on a valid-looking
        // but non-output index in Debug builds.
        if (a4_armed) {
            a4_record_verify_batch(batch_in);
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);
        const int32_t block_need = a4_armed ? a4_block_rows : (this->params.n_max + (is_dspark ? 0 : 1));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            llama_pos min_pos = std::numeric_limits<llama_pos>::max();
            llama_pos max_pos = std::numeric_limits<llama_pos>::min();
            for (int32_t k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                if (batch_in.seq_id && batch_in.seq_id[k][0] != seq_id) {
                    continue;
                }
                min_pos = std::min(min_pos, batch_in.pos[k]);
                max_pos = std::max(max_pos, batch_in.pos[k]);
            }
            if (min_pos > max_pos) {
                continue;
            }
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
            const bool can_resume_from_reset = (min_pos == 0 || dft_pos_max < 0);
            const bool can_resume_contiguous = (dft_pos_max >= 0 && dft_pos_max + 1 == min_pos);
            if ((can_resume_from_reset || can_resume_contiguous) &&
                ctx_guard_suspended[seq_id] && max_pos + 1 + block_need <= safe_ctx) {
                ctx_guard_suspended[seq_id] = false;
                LOG_INF("[spec] %s seq %d %s at pos %d; resuming speculative decoding\n",
                        is_dspark ? "draft-dspark" : "draft-dflash", (int) seq_id,
                        can_resume_contiguous ? "resumed contiguously" : "restarted",
                        (int) min_pos);
            }
            if (ctx_guard_suspended[seq_id] || max_pos + 1 + block_need > safe_ctx) {
                if (!ctx_guard_suspended[seq_id]) {
                    LOG_WRN("[spec] %s seq %d pos %d (+%d) exceeds draft safe context (%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            is_dspark ? "draft-dspark" : "draft-dflash",
                            (int) seq_id, (int) max_pos, block_need, safe_ctx);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // gather this chunk's target features, interleaved by extract layer
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t batch_row = i_batch_beg[seq_id] + offset + i;
                        const int32_t feat_row  = src_rows ? src_rows[batch_row] : batch_row;
                        GGML_ASSERT(feat_row >= 0);
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) feat_row * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                // Fused target-feature encode (fc + output_norm_enc) + KV cache injection in one
                // llama_decode() call, avoiding the separate llama_encode RPC, D2H readback of inp_g,
                // CPU memcpy, and H2D re-upload. Keep the legacy 2-step path when LLAMA_Q4_RS_ROWS=1
                // (diagnostic hash logging needs intermediate inp_g) or LLAMA_DFLASH_FUSED_INJECT=0.
                const bool use_fused_inject = use_fused_inject_cfg;

                if (use_fused_inject) {
                    if (fused_inject_denoise_cfg && n_seq == 1 && !a4_armed && !media_features &&
                        n_chunk > 0 && n_chunk <= 16 && offset == 0 && n_chunk == n_rows &&
                        pending_inject[seq_id].n_inj == 0) {
                        auto & pend = pending_inject[seq_id];
                        pend.n_inj = n_chunk;
                        pend.features.assign(features_buf.data(),
                                features_buf.data() + (size_t) n_chunk * (size_t) n_embd_enc);
                        pend.pos.resize((size_t) n_chunk);
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            pend.pos[(size_t) i] = batch_in.pos[i_batch_beg[seq_id] + i];
                        }
                        continue;
                    }

                    llama_batch fused_batch = batch_inject;
                    fused_batch.n_tokens    = n_chunk;
                    fused_batch.embd        = features_buf.data();

                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p = batch_in.pos[row];
                        fused_batch.pos[i] = p;
                        if (is_mrope) {
                            for (int32_t axis = 1; axis < 4; ++axis) {
                                fused_batch.pos[axis * n_chunk + i] = media_features
                                    ? batch_in.pos[axis * n_tokens + row]
                                    : (axis == 3 ? 0 : p);
                            }
                        }
                        fused_batch.n_seq_id[i]  = 1;
                        fused_batch.seq_id[i][0] = seq_id;
                        fused_batch.logits[i]    = false;
                    }

                    struct fused_inject_guard {
                        llama_context * ctx;
                        ~fused_inject_guard() { llama_dflash_set_fused_inject(ctx, false); }
                    } guard{ctx_dft};
                    llama_dflash_set_fused_inject(ctx_dft, true);

                    const int32_t rc = llama_decode(ctx_dft, fused_batch);
                    if (rc != 0) {
                        LOG_WRN("%s: fused llama_decode(ctx_dft) failed rc=%d (seq=%d, n_tokens=%d, offset=%d); "
                                "suspending draft and falling back to lossless target decoding\n",
                                __func__, rc, (int) seq_id, (int) n_chunk, (int) offset);
                        ctx_guard_suspended[seq_id] = true;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                        break;
                    }
                    if (media_features) {
                        LOG_INF("DSpark: fused-injected %d media target-feature rows for seq %d (%d position rows)\n",
                                n_chunk, seq_id, is_mrope ? 4 : 1);
                    }
                    continue;
                }

                // fuse extracted features through DFlash encoder
                // M-RoPE drafts read 4 position rows per token from embd batches, so pass them explicitly
                std::vector<llama_pos> enc_pos;
                if (is_mrope) {
                    enc_pos.resize((size_t) 4 * n_chunk);
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p = batch_in.pos[row];
                        // Embedding media batches carry section-major M-RoPE
                        // coordinates. Text token batches carry one scalar row.
                        for (int32_t axis = 0; axis < 4; ++axis) {
                            enc_pos[axis * n_chunk + i] = media_features
                                ? batch_in.pos[axis * n_tokens + row]
                                : (axis == 3 ? 0 : p);
                        }
                    }
                }

                llama_batch enc_batch = {
                    /*.n_tokens =*/ n_chunk,
                    /*.token    =*/ nullptr,
                    /*.embd     =*/ features_buf.data(),
                    /*.pos      =*/ is_mrope ? enc_pos.data() : nullptr,
                    /*.n_seq_id =*/ nullptr,
                    /*.seq_id   =*/ nullptr,
                    /*.logits   =*/ nullptr,
                };

                int32_t rc = llama_encode(ctx_dft, enc_batch);
                if (rc != 0) {
                    LOG_WRN("%s: llama_encode(ctx_dft) failed rc=%d (seq=%d, n_tokens=%d, offset=%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            __func__, rc, (int) seq_id, (int) n_chunk, (int) offset);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    break;
                }

                const float * inp_g = llama_get_embeddings_pre_norm(ctx_dft);
                GGML_ASSERT(inp_g && "DFlash encoder produced no output.");

                if (rt_cfg.q4_rs_rows) {
                    const auto hash_row = [](const float * data, size_t count) {
                        const auto * bytes = reinterpret_cast<const unsigned char *>(data);
                        uint64_t hash = 14695981039346656037ULL;
                        for (size_t byte = 0; byte < count * sizeof(float); ++byte) {
                            hash = (hash ^ bytes[byte]) * 1099511628211ULL;
                        }
                        return hash;
                    };
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        if (batch_in.pos[row] < 271 || batch_in.pos[row] > 768) {
                            continue;
                        }
                        LOG_INF("Q4RSROW seq=%d pos=%d token=%d target_rows=%d enc_rows=%d "
                                "features=%016" PRIx64 " encoded=%016" PRIx64 "\n",
                                seq_id, batch_in.pos[row], batch_in.token ? batch_in.token[row] : -1,
                                n_tokens, n_chunk,
                                hash_row(features_buf.data() + (size_t) i * n_embd_enc, n_embd_enc),
                                hash_row(inp_g + (size_t) i * n_embd_dec, n_embd_dec));
                    }
                }

                // inject the DFlash decoder K/V cache at the tokens' target positions
                batch_inject.n_tokens = n_chunk;
                std::memcpy(batch_inject.embd, inp_g, (size_t) n_chunk * n_embd_dec * sizeof(float));

                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t row = i_batch_beg[seq_id] + offset + i;
                    const llama_pos p = batch_in.pos[row];
                    batch_inject.pos[i] = p;
                    if (is_mrope) {
                        for (int32_t axis = 1; axis < 4; ++axis) {
                            batch_inject.pos[axis * n_chunk + i] = media_features
                                ? batch_in.pos[axis * n_tokens + row]
                                : (axis == 3 ? 0 : p);
                        }
                    }
                    batch_inject.n_seq_id[i]  = 1;
                    batch_inject.seq_id[i][0] = seq_id;
                    batch_inject.logits[i]    = false;
                }
                rc = llama_decode(ctx_dft, batch_inject);
                if (rc != 0) {
                    LOG_WRN("%s: llama_decode(ctx_dft) failed rc=%d (seq=%d, n_tokens=%d, offset=%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            __func__, rc, (int) seq_id, (int) n_chunk, (int) offset);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    break;
                }
                if (media_features) {
                    LOG_INF("DSpark: injected %d media target-feature rows for seq %d (%d position rows)\n",
                            n_chunk, seq_id, is_mrope ? 4 : 1);
                }
            }
        }

        return true;
    }

    // -----------------------------------------------------------------------
    // G2-A4 helpers
    //
    // pool = top-`pool_size` vocab ids. The id order is the contract with the draft
    // graph: the same vector is used for the lm_head row gather, the W2 row gather and
    // the host-side index -> token mapping, so all three are in the same order.
    // -----------------------------------------------------------------------
    // Top-k vocab ids of one logits row.
    // note: a single sequential pass + a size-k min-heap is ~10-20x faster than
    // std::partial_sort over n_vocab index entries (the indirect v[] lookups made it the host
    // hotspot: ~248k random accesses per pool, twice per cycle).
    void a4_top_k(const float * v, int32_t k, std::vector<int32_t> & out) {
        GGML_ASSERT(k <= a4_n_vocab);
        out.clear();
        out.reserve(k);

        // Full order: higher value first, then smaller token id. The heap must use the same
        // order as the final sort, otherwise a tie at the k-th boundary keeps an arbitrary id
        // (e.g. [0,0,1], k=2 used to return [2,1] instead of [2,0]).
        auto better = [v](int32_t a, int32_t b) {
            return v[a] > v[b] || (v[a] == v[b] && a < b);
        };
        // min-heap w.r.t. `better`: out.front() is the worst kept id (lowest value, then
        // largest id), so replacing it keeps the best k under the same full order.
        for (int32_t i = 0; i < a4_n_vocab; ++i) {
            if ((int32_t) out.size() < k) {
                out.push_back(i);
                std::push_heap(out.begin(), out.end(), better);
            } else if (better(i, out.front())) {
                std::pop_heap(out.begin(), out.end(), better);
                out.back() = i;
                std::push_heap(out.begin(), out.end(), better);
            }
        }

        std::sort(out.begin(), out.end(), better);
    }

    // T20: rebuild the pools from the device top-k channel.
    //   ids  = [row0 top-k | row1 top-k | row2 top-k]   (3k)
    //   vals = [values of (ids1||ids2) on row1 | on row2] (4k)
    // The shared pool is the exact top_k(max(row1,row2)): that set is always contained in the union
    // of the two per-row top-k lists, and every union member has both values -> exact merge.
    void a4_build_pool_from_topk(const int32_t * ids, const float * vals, a4_seq_state & st) {
        const int32_t k = a4_pool_size;

        // first-candidate pool = aux row 0 top-k (already sorted by the device)
        std::copy(ids, ids + k, st.pool_first.begin());

        struct cand { float v; int32_t id; };
        std::vector<cand> cs;
        cs.reserve(2*k);
        for (int32_t j = 0; j < 2*k; ++j) {
            const float v1 = vals[j];
            const float v2 = vals[2*k + j];
            cs.push_back({ v1 > v2 ? v1 : v2, ids[k + j] });
        }
        std::sort(cs.begin(), cs.end(), [](const cand & a, const cand & b) {
            return a.v > b.v || (a.v == b.v && a.id < b.id);
        });

        // dedupe (keep the highest-scoring copy), then pad by repeating the last id (gathering the
        // same row twice is harmless for the draft graph)
        std::unordered_set<int32_t> seen;
        seen.reserve(2*k);
        int32_t n = 0;
        for (const auto & c : cs) {
            if (n >= k) {
                break;
            }
            if (seen.insert(c.id).second) {
                st.pool_shared[n++] = c.id;
            }
        }
        GGML_ASSERT(n > 0);
        for (int32_t j = n; j < k; ++j) {
            st.pool_shared[j] = st.pool_shared[n - 1];
        }

        st.have_pool = true;
    }

    // rows[0] -> first-candidate pool, per-token max of rows[1..] -> shared 2nd/3rd pool
    void a4_build_pool(const std::vector<const float *> & rows, a4_seq_state & st) {
        GGML_ASSERT(!rows.empty() && (int32_t) rows.size() == a4_aux_rows);

        a4_top_k(rows[0], a4_pool_size, st.pool_first);

        if (rows.size() == 1) {
            st.pool_shared = st.pool_first;
        } else {
            GGML_ASSERT((int32_t) a4_merged_buf.size() == a4_n_vocab);
            std::copy(rows[1], rows[1] + a4_n_vocab, a4_merged_buf.begin());
            for (size_t r = 2; r < rows.size(); ++r) {
                for (int32_t i = 0; i < a4_n_vocab; ++i) {
                    a4_merged_buf[i] = std::max(a4_merged_buf[i], rows[r][i]);
                }
            }
            a4_top_k(a4_merged_buf.data(), a4_pool_size, st.pool_shared);
        }

        st.have_pool = true;
    }

    // refresh the pool (if a source is available) and decide the draft head mode of this cycle
    void a4_prepare(llama_seq_id seq_id, llama_token id_last, llama_context * ctx_dft, bool & pool_mode) {
        auto & st = a4[seq_id];
        int64_t t_pool_us = 0;
        a4_last_pool_us = 0;

        // "fully accepted" = the target accepted every token we proposed last cycle. The proposal
        // count can be < proposal_k when the caller truncated the draft (context/budget limit).
        // A real aux pool is only valid after the previous verify actually accepted every one of
        // the proposal_k rows. A caller-truncated "full" (last_n_draft < proposal_k) or a partial
        // acceptance is not row-aligned with the lookahead rows.
        const bool a4_pool_aligned   = a4_head_k == a4_proposal_k;
        const bool fully_accepted_last = st.last_accepted >= a4_proposal_k &&
            st.last_n_draft >= a4_proposal_k;

        // Decide FIRST whether this cycle can use a pool, and only then pay for building it.
        // Previously the aux-logits fetch + two full-vocab top-k ran unconditionally, i.e. a full
        // cycle (rejection or forced-full) wasted ~3 MB of DMA and 2 x top-256 for a pool it never used.
        // task-22 experiment: LLAMA_A4_FORCE_POOL_CYCLE=K forces the pool graph on exactly one cycle
        // (A4STAT 1-based index). By default the forced cycle builds the REAL pool (aux-derived ids) so
        // the accept pattern stays comparable to the baseline; set LLAMA_A4_POOL_STATIC=1 to use fixed
        // ids instead (which makes every proposal garbage -> a_k=0 -> different chunking).
        // accepts a single cycle or a comma separated list, e.g. "41,42,43" (multi-point injection)
        const int64_t cycle_1based = a4_n_pool_cycles + a4_n_full_cycles + 1;
        const bool force_this = rt_cfg.a4_force_pool_cycles.count(cycle_1based) != 0;

        bool want_pool = false;
        switch (this->params.pool_mode) {
            case COMMON_SPECULATIVE_POOL_MODE_FULL: want_pool = false; break;
            case COMMON_SPECULATIVE_POOL_MODE_POOL:
            default:                                want_pool = fully_accepted_last && a4_pool_aligned; break;
        }

        if (a4_force_full_cycle) {
            want_pool = false; // one-shot guard request from the previous draft()
        }
        if (force_this) {
            want_pool = true; // request only: the protections below can still veto it
        }

        // Pool admission is decided here, after the force request. Two conditions are mandatory:
        //   * the backend is not HTP unless the experiment explicitly allows the divergent graph
        //   * the packed layout needs 2*head_k <= block_rows (a full-only shape can be smaller)
        // Force must not bypass either one; otherwise it can run the known-divergent graph or
        // trip the packing assertion in dflash.cpp.
        const bool pool_shape_ok = a4_head_k <= a4_block_rows/2;
        const bool pool_htp_ok   = !a4_htp || a4_allow_htp_pool();
        if (want_pool && (!a4_pool_aligned || !fully_accepted_last)) {
            if (force_this) {
                LOG_WRN("%s: A4FORCE skipped: pool needs head_k == proposal_k (%d/%d) and a fully "
                        "accepted previous verify (accepted=%d n_draft=%d proposal_k=%d) - staying "
                        "on the full-vocab head\n", __func__, a4_head_k, a4_proposal_k,
                        (int) st.last_accepted, (int) st.last_n_draft, a4_proposal_k);
            }
            want_pool = false;
        }
        if (want_pool && !pool_shape_ok) {
            if (force_this) {
                LOG_WRN("%s: A4FORCE skipped: pool layout needs 2*head_k <= block_rows "
                        "(block_rows=%d head_k=%d) - staying on the full-vocab head\n",
                        __func__, a4_block_rows, a4_head_k);
            }
            want_pool = false;
        }
        if (want_pool && !pool_htp_ok) {
            if (!a4_warned_htp_pool) {
                a4_warned_htp_pool = true;
                LOG_WRN("%s: G2-A4: HTP pool graph disabled (known divergence) - falling back to "
                        "the full-vocab head; set LLAMA_A4_ALLOW_HTP_POOL=1 for experiments\n", __func__);
            }
            if (force_this) {
                LOG_WRN("%s: A4FORCE skipped: HTP pool graph is not allowed without "
                        "LLAMA_A4_ALLOW_HTP_POOL=1 - staying on the full-vocab head\n", __func__);
            }
            want_pool = false;
        }
        if (force_this && want_pool) {
            LOG_INF("%s: A4FORCE: pool graph forced on cycle=%d committed=%" PRId64 " (one shot)\n",
                    __func__, (int) cycle_1based, a4_committed_tokens);
        }

        // real A4 arm: the pool comes from the target aux head logits of the previous verify
        if (want_pool && !st.have_pool && !a4_pool_src_draft) {
            const int64_t t0 = ggml_time_us();

            // T20: preferred path - the target graph already computed per-row top_k on the device
            const uint32_t kdev = llama_n_aux_top_k(params.ctx_tgt);
            const int32_t * ids  = kdev == (uint32_t) a4_pool_size ? llama_aux_top_k_ids (params.ctx_tgt, seq_id) : nullptr;
            const float   * vals = kdev == (uint32_t) a4_pool_size ? llama_aux_top_k_vals(params.ctx_tgt, seq_id) : nullptr;

            if (ids != nullptr && vals != nullptr) {
                a4_build_pool_from_topk(ids, vals, st);
                st.pool_from_target = true;
                t_pool_us = ggml_time_us() - t0;
                a4_last_pool_us = t_pool_us;
            } else {
            const float * aux_logits = llama_get_aux_logits(params.ctx_tgt, seq_id); // [aux_rows][n_vocab]
            if (aux_logits != nullptr) {
                std::vector<const float *> rows(a4_aux_rows);
                for (int32_t r = 0; r < a4_aux_rows; ++r) {
                    rows[r] = aux_logits + (size_t) r * a4_n_vocab;
                }
                a4_build_pool(rows, st);
                st.pool_from_target = true;
                t_pool_us = ggml_time_us() - t0;
                a4_last_pool_us = t_pool_us;
            } else {
                if (st.last_accepted >= 0 && !a4_warned_aux_logits) {
                    a4_warned_aux_logits = true;
                    LOG_WRN("%s: G2-A4: target aux logits unavailable (neither the top-k channel nor "
                            "llama_get_aux_logits) -> staying on the full-vocab draft head\n", __func__);
                }
            }
            }
        }

        // task-22 experiment: decouple the pool CONTENT from the pool GRAPH.
        // K512/K256/K32 produce bit-identical diverging output on the phone, i.e. the proposals do not
        // matter but "a pool cycle happened" does. Static ids answer: is it the aux->pool data path,
        // or merely the presence of the pool graph in the draft decode?
        if (want_pool && rt_cfg.a4_pool_static) {
            for (int32_t i = 0; i < a4_pool_size; ++i) {
                st.pool_first [i] = (llama_token) ((i*7919 +   11) % a4_n_vocab);
                st.pool_shared[i] = (llama_token) ((i*7919 + 4099) % a4_n_vocab);
            }
            st.have_pool = true;
        }

        pool_mode = want_pool && st.have_pool;

        // hand the pool to the draft graph (process-level slot: prototype, --parallel 1)
        llama_dflash_a4_set_pool(ctx_dft, seq_id,
                st.pool_first.data(), st.pool_shared.data(), a4_pool_size,
                (int32_t) id_last, pool_mode);

        if (pool_mode) {
            a4_n_pool_cycles++;
            if (st.pool_from_target) {
                a4_n_pool_target++;
            }
            // consumed: a fresh cycle has to rebuild it (the target aux path rebuilds it above)
            st.have_pool = false;
        } else {
            a4_n_full_cycles++;
        }

        const int64_t n_cycles = a4_n_pool_cycles + a4_n_full_cycles;
        if (n_cycles % 8 == 0) {
            LOG_INF("%s: G2-A4 cycles=%" PRId64 " pool=%" PRId64 " (from_target=%" PRId64 ") full=%" PRId64 "\n",
                    __func__, n_cycles, a4_n_pool_cycles, a4_n_pool_target, a4_n_full_cycles);
        }
    }

    // task-22: hash of the TARGET sequence state (attention KV + recurrent/GDN snapshots) once per
    // cycle, so two arms can be compared AT THE SAME COMMITTED OFFSET. If the hashes differ, the
    // target state really diverged (and the first differing offset localises the cycle); if they are
    // equal while the logits differ, the divergence is in the weights/buffers instead.
    //   LLAMA_A4_STATE_HASH=1  ->  A4STATE cycle=.. committed=.. bytes=.. hash=..
    bool a4_state_hash_on() const {
        return rt_cfg.a4_state_hash;
    }

    void a4_state_hash(llama_seq_id seq_id, int64_t cycle, int64_t committed) {
        const size_t sz = llama_state_seq_get_size(params.ctx_tgt, seq_id);
        if (sz == 0) {
            LOG_INF("A4STATE seq=%d cycle=%" PRId64 " committed=%" PRId64 " bytes=0\n",
                    (int) seq_id, cycle, committed);
            return;
        }
        a4_state_buf.resize(sz);
        const size_t got = llama_state_seq_get_data(params.ctx_tgt, a4_state_buf.data(), sz, seq_id);
        uint64_t h = 1469598103934665603ull; // FNV-1a
        for (size_t i = 0; i < got; ++i) {
            h ^= (uint8_t) a4_state_buf[i];
            h *= 1099511628211ull;
        }
        LOG_INF("A4STATE seq=%d cycle=%" PRId64 " committed=%" PRId64 " bytes=%zu hash=%016" PRIx64 "\n",
                (int) seq_id, cycle, committed, got, h);
    }

    std::vector<uint8_t> a4_state_buf;
    int64_t a4_committed_tokens = 0; // committed tokens seen through accept() (A4STATE alignment)

    // Record the output rows of a successful target verify batch. Only a batch that follows a
    // draft() (a4_pend_ndraft[0] >= 0) is a verify; prompt/prefill batches must not become the
    // margin/anchor source. Rows without a logits flag are deliberately excluded.
    void a4_record_verify_batch(const llama_batch & b) {
        a4_have_verify = false;
        a4_verify_rows.clear();
        if (!a4_armed || n_seq != 1 || a4_pend_verified.empty() || a4_pend_verified[0] <= 0) {
            return;
        }
        if (b.n_tokens <= 0 || b.n_tokens > a4_proposal_k + 1 || b.logits == nullptr) {
            return;
        }
        for (int32_t i = 0; i < b.n_tokens; ++i) {
            if (b.logits[i]) {
                a4_verify_rows.push_back(i);
            }
        }
        a4_have_verify = !a4_verify_rows.empty();
    }

    // Only rows recorded from the last successful target verify are safe to query: in a Debug
    // build llama_get_logits_ith() aborts on an index that did not request logits.
    const float * a4_verify_logits(int32_t df_arg) const {
        if (!a4_have_verify || df_arg < 0 || df_arg >= (int32_t) a4_verify_rows.size()) {
            return nullptr;
        }
        return llama_get_logits_ith(params.ctx_tgt, a4_verify_rows[df_arg]);
    }

    // H1/H2 diagnostic (task-22): dump the target's verify-row margins of the LAST decode.
    // Rationale: with the merged (verify+aux) head the verify rows are computed by a different M
    // matmul than the baseline (M=7 vs M=4), which can flip an argmax on a near tie. If the A4 / A4-off
    // arms produce different committed tokens, this dump shows whether the ids differ (H1: row
    // mapping) or only the margins are tiny (H2: numeric near tie).
    //   LLAMA_SPEC_MARGIN_DBG=1  -> one line per cycle, one entry per verify row
    void a4_margin_dbg(llama_seq_id seq_id) {
        const int n_vocab = a4_n_vocab;
        std::string line;
        char buf[160];
        for (size_t k = 0; k < a4_verify_rows.size(); ++k) {
            const int32_t row_idx = a4_verify_rows[k];
            const float * lg = a4_verify_logits((int32_t) k);
            if (lg == nullptr) {
                line += " row" + std::to_string(row_idx) + "=null";
                continue;
            }
            int32_t b1 = 0, b2 = -1;
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (lg[v] > lg[b1]) { b2 = b1; b1 = v; }
                else if (b2 < 0 || lg[v] > lg[b2]) { b2 = v; }
            }
            snprintf(buf, sizeof(buf), " row%d=%d(%.6f)/%d(%.6f)/gap=%.2e",
                    (int) row_idx, b1, lg[b1], b2, b2 < 0 ? 0.0f : lg[b2],
                    b2 < 0 ? 0.0f : (double) (lg[b1] - lg[b2]));
            line += buf;
        }
        LOG_INF("SPECMARGIN seq=%d rows=%zu %s\n", (int) seq_id, a4_verify_rows.size(), line.c_str());
    }


    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // Consume the one-shot guard request at the start of the draft it applies to. The guard
        // below may set a new pending request for the *next* cycle; it must not leak further.
        a4_force_full_cycle = a4_guard_force_full;
        a4_guard_force_full = false;

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        draft_i_block_beg .assign(n_seq, -1);
        draft_n_block     .assign(n_seq,  0);
        // G2-A4: block index inside the single ubatch + draft head mode of this cycle
        draft_a4_block_idx.assign(n_seq, -1);
        draft_a4_pool_mode.assign(n_seq,  0);
        auto & i_block_beg  = draft_i_block_beg;
        auto & n_block      = draft_n_block;
        auto & a4_block_idx = draft_a4_block_idx;
        auto & a4_pool_mode = draft_a4_pool_mode;
        int32_t n_blocks_added = 0;

        // A4TIME: the time between the end of the previous draft() and now is everything the caller
        // does in between: the target verify decode + host sampling + batch build. The impl does not
        // own the target decode call, so this gap is the closest host-side "target_us".

        if (a4_armed) {
            if (rt_cfg.spec_margin_dbg && a4_have_verify) {
                a4_margin_dbg(0);
            }
            if (rt_cfg.a4_state_hash) {
                a4_state_hash(0, a4_n_pool_cycles + a4_n_full_cycles, a4_committed_tokens);
            }
        }
        // roadmap (2): margin guard. The verify logits of the last target decode are already on the host,
        // so top1/top2 can be scanned here. min gap < tau  =>  emit no proposals (1-row commit) and
        // force the next cycle to full.
        a4_guard_unsafe = false;
        // LLAMA_A4_GUARD_LOG=1 is a pure probe: log the per-cycle min gap WITHOUT changing behaviour
        // (that gives the gap distribution and the gap at the exact cycle where an unguarded run
        // diverges -> that is what determines the required tau).
        if (a4_armed && (a4_guard_tau() > 0.0f || a4_guard_log()) && a4_have_verify) {
            const int n_vocab = a4_n_vocab;
            float gap_min = std::numeric_limits<float>::infinity();
            int32_t row_min = -1;
            for (size_t k = 0; k < a4_verify_rows.size(); ++k) {
                const int32_t row_idx = a4_verify_rows[k];
                const float * lg = a4_verify_logits((int32_t) k);
                if (lg == nullptr) {
                    continue;
                }
                int32_t b1 = 0, b2 = -1;
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (lg[v] > lg[b1]) { b2 = b1; b1 = v; }
                    else if (b2 < 0 || lg[v] > lg[b2]) { b2 = v; }
                }
                const float gap = b2 < 0 ? std::numeric_limits<float>::infinity() : lg[b1] - lg[b2];
                if (gap < gap_min) {
                    gap_min = gap;
                    row_min = row_idx;
                }
            }
            if (a4_guard_log()) {
                LOG_INF("%s: A4GAP cycle=%" PRId64 " committed=%" PRId64 " row=%d min_gap=%.6e tau=%.3f\n",
                        __func__, a4_n_pool_cycles + a4_n_full_cycles + 1, a4_committed_tokens,
                        (int) row_min, (double) gap_min, (double) a4_guard_tau());
            }
            if (a4_guard_tau() > 0.0f && gap_min < a4_guard_tau()) {
                a4_guard_unsafe     = true;
                a4_guard_force_full = true;
                LOG_INF("%s: A4GUARD: min gap %.3e < tau %.3f -> no proposals this cycle, full next\n",
                        __func__, (double) gap_min, (double) a4_guard_tau());
            }
        }

        const int64_t t_enter_us = a4_timing ? ggml_time_us() : 0;
        const int64_t t_target_us = (a4_timing && a4_last_draft_end_us > 0 && t_enter_us > a4_last_draft_end_us)
            ? (t_enter_us - a4_last_draft_end_us) : 0;

        // G2-A4 pre-flight: the batch is allocated with the draft context's n_batch, and the A4
        // block must also land in one ubatch. Check BOTH capacities before common_batch_add()
        // writes the block, otherwise a block larger than the batch overruns the arrays and the
        // later post-fill check is too late.
        if (a4_armed) {
            int32_t n_block_tokens_total = 0;
            for (const auto & dp : dparams) {
                if (dp.drafting) {
                    n_block_tokens_total += a4_block_rows;
                }
            }
            const int32_t n_batch_dft  = (int32_t) llama_n_batch(ctx_dft);
            const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
            if (n_block_tokens_total > n_batch_dft || n_block_tokens_total > n_ubatch_dft) {
                LOG_WRN("%s: G2-A4 needs the whole %d-row block in the batch (n_batch=%d) and in one "
                        "ubatch (n_ubatch=%d) -- skipping the draft\n",
                        __func__, n_block_tokens_total, n_batch_dft, n_ubatch_dft);
                for (auto & dp : dparams) {
                    if (dp.drafting) {
                        dp.result->clear();
                    }
                }
                return;
            }
        }

        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            ngram_last_step[seq_id] = 0;
            if (dp.ddtree_result != nullptr) {
                dp.ddtree_result->clear();
            }
            if (!dp.drafting) {
                io_step_active[seq_id]      = 0;
                io_zero_step_active[seq_id] = 0;
                io_step_pruned_prob[seq_id] = -1.0f;
                continue;
            }

            int32_t n = (int32_t) dp.n_past;
            {
                // Multimodal M-RoPE token count can exceed the target's logical max position
                // (pos_next < token_count). Always follow the accepted target position when
                // it diverges below dp.n_past (or whenever dspark_target_positions is active).
                const llama_pos last = llama_memory_seq_pos_max(llama_get_memory(params.ctx_tgt), seq_id);
                if (last >= 0 && (last + 1 < n || (is_dspark && rt_cfg.dspark_target_positions))) {
                    n = last + 1;
                    if (n != dp.n_past) {
                        LOG_DBG("%s: target draft position seq=%d pos=%d token_count=%d\n",
                                is_dspark ? "DSpark" : "DFlash", seq_id, n, (int) dp.n_past);
                    }
                }
            }

            llama_moe_io_telemetry io_snap{};
            const bool have_io_telem = io_adapt_cfg.enabled &&
                    llama_moe_get_io_telemetry(params.ctx_tgt, &io_snap);
            const bool use_io_adapt = have_io_telem && n_seq == 1;

            // Settle any pending k=0 (nospec) baseline observation BEFORE N-gram pre-match runs,
            // so a subsequent N-gram hit neither drops the completed k=0 sample nor leaks
            // io_zero_step_active across a multi-row N-gram verify into the following step.
            if (use_io_adapt) {
                if (io_zero_step_active[seq_id]) {
                    io_zero_step_active[seq_id] = 0;
                    const int64_t settle_us = ggml_time_us();
                    const float z_ms = (settle_us > io_step_start_us[seq_id])
                            ? (float) (settle_us - io_step_start_us[seq_id]) / 1000.0f
                            : 0.0f;
                    const int64_t d_uniq = std::max<int64_t>(0, io_snap.total_unique - io_step_snap[seq_id].total_unique);
                    if (z_ms >= 2.0f && z_ms <= 5000.0f && d_uniq >= 8) {
                        common_speculative_io_adaptive_observation zobs{};
                        zobs.k_verified      = 0;
                        zobs.n_accepted      = 0;
                        zobs.step_ms         = z_ms;
                        zobs.d_unique        = d_uniq;
                        zobs.d_miss          = std::max<int64_t>(0, io_snap.total_miss - io_step_snap[seq_id].total_miss);
                        zobs.d_io_ms         = (io_snap.total_wait_ns > io_step_snap[seq_id].total_wait_ns)
                                ? (float) (io_snap.total_wait_ns - io_step_snap[seq_id].total_wait_ns) / 1e6f
                                : 0.0f;
                        zobs.window_width    = io_snap.window_width;
                        zobs.window_max_rows = io_snap.window_max_rows;
                        zobs.draft_ms        = 0.0f;
                        zobs.n_kv            = io_step_n_kv[seq_id];
                        io_adapt_state[seq_id].observe(io_adapt_cfg, zobs, io_step_caller_cap[seq_id]);
                    }
                }
            } else {
                io_step_active[seq_id]      = 0;
                io_zero_step_active[seq_id] = 0;
            }

            // Feature #2: Zero-cost prompt N-gram pre-matcher runs BEFORE DFlash2/DSpark draft
            // trunk (and still runs as a zero-cost fallback when io_adapt contracts neural draft
            // to k=0). Respects MoE window_max_rows safety cap and long-context precision gating,
            // and keeps io_adapt EMAs / k=0 tracking 100% isolated from 0 ms N-gram hits.
            if (ngram_cfg.enabled && !a4_armed && !ctx_guard_suspended[seq_id] && dp.prompt != nullptr) {
                const int32_t raw_cap = dp.n_max > 0 ? std::min(dp.n_max, params.n_max) : params.n_max;
                int32_t ngram_cap = raw_cap;
                common_speculative_ngram_context ng_ctx{};
                ng_ctx.n_kv = std::max<int32_t>(
                        std::max<int32_t>(0, n),
                        static_cast<int32_t>(dp.prompt->size()));
                if (use_io_adapt) {
                    const int32_t k_win_cap = common_speculative_io_adaptive_state::compute_win_cap(
                            io_adapt_cfg, raw_cap, io_snap.window_width, io_snap.window_max_rows);
                    ngram_cap = k_win_cap;
                    const auto & io_st = io_adapt_state[seq_id];
                    ng_ctx.compute_inflated = io_st.compute_inflation_detected(io_adapt_cfg, k_win_cap) ||
                            (io_adapt_cfg.zero_bypass_min_n_kv > 0 && ng_ctx.n_kv >= io_adapt_cfg.zero_bypass_min_n_kv);
                    ng_ctx.neural_bypassed_k0 = (io_st.k_cur == 0) &&
                            (io_st.effective_min_draft(io_adapt_cfg, k_win_cap) == 0);
                    ng_ctx.verify_row_cost_frac = io_st.estimate_total_verify_row_cost_frac(io_adapt_cfg, ng_ctx.n_kv);
                    if (io_st.stats.n_updates >= 2 && io_st.k_cur > 0) {
                        ng_ctx.neural_p_geo = io_st.p_geo();
                        ng_ctx.neural_k_cur = std::min(io_st.k_cur, k_win_cap);
                        float fit_v0 = 0.0f;
                        float fit_slope = 0.0f;
                        const float v0_ms = (io_st.fit_verify_linear_model(io_adapt_cfg, fit_v0, fit_slope) && fit_v0 >= 5.0f)
                                ? fit_v0
                                : std::max(5.0f, io_st.t_base_ema);
                        const float io_1_ms = (io_st.has_io_sample && io_st.miss1_ema > 0.1f)
                                ? (io_st.miss1_ema * std::clamp(io_st.t_miss_ema, 0.05f, 8.0f))
                                : 0.0f;
                        const float base_tot_ms = std::max(5.0f, v0_ms + io_1_ms);
                        ng_ctx.neural_draft_frac = (io_st.t_draft_cnt > 0 && io_st.t_draft_ms_ema > 0.0f)
                                ? std::clamp(io_st.t_draft_ms_ema / base_tot_ms, 0.0f, 0.50f)
                                : io_adapt_cfg.draft_overhead_frac;
                    }
                }
                if (ngram_cap > 0 &&
                    ngram_state[seq_id].try_draft(ngram_cfg, *dp.prompt, dp.id_last, ngram_cap, *dp.result, ng_ctx)) {
                    ngram_last_step[seq_id]     = 1;
                    io_step_active[seq_id]      = 0;
                    io_zero_step_active[seq_id] = 0;
                    io_step_k_planned[seq_id]   = 0;
                    io_step_pruned_prob[seq_id] = -1.0f;
                    io_last_verified[seq_id]    = 0;
                    io_step_draft_ms[seq_id]    = 0.0f;
                    continue;
                }
            }

            // When the principled MoE I/O-aware controller owns n_max (single-seq), it is the
            // sole authoritative owner of plan.n_max and receives the caller's unshrunk cap
            // directly, while preserving adapt_cfg's p_min/p_min_ext confidence policy.
            // Multi-sequence batches and non-MoE models retain legacy adapt_state length control.
            common_speculative_step_plan plan{};
            if (use_io_adapt) {
                const int64_t now_us = ggml_time_us();
                int32_t caller_cap = 0;
                plan = common_speculative_plan_step_io_adaptive(
                        adapt_cfg, io_adapt_cfg, io_adapt_state[seq_id],
                        dp.n_max, dp.p_min,
                        io_snap.window_width, io_snap.window_max_rows,
                        &caller_cap);
                io_step_start_us[seq_id]    = now_us;
                io_step_snap[seq_id]        = io_snap;
                io_step_caller_cap[seq_id]  = caller_cap;
                io_step_k_planned[seq_id]   = plan.n_max;
                io_step_pruned_prob[seq_id] = -1.0f;
                io_last_verified[seq_id]    = 0;
                io_step_draft_ms[seq_id]    = 0.0f;
                io_step_n_kv[seq_id]        = std::max<int32_t>(0, n);
                io_step_active[seq_id]      = 1;
                if (plan.n_max <= 0) {
                    io_step_active[seq_id]      = 0;
                    io_zero_step_active[seq_id] = 1;
                    dp.result->clear();
                    continue;
                }
            } else {
                plan = adapt_state[seq_id].plan_step(
                        adapt_cfg, dp.n_max, dp.p_min,
                        dp.eff_window_slots, dp.window_pressure_shrunk);
                io_step_active[seq_id]      = 0;
                io_zero_step_active[seq_id] = 0;
                io_step_k_planned[seq_id]   = plan.n_max;
                io_step_pruned_prob[seq_id] = -1.0f;
                io_last_verified[seq_id]    = 0;
            }
            // For multi-sequence batches, keep the draft block size uniform across sequences so
            // DFlash2/DSpark block-reshape invariants hold; per-sequence truncation still applies.
            const int32_t n_draft = (n_seq == 1) ? plan.n_max : params.n_max;

            // G2-A4: the block is [anchor, MASK x (block_rows-1)]; only the first proposal_k
            // rows are read back as candidates, the trailing rows are lookahead rows.
            const int32_t n_block_tokens = a4_armed ? a4_block_rows : n_draft + (is_dspark ? 0 : 1);
            // Check suspension / safe context BEFORE mutating sampler or A4 pool/decode state.
            if (ctx_guard_suspended[seq_id] || n + n_block_tokens > safe_ctx) {
                if (!ctx_guard_suspended[seq_id]) {
                    LOG_WRN("[spec] %s seq %d pos %d (+%d) exceeds draft safe context (%d); "
                            "suspending draft and falling back to lossless target decoding\n",
                            is_dspark ? "draft-dspark" : "draft-dflash",
                            (int) seq_id, (int) n, n_block_tokens, safe_ctx);
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
                io_step_active[seq_id]      = 0;
                io_zero_step_active[seq_id] = 0;
                io_step_k_planned[seq_id]   = 0;
                io_step_pruned_prob[seq_id] = -1.0f;
                io_last_verified[seq_id]    = 0;
                dp.result->clear();
                continue;
            }

            if (!selector_top_k) {
                common_sampler_reset(smpls[seq_id].get());
            }
            adapt_plan[seq_id] = plan;

            // G2-A4: pick the draft head mode + refresh the candidate pool of this cycle
            if (a4_armed) {
                bool pool_mode = false;
                a4_prepare(seq_id, dp.id_last, ctx_dft, pool_mode);
                a4_pool_mode[seq_id] = pool_mode ? 1 : 0;
            }

            if (a4_state_hash_on()) {
                LOG_INF("A4CYCLE seq=%d committed=%" PRId64 " n_past=%d anchor=%d n_draft_max=%d\n",
                        (int) seq_id, a4_committed_tokens, (int) dp.n_past, (int) dp.id_last, (int) dp.n_max);
            }
            int32_t fused_inj_n = 0;
            const float * fused_inj_feat = nullptr;
            if (pending_inject[seq_id].n_inj > 0) {
                auto & pend = pending_inject[seq_id];
                if (n_seq == 1 && !a4_armed &&
                    pend.n_inj + n_block_tokens <= (int32_t) llama_n_ubatch(ctx_dft)) {
                    for (int32_t j = 0; j < pend.n_inj; ++j) {
                        common_batch_add(batch, 0, pend.pos[(size_t) j], { seq_id }, false);
                    }
                    fused_inj_n    = pend.n_inj;
                    fused_inj_feat = pend.features.data();
                    pend.n_inj     = 0;
                } else {
                    // Fallback: flush pending inject via standalone fused_inject decode
                    llama_batch flush_b = batch_inject;
                    flush_b.n_tokens    = pend.n_inj;
                    flush_b.embd        = pend.features.data();
                    for (int32_t j = 0; j < pend.n_inj; ++j) {
                        flush_b.pos[j]       = pend.pos[(size_t) j];
                        flush_b.n_seq_id[j]  = 1;
                        flush_b.seq_id[j][0] = seq_id;
                        flush_b.logits[j]    = false;
                    }
                    llama_dflash_set_fused_inject(ctx_dft, true);
                    (void) llama_decode(ctx_dft, flush_b);
                    llama_dflash_set_fused_inject(ctx_dft, false);
                    pend.n_inj = 0;
                }
            }
            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;
            a4_block_idx[seq_id] = n_blocks_added++;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                // G2-A4: the draft head only produces head_k logits rows (the lookahead rows never go
                // through it), so only those rows may request outputs - n_outputs drives the logits
                // copy in llama_context::decode(), which must not exceed the tensor size.
                const bool want_logits = !selector_top_k && (!a4_armed || i < a4_head_k);
                common_batch_add(batch, i == 0 ? dp.id_last : mask_token_id, n + i, { seq_id }, want_logits);
            }
            if (fused_inj_n > 0) {
                llama_dflash_set_fused_inject_denoise(ctx_dft, fused_inj_feat, fused_inj_n);
            }
        }

        if (batch.n_tokens == 0) {
            llama_dflash_set_fused_inject_denoise(ctx_dft, nullptr, 0);
            return;
        }

        // decode all sequence's noise block in a single batch
        // note: trunk (7 rows) + pool/full head + chain all live in this one decode - a per-op split
        //       needs cparams.cb_eval (a context-creation parameter, not reachable from common/).
        //       T17's 4-arm zero-code decomposition provides the trunk/head/chain split; A4TIME gives
        //       the surrounding host stages.
        // note: there is deliberately no process-global backend knob here (the old
        //       LLAMA_A4_POOL_NOFUSE wrote the non-atomic ggml-hexagon opt_opfusion global, which
        //       could race with other contexts building/reading it).

        const int64_t t_draft_io0 = io_adapt_cfg.enabled ? ggml_time_us() : 0;
        const int64_t t_draft0 = a4_timing ? ggml_time_us() : 0;
        int ret = llama_decode(ctx_dft, batch);
        llama_dflash_set_fused_inject_denoise(ctx_dft, nullptr, 0);
        if (a4_armed) {
            // consume the per-decode A4 marker even when the decode failed, so a later ordinary
            // decode on this context cannot inherit the A4 graph shape
            llama_dflash_a4_clear_decode(ctx_dft);
        }

        const int64_t t_draft_us = a4_timing ? ggml_time_us() - t_draft0 : 0;
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d; suspending draft and falling back to lossless target decoding\n", __func__, ret);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    ctx_guard_suspended[seq_id] = true;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    dparams[seq_id].result->clear();
                }
            }
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            common_speculative_adaptive_len_config step_adapt_len_cfg = adapt_len_cfg;
            const float step_obs_p_geo = (io_adapt_state[seq_id].acc_samples >= 3u)
                    ? io_adapt_state[seq_id].p_geo()
                    : -1.0f;
            if (step_adapt_len_cfg.enabled &&
                std::isfinite(step_adapt_len_cfg.bypass_p_geo) && step_adapt_len_cfg.bypass_p_geo > 0.0f &&
                std::isfinite(step_obs_p_geo) && step_obs_p_geo >= step_adapt_len_cfg.bypass_p_geo) {
                step_adapt_len_cfg.enabled = false;
            }
            if (step_adapt_len_cfg.enabled && step_adapt_len_cfg.couple_outer_row_cost &&
                !step_adapt_len_cfg.row_cost_explicit && io_step_active[seq_id]) {
                step_adapt_len_cfg.row_cost_ratio = common_speculative_coupled_row_cost_ratio(
                        step_adapt_len_cfg.row_cost_ratio, step_adapt_len_cfg.row_cost_explicit,
                        io_adapt_cfg, io_adapt_state[seq_id], io_step_n_kv[seq_id]);
            }

            if (a4_armed) {
                // -----------------------------------------------------------
                // G2-A4: publish the lookahead hidden rows to the target aux head and
                // read back the proposals.
                //
                // The draft graph publishes, per block, through the masked pre-norm channel:
                //   slot 0 .. aux_rows-1              -> post-final-norm hidden of block rows
                //                                        head_k+1 .. block_rows-1
                //   slot head_k .. head_k+aux_rows-1  -> z[0..pool_size) padded to n_embd (pool arm)
                // and the proposals are either argmax(z) mapped through the pool ids (pool arm)
                // or the sampled chained logits of block rows 0..proposal_k-1 (full arm).
                // -----------------------------------------------------------
                auto & st = a4[seq_id];

                const int32_t b    = a4_block_idx[seq_id];
                const size_t  row0 = (size_t) b * a4_block_rows; // prototype: one block per ubatch

                const float * chan = llama_get_embeddings_pre_norm(ctx_dft);
                if (chan == nullptr || !llama_pre_norm_valid(ctx_dft)) {
                    // A non-NONE pooling mode (or a graph that did not emit t_h_pre_norm) skips the
                    // readback; the buffer address alone cannot prove this cycle wrote fresh rows.
                    LOG_WRN("%s: A4 pre-norm channel was not written this decode (pooling=%d) - "
                            "dropping this cycle instead of uploading stale/zero aux hidden\n",
                            __func__, (int) llama_pooling_type(ctx_dft));
                    result.clear();
                    continue;
                }

                // aux hidden = block rows head_k+1 .. block_rows-1, packed at slot 0..aux_rows-1
                std::memcpy(st.aux_hidden.data(),
                        chan + row0 * n_embd_dec,
                        (size_t) a4_aux_rows * n_embd_dec * sizeof(float));

                // hand them to the target context (T10)
                const int64_t t_aux0 = a4_timing ? ggml_time_us() : 0;
                llama_set_aux_hidden(params.ctx_tgt, seq_id, st.aux_hidden.data());
                const int64_t t_aux_us = a4_timing ? ggml_time_us() - t_aux0 : 0;

                int64_t t_full_us = 0;
                if (a4_pool_mode[seq_id] != 0) {
                    // pool arm: candidate i = pool_i[argmax(z_i)], z published at slot head_k+i
                    // (the graph already ran the chain over the pool, so the argmax here matches it)
                    for (int32_t i = 0; i < a4_proposal_k; ++i) {
                        const float * z = chan + (row0 + a4_head_k + i) * n_embd_dec;
                        const std::vector<int32_t> & pool = i == 0 ? st.pool_first : st.pool_shared;

                        int32_t best = 0;
                        for (int32_t j = 1; j < a4_pool_size; ++j) {
                            // ggml_argmax keeps the first maximum. The graph uses that same pool
                            // index to gather the next W1 row, so the host must not re-tie-break
                            // by vocab id here; otherwise the emitted token and the Markov
                            // condition can diverge.
                            if (z[j] > z[best]) {
                                best = j;
                            }
                        }
                        result.push_back((llama_token) pool[best]);
                    }
                    if (rt_cfg.spec_margin_dbg) {
                        // log exactly the candidates produced by this cycle; proposal_k can be
                        // smaller than 3 (e.g. --spec-proposal-k 1), so indexing the last
                        // three entries would underflow the result vector.
                        std::string cands;
                        for (int32_t i = 0; i < a4_proposal_k; ++i) {
                            if (i > 0) {
                                cands += ' ';
                            }
                            cands += std::to_string((int) result[result.size() - a4_proposal_k + i]);
                        }
                        LOG_INF("A4POOL seq=%d n=%d cands=[%s]\n", (int) seq_id,
                                (int) result.size(), cands.c_str());
                    }
                } else {
                    const int64_t t_full0 = a4_timing ? ggml_time_us() : 0;
                    // full arm: read the chained logits of the proposal rows only
                    for (int32_t i = 0; i < a4_proposal_k; ++i) {
                        common_sampler_sample(smpl, ctx_dft, beg + i, true);

                        const auto * cur_p = common_sampler_get_candidates(smpl, true);
                        const llama_token id = cur_p->data[0].id;

                        common_sampler_accept(smpl, id, true);
                        result.push_back(id);
                    }

                    // note: the former DEV ONLY draft-logits pool source is gone - the A4 full head
                    // only produces head_k logits rows, so the lookahead rows are only reachable
                    // through the target aux head
                    t_full_us = a4_timing ? ggml_time_us() - t_full0 : 0;
                }

                // task-22 grouping control: LLAMA_A4_FORCE_REJECT_CYCLE=N keeps the pool graph and the
                // REAL pool ids, but replaces the proposals with deliberately wrong tokens so the caller
                // rejects all of them (a_k=0, one token committed). Isolates "all-reject grouping" from
                // "pool graph execution" (the latter is clean per the B43r control).
                // a4_prepare() already counted THIS cycle, so the current index is `counters` (no +1).
                // (the FORCE knob matches before that increment, where +1 is correct -> hence the two
                //  different expressions; always cross-check with the A4CYCLE committed value.)
                const int64_t cyc_now = a4_n_pool_cycles + a4_n_full_cycles;

                // roadmap (1a)/(2): drop all proposals for this cycle -> the caller decodes a single row
                if (a4_armed && !result.empty()) {
                    // note: require that the previous cycle actually PROPOSED something - otherwise a
                    // 0-proposal cycle (n_draft == 0) would look like "all rejected" and the resync
                    // would stick forever, turning the whole run into non-speculative decoding.
                    const bool resync = a4_resync_after_reject() &&
                        a4[seq_id].last_n_draft > 0 && a4[seq_id].last_accepted == 0 &&
                        cyc_now != a4_last_nospec_cycle + 1; // never two resync cycles in a row
                    if (resync || a4_guard_unsafe) {
                        LOG_INF("%s: A4NOSPEC: cycle=%" PRId64 " (%s) -> 0 proposals (last_accepted=%d)\n",
                                __func__, cyc_now, resync ? "resync after reject" : "margin guard",
                                (int) a4[seq_id].last_accepted);
                        result.clear();
                        // the target will decode only the committed row; do not leave this
                        // cycle's aux upload pending for that non-verify decode
                        llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
                        a4_last_nospec_cycle = cyc_now;
                    }
                }
                if (a4_armed && rt_cfg.a4_force_reject_cycles.count(cyc_now) != 0 && !result.empty()) {
                    for (size_t i = 0; i < result.size(); ++i) {
                        // ids 7,8,9,... : valid tokens, effectively never the target argmax here
                        result[i] = (llama_token) (7 + (int) (i % 8));
                    }
                    LOG_INF("%s: A4REJECT: proposals overridden on cycle=%d committed=%" PRId64 " (forcing a_k=0)\n",
                            __func__, (int) cyc_now, a4_committed_tokens);
                }

                if (a4_timing) {
                    // A4TIME: host/backend stages of one cycle (us).
                    //   draft_us  = the whole draft decode (7-row trunk + pool/full head + chain)
                    //   target_us = caller gap since the previous draft() end, i.e. target verify
                    //               decode + host sampling + batch build (the impl does not call the
                    //               target decode itself, so this is the host-side proxy)
                    const bool pool_now = a4_pool_mode[seq_id] != 0;
                    if (pool_now) {
                        a4tm_n_pool++; a4tm_draft_pool += t_draft_us; a4tm_target_pool += t_target_us;
                        a4tm_aux_pool += t_aux_us; a4tm_pool_us_sum += a4_last_pool_us;
                    } else {
                        a4tm_n_full++; a4tm_draft_full += t_draft_us; a4tm_target_full += t_target_us;
                        a4tm_aux_full += t_aux_us; a4tm_full_us_sum += t_full_us;
                    }
                    const int64_t t_total = t_target_us + t_draft_us + t_aux_us + a4_last_pool_us + t_full_us;
                    LOG_INF("A4TIME seq=%d cycle=%" PRId64 " mode=%s target_us=%" PRId64 " draft_us=%" PRId64
                            " aux_us=%" PRId64 " pool_us=%" PRId64 " full_us=%" PRId64 " total_us=%" PRId64
                            " | mean_pool target=%" PRId64 " draft=%" PRId64 " aux=%" PRId64 " pool=%" PRId64
                            " | mean_full target=%" PRId64 " draft=%" PRId64 " aux=%" PRId64 " full=%" PRId64 "\n",
                            (int) seq_id, a4_n_pool_cycles + a4_n_full_cycles, pool_now ? "pool" : "full",
                            t_target_us, t_draft_us, t_aux_us, a4_last_pool_us, t_full_us, t_total,
                            a4tm_n_pool ? a4tm_target_pool/a4tm_n_pool : 0, a4tm_n_pool ? a4tm_draft_pool/a4tm_n_pool : 0,
                            a4tm_n_pool ? a4tm_aux_pool/a4tm_n_pool : 0, a4tm_n_pool ? a4tm_pool_us_sum/a4tm_n_pool : 0,
                            a4tm_n_full ? a4tm_target_full/a4tm_n_full : 0, a4tm_n_full ? a4tm_draft_full/a4tm_n_full : 0,
                            a4tm_n_full ? a4tm_aux_full/a4tm_n_full : 0, a4tm_n_full ? a4tm_full_us_sum/a4tm_n_full : 0);
                }

                // T13 instrumentation: remember this cycle's mode + proposal count; accept() adds a_k
                a4_pend_mode    [seq_id] = a4_pool_mode[seq_id] ? 1 : 0;
                a4_pend_ndraft  [seq_id] = (int32_t) result.size();
                a4_pend_verified[seq_id] = (int32_t) result.size();
                if (result.empty()) {
                    llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
                    a4_pend_ndraft[seq_id] = -1;
                    a4_pend_verified[seq_id] = -1;
                }
                st.last_n_draft = dp.n_max > 0 ? std::min((int32_t) result.size(), (int32_t) dp.n_max)
                                               : (int32_t) result.size();
                if (a4_timing) {
                    a4_last_draft_end_us = ggml_time_us();
                }
            } else if (selector_top_k) {
                const auto & plan = adapt_plan[seq_id];
                const float eff_p_min     = plan.p_min;
                const float eff_p_min_ext = plan.p_min_ext;
                const int32_t n_base_pos  = plan.n_base_pos;
                const int32_t max_emit    = std::min<int32_t>(std::max<int32_t>(0, n_block_tokens - 1), plan.n_max);

                if (ddtree_active && dp.ddtree_result != nullptr && max_emit >= 1) {
                    const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
                    int32_t row_cap = std::min<int32_t>({ ddtree_cfg.effective_max_rows(), 8, max_emit + 1 });
                    if (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt)) {
                        row_cap = std::min<int32_t>(row_cap, (int32_t) llama_n_rs_seq(params.ctx_tgt) + 1);
                    }
                    if (row_cap >= 2) {
                        common_speculative_ddtree_config step_cfg = ddtree_cfg;
                        step_cfg.max_rows  = row_cap;
                        step_cfg.max_depth = std::min<int32_t>(ddtree_cfg.effective_max_depth(), max_emit);

                        auto & tree = *dp.ddtree_result;
                        const float temp = step_cfg.effective_temp();
                        const int32_t top_k = step_cfg.effective_top_k();

                        std::vector<llama_token> step_toks((size_t) selector_top_k);
                        std::vector<float>       step_scores((size_t) selector_top_k);

                        // Prefer direct host selector (LLAMA_Q4_DFLASH_SEL_CPU=1) to avoid the 35-node
                        // HTP->CPU graph split; fall back to device lattice (t_h_pre_norm) when unavailable.
                        std::vector<llama_token> probe_toks((size_t) selector_top_k);
                        std::vector<float>       probe_scores((size_t) selector_top_k);
                        const int32_t n_probe = llama_dflash_selector_score_step(
                                ctx_dft, a4_block_idx[seq_id], /*step_pos=*/1, dp.id_last,
                                probe_toks.data(), probe_scores.data(), selector_top_k);

                        bool expanded = false;
                        if (n_probe >= 0) {
                            expanded = true;
                            tree.expand_conditional(dp.id_last, step_cfg,
                                [&](int32_t child_depth, llama_token parent_tok, int32_t,
                                    std::vector<common_speculative_ddtree_cand> & out) {
                                    if (child_depth <= 0 || child_depth > max_emit) {
                                        return;
                                    }
                                    if (child_depth == 1 && parent_tok == dp.id_last) {
                                        if (n_probe > 0) {
                                            common_speculative_ddtree_topk_from_subset(
                                                probe_toks.data(), probe_scores.data(), n_probe, temp, top_k, out);
                                        }
                                        return;
                                    }
                                    const int32_t nk = llama_dflash_selector_score_step(
                                            ctx_dft, a4_block_idx[seq_id], child_depth, parent_tok,
                                            step_toks.data(), step_scores.data(), selector_top_k);
                                    if (nk > 0) {
                                        common_speculative_ddtree_topk_from_subset(
                                            step_toks.data(), step_scores.data(), nk, temp, top_k, out);
                                    }
                                });
                        } else {
                            const float * lattice = llama_get_embeddings_pre_norm(ctx_dft);
                            if (lattice && llama_pre_norm_valid(ctx_dft)) {
                                expanded = true;
                                const int32_t lim = std::min<int32_t>(n_block_tokens, max_emit + 1);
                                tree.expand_conditional(dp.id_last, step_cfg,
                                    [&](int32_t child_depth, llama_token parent_tok, int32_t,
                                        std::vector<common_speculative_ddtree_cand> & out) {
                                        if (child_depth <= 0 || child_depth >= lim) {
                                            return;
                                        }
                                        int32_t pred_rank = 0;
                                        if (child_depth >= 2) {
                                            const float * prev_row = lattice + (size_t) (beg + child_depth - 1) * n_embd_dec;
                                            pred_rank = -1;
                                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                                if ((llama_token) prev_row[k] == parent_tok) {
                                                    pred_rank = k;
                                                    break;
                                                }
                                            }
                                            if (pred_rank < 0) {
                                                return;
                                            }
                                        }
                                        const float * row = lattice + (size_t) (beg + child_depth) * n_embd_dec;
                                        const float * scores = row + selector_top_k + (size_t) pred_rank * selector_top_k;
                                        for (int32_t k = 0; k < selector_top_k; ++k) {
                                            step_toks[(size_t) k] = (llama_token) row[k];
                                        }
                                        common_speculative_ddtree_topk_from_subset(
                                            step_toks.data(), scores, selector_top_k, temp, top_k, out);
                                    });
                            } else {
                                LOG_WRN("%s: DFlash2 DDTree got neither host selector nor valid lattice; skipping draft\n", __func__);
                                tree.clear();
                                continue;
                            }
                        }

                        if (expanded) {
                            ddtree_stats.n_calls++;
                            ddtree_stats.n_total_nodes  += (uint64_t) tree.size();
                            ddtree_stats.n_total_leaves += (uint64_t) tree.n_leaves();

                            if (tree.size() <= 1) {
                                tree.clear();
                                result.clear();
                            } else if (tree.n_leaves() == 1) {
                                // Zero-overhead pure-chain fast path: clear tree so server-context takes the
                                // existing linear q4_fused_verify path (tree_verify = false, 0.00 ms tree overhead).
                                ddtree_stats.n_chain_fastpath++;
                                result = tree.extract_primary_chain();
                                tree.clear();
                            } else {
                                // Genuine branching tree (n_leaves() > 1): expose tree in *dp.ddtree_result
                                // and populate *dp.result with draft tokens [1..m-1] for uniform bookkeeping.
                                ddtree_stats.n_tree_steps++;
                                result.clear();
                                result.reserve((size_t) tree.n_draft_nodes());
                                for (int32_t u = 1; u < tree.size(); ++u) {
                                    result.push_back(tree.nodes[(size_t) u].token);
                                }
                            }
                            continue;
                        }
                    }
                }

                const int32_t call_max_emit = step_adapt_len_cfg.enabled
                    ? std::min<int32_t>(max_emit, step_adapt_len_cfg.effective_max_draft(max_emit))
                    : max_emit;
                const int32_t call_n_base = step_adapt_len_cfg.enabled
                    ? step_adapt_len_cfg.effective_min_draft(call_max_emit)
                    : n_base_pos;
                const float call_p_min_ext = step_adapt_len_cfg.enabled
                    ? std::max(eff_p_min_ext, step_adapt_len_cfg.effective_selector_cutoff())
                    : eff_p_min_ext;
                llama_token chain_stack[64];
                std::vector<llama_token> chain_heap;
                llama_token * chain_ptr = chain_stack;
                if (call_max_emit > 64) {
                    chain_heap.resize((size_t) call_max_emit);
                    chain_ptr = chain_heap.data();
                }
                const int32_t n_chain = llama_dflash_selector_decode_chain_ex(
                        ctx_dft, a4_block_idx[seq_id], dp.id_last, eff_p_min,
                        call_n_base, call_p_min_ext,
                        chain_ptr, call_max_emit);
                if (n_chain >= 0) {
                    const int32_t n_emit = step_adapt_len_cfg.enabled
                        ? common_speculative_adaptive_len_snap_down(step_adapt_len_cfg, n_chain, max_emit)
                        : n_chain;
                    if (step_adapt_len_cfg.enabled && max_emit > 0) {
                        adapt_len_stats.record(max_emit, n_emit, /*fallback_invalid=*/false);
                    }
                    result.insert(result.end(), chain_ptr, chain_ptr + n_emit);
                } else {
                    const float * lattice = llama_get_embeddings_pre_norm(ctx_dft);
                    if (!lattice || !llama_pre_norm_valid(ctx_dft)) {
                        LOG_WRN("%s: DFlash2 selector produced neither host chain nor valid lattice; skipping draft\n", __func__);
                        continue;
                    }

                    int32_t predecessor = 0;
                    float cum_p = 1.0f;
                    const int32_t lim = std::min<int32_t>(n_block_tokens, max_emit + 1);
                    std::vector<float> cand_probs;
                    if (adapt_len_cfg.enabled) {
                        cand_probs.reserve((size_t) std::max<int32_t>(0, lim - 1));
                    }
                    for (int32_t i = 1; i < lim; ++i) {
                        const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                        const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;

                        predecessor = (int32_t) std::distance(scores,
                                std::max_element(scores, scores + selector_top_k));
                        float p_step = 1.0f;
                        if (eff_p_min > 0.0f || eff_p_min_ext > 0.0f || adapt_len_cfg.enabled) {
                            // Cumulative joint survival probability prod_{j=1..i} softmax(scores_j)[argmax].
                            // Token i is only accepted if tokens 1..i-1 are also accepted, so gating on the
                            // running product yields higher acceptance rate at matched accepted length than
                            // marginal per-step p_sel. Keep position 1 un-pruned so confidence truncation
                            // never collapses a decode step to 0-draft verification.
                            float sum = 0.0f;
                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                sum += std::exp(scores[k] - scores[predecessor]);
                            }
                            p_step = (sum > 0.0f && std::isfinite(sum)) ? (1.0f / sum) : 0.0f;
                            cum_p *= p_step;
                            if (i >= 2 && (eff_p_min > 0.0f || eff_p_min_ext > 0.0f)) {
                                const float thr = (n_base_pos > 0 && i > n_base_pos && eff_p_min_ext > 0.0f)
                                    ? std::max(eff_p_min, eff_p_min_ext)
                                    : eff_p_min;
                                if (thr > 0.0f && cum_p < thr) {
                                    if (std::isfinite(p_step)) {
                                        io_step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, p_step));
                                    }
                                    break;
                                }
                            }
                        }
                        if (adapt_len_cfg.enabled) {
                            cand_probs.push_back(p_step);
                        }
                        result.push_back((llama_token) row[predecessor]);
                    }
                    if (step_adapt_len_cfg.enabled && !cand_probs.empty() && cand_probs.size() == result.size()) {
                        const auto dec = common_speculative_adaptive_len_select(
                                step_adapt_len_cfg, cand_probs.data(), (int32_t) cand_probs.size(), max_emit,
                                /*probs_are_cumulative=*/false, step_obs_p_geo);
                        adapt_len_stats.record(dec);
                        if (dec.k_selected >= 0 && (size_t) dec.k_selected < result.size()) {
                            if (std::isfinite(dec.pruned_pos_prob) && dec.pruned_pos_prob >= 0.0f) {
                                io_step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, dec.pruned_pos_prob));
                            }
                            result.resize((size_t) dec.k_selected);
                        }
                    }
                }

            } else if (is_dspark) {
                // DSpark predicts the next token from position 0 and optionally truncates
                // at the first position below the confidence threshold (with stricter cumulative
                // survival gating for adaptive extension positions beyond n_base_pos).
                const auto & plan = adapt_plan[seq_id];
                const float eff_p_min     = plan.p_min;
                const float eff_p_min_ext = plan.p_min_ext;
                const int32_t n_base_pos  = plan.n_base_pos;
                const float * raw_conf = (eff_p_min > 0.0f || eff_p_min_ext > 0.0f || adapt_len_cfg.enabled)
                    ? llama_get_embeddings_pre_norm(ctx_dft)
                    : nullptr;
                const float * conf = (raw_conf && llama_pre_norm_valid(ctx_dft)) ? raw_conf : nullptr;
                const int32_t lim = std::min<int32_t>(n_block_tokens, plan.n_max);
                float cum_p = 1.0f;
                std::vector<float> cand_probs;
                if (adapt_len_cfg.enabled) {
                    cand_probs.reserve((size_t) std::max<int32_t>(0, lim));
                }

                for (int32_t i = 0; i < lim; ++i) {
                    const int32_t idx = beg + i;
                    float p_step = -1.0f;

                    if (conf) {
                        const float c = std::clamp(conf[(size_t) idx * n_embd_dec], 0.0f, 1.0f);
                        p_step = c;
                        cum_p *= c;
                        if (eff_p_min > 0.0f && c < eff_p_min) {
                            io_step_pruned_prob[seq_id] = c;
                            break;
                        }
                        if (n_base_pos > 0 && i >= n_base_pos && eff_p_min_ext > 0.0f && cum_p < eff_p_min_ext) {
                            io_step_pruned_prob[seq_id] = c;
                            break;
                        }
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    if (adapt_len_cfg.enabled) {
                        cand_probs.push_back(p_step >= 0.0f ? p_step : cur_p->data[0].p);
                    }
                    result.push_back(id);
                }
                if (step_adapt_len_cfg.enabled && !cand_probs.empty() && cand_probs.size() == result.size()) {
                    const auto dec = common_speculative_adaptive_len_select(
                            step_adapt_len_cfg, cand_probs.data(), (int32_t) cand_probs.size(), lim,
                            /*probs_are_cumulative=*/false, step_obs_p_geo);
                    adapt_len_stats.record(dec);
                    if (dec.k_selected >= 0 && (size_t) dec.k_selected < result.size()) {
                        if (std::isfinite(dec.pruned_pos_prob) && dec.pruned_pos_prob >= 0.0f) {
                            io_step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, dec.pruned_pos_prob));
                        }
                        result.resize((size_t) dec.k_selected);
                    }
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                const auto & plan = adapt_plan[seq_id];
                const int32_t lim = std::min<int32_t>(n_block_tokens, plan.n_max + 1);
                std::vector<float> cand_probs;
                if (adapt_len_cfg.enabled) {
                    cand_probs.reserve((size_t) std::max<int32_t>(0, lim - 1));
                }
                for (int32_t i = 1; i < lim; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;
                    const float eff_p_min = plan.p_min;

                    if (cur_p->data[0].p < eff_p_min) {
                        if (std::isfinite(cur_p->data[0].p)) {
                            io_step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, cur_p->data[0].p));
                        }
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    if (adapt_len_cfg.enabled) {
                        cand_probs.push_back(cur_p->data[0].p);
                    }
                    result.push_back(id);
                }
                if (step_adapt_len_cfg.enabled && !cand_probs.empty() && cand_probs.size() == result.size()) {
                    const auto dec = common_speculative_adaptive_len_select(
                            step_adapt_len_cfg, cand_probs.data(), (int32_t) cand_probs.size(), plan.n_max,
                            /*probs_are_cumulative=*/false, step_obs_p_geo);
                    adapt_len_stats.record(dec);
                    if (dec.k_selected >= 0 && (size_t) dec.k_selected < result.size()) {
                        if (std::isfinite(dec.pruned_pos_prob) && dec.pruned_pos_prob >= 0.0f) {
                            io_step_pruned_prob[seq_id] = std::min(1.0f, std::max(0.0f, dec.pruned_pos_prob));
                        }
                        result.resize((size_t) dec.k_selected);
                    }
                }
            }
        }
        if (io_adapt_cfg.enabled && t_draft_io0 > 0) {
            const float draft_ms = std::max(0.0f, (float) (ggml_time_us() - t_draft_io0) / 1000.0f);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0 && io_step_active[seq_id]) {
                    io_step_draft_ms[seq_id] = draft_ms;
                }
            }
        }
    }

    void set_verified(llama_seq_id seq_id, uint16_t n_verified) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified((int32_t) n_verified);
        } else if (io_step_active[seq_id]) {
            io_last_verified[seq_id] = (int32_t) n_verified;
        } else {
            io_last_verified[seq_id] = (int32_t) n_verified;
            adapt_state[seq_id].on_verified((int32_t) n_verified);
        }
        if (!a4_armed) {
            return;
        }
        if (n_verified == 0) {
            llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
            a4_pend_ndraft[seq_id] = -1;
            a4_pend_verified[seq_id] = -1;
            a4[seq_id].last_n_draft = 0;
            return;
        }
        a4_pend_verified[seq_id] = (int32_t) n_verified;
        // pool admission must see the number actually sent to the verifier, not the untruncated
        // draft() result
        a4[seq_id].last_n_draft = (int32_t) n_verified;
    }

    void draft_empty(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified(0);
            ngram_last_step[seq_id] = 0;
        }
        adapt_state[seq_id].last_n_verified = 0;
        io_step_active[seq_id]      = 0;
        io_step_k_planned[seq_id]   = 0;
        io_step_pruned_prob[seq_id] = -1.0f;
        io_last_verified[seq_id]    = 0;
        if (!a4_armed) {
            return;
        }
        a4_n_empty_cycles++;
        llama_set_aux_hidden(params.ctx_tgt, seq_id, nullptr);
        a4_pend_ndraft[seq_id] = -1;
        a4_pend_verified[seq_id] = -1;
        if (a4_stats) {
            const int64_t cycle = a4_n_pool_cycles + a4_n_full_cycles;
            LOG_INF("A4STAT seq=%d cycle=%" PRId64 " mode=none n_draft=0 a_k=0 committed=0 "
                    "trunc=0 empty=1 src=none\n", (int) seq_id, cycle);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!is_other) {
            if (ngram_last_step[seq_id]) {
                ngram_state[seq_id].on_accept(ngram_cfg, (int32_t) n_accepted);
                ngram_last_step[seq_id] = 0;
            } else if (io_adapt_cfg.enabled && io_step_active[seq_id]) {
                llama_moe_io_telemetry io_after{};
                if (llama_moe_get_io_telemetry(params.ctx_tgt, &io_after)) {
                    const int64_t now_us = ggml_time_us();
                    common_speculative_io_adaptive_observation obs{};
                    obs.k_verified      = io_last_verified[seq_id];
                    obs.n_accepted      = (int32_t) n_accepted;
                    obs.step_ms         = (now_us > io_step_start_us[seq_id])
                            ? (float) (now_us - io_step_start_us[seq_id]) / 1000.0f
                            : 0.0f;
                    obs.d_unique        = std::max<int64_t>(0, io_after.total_unique - io_step_snap[seq_id].total_unique);
                    obs.d_miss          = std::max<int64_t>(0, io_after.total_miss   - io_step_snap[seq_id].total_miss);
                    obs.d_io_ms         = (io_after.total_wait_ns > io_step_snap[seq_id].total_wait_ns)
                            ? (float) (io_after.total_wait_ns - io_step_snap[seq_id].total_wait_ns) / 1e6f
                            : 0.0f;
                    obs.window_width    = io_after.window_width;
                    obs.window_max_rows = io_after.window_max_rows;
                    obs.draft_ms        = io_step_draft_ms[seq_id];
                    obs.n_kv            = io_step_n_kv[seq_id];
                    obs.k_planned       = io_step_k_planned[seq_id];
                    obs.pruned_pos_prob = io_step_pruned_prob[seq_id];
                    io_adapt_state[seq_id].observe(io_adapt_cfg, obs, io_step_caller_cap[seq_id]);
                } else if (io_last_verified[seq_id] > 0) {
                    io_adapt_state[seq_id].observe_acceptance_only(
                            io_last_verified[seq_id], (int32_t) n_accepted,
                            io_step_k_planned[seq_id], io_step_pruned_prob[seq_id]);
                }
            } else {
                adapt_state[seq_id].on_accept(adapt_cfg, 0, (int32_t) n_accepted);
                if (!a4_armed && io_last_verified[seq_id] > 0) {
                    // Multi-seq (--parallel >= 2) or non-MoE path: keep lightweight per-seq p_geo EMA live
                    // so LLAMA_SPEC_PRUNE_BYPASS_P_GEO works symmetrically with draft-dspine.
                    io_adapt_state[seq_id].observe_acceptance_only(
                            io_last_verified[seq_id], (int32_t) n_accepted,
                            io_step_k_planned[seq_id], io_step_pruned_prob[seq_id]);
                }
            }
            io_step_active[seq_id]      = 0;
            io_step_k_planned[seq_id]   = 0;
            io_step_pruned_prob[seq_id] = -1.0f;
            io_last_verified[seq_id]    = 0;
            io_step_draft_ms[seq_id]    = 0.0f;
        }
        if (!a4_armed) {
            return;
        }
        // remember how many drafts the target accepted: a full acceptance unlocks the pool arm
        // on the next cycle (PLAN §3 "pool 仅当上一轮全接受")
        a4[seq_id].last_accepted = (int32_t) n_accepted;
        a4_committed_tokens += (int64_t) n_accepted + 1;

        if (!a4_stats) {
            a4_pend_verified[seq_id] = -1;
            a4_pend_ndraft[seq_id] = -1;
            return;
        }
        const int32_t n_verified = a4_pend_verified[seq_id] >= 0
            ? a4_pend_verified[seq_id] : a4_pend_ndraft[seq_id];
        if (n_verified <= 0) {
            a4_pend_verified[seq_id] = -1;
            return; // empty cycles are reported by draft_empty(), not accept()
        }
        const int32_t n_draft = std::min(n_verified, a4_proposal_k);
        const int32_t a_k   = std::min<int32_t>((int32_t) n_accepted, n_draft);
        const int32_t mode  = a4_pend_mode[seq_id];
        const bool    trunc = n_verified < a4_proposal_k;

        if (trunc) {
            a4_n_trunc_cycles++;
        } else {
            a4_n_valid_cycles++;
            a4_sum_a_valid += a_k;
        }
        a4_hist_a_k    [a_k]++;
        a4_hist_n_draft[n_draft]++;

        const int64_t cycle = a4_n_pool_cycles + a4_n_full_cycles;
        // frozen semantics: the `src` field describes *this* cycle's pool, so a full cycle is "none"
        // (previously the stale pool_from_target flag leaked "target" into full rows - T13 caught it)
        const char * src = !mode ? "none"
                          : (a4[seq_id].pool_from_target ? "target" : (a4_pool_src_draft ? "draft" : "none"));
        LOG_INF("A4STAT seq=%d cycle=%" PRId64 " mode=%s n_draft=%d a_k=%d committed=%d trunc=%d src=%s\n",
                (int) seq_id, cycle, mode ? "pool" : "full", n_draft, a_k, a_k + 1, trunc ? 1 : 0, src);

        a4_pend_verified[seq_id] = -1;
        a4_pend_ndraft  [seq_id] = -1;

        // every 8 cycles: short runs (n=64 -> ~20-30 cycles) must also produce at least one summary
        if (cycle > 0 && cycle % 8 == 0) {
            a4_emit_summary(cycle);
        }
    }

    // cumulative A4STAT snapshot (also emitted from the destructor for the trailing partial batch)
    void a4_emit_summary(int64_t cycle) {
        std::string a_k_hist;
        std::string n_draft_hist;
        for (int32_t i = 0; i <= a4_proposal_k; ++i) {
            if (a4_hist_a_k[i] > 0) {
                a_k_hist += (a_k_hist.empty() ? "" : ",") + std::to_string(i) + ":" + std::to_string(a4_hist_a_k[i]);
            }
            if (a4_hist_n_draft[i] > 0) {
                n_draft_hist += (n_draft_hist.empty() ? "" : ",") + std::to_string(i) + ":" + std::to_string(a4_hist_n_draft[i]);
            }
        }
        // TPC numerator and denominator use the same non-truncated, verified cycles; empty
        // (zero-proposal) cycles are reported separately and never enter either side.
        LOG_INF("A4STAT summary cycles=%" PRId64 " pool=%" PRId64 " full=%" PRId64 " target=%" PRId64
                " trunc=%" PRId64 " valid=%" PRId64 " empty=%" PRId64
                " a_k_hist=%s n_draft_hist=%s tpc=%.4f\n",
                cycle, a4_n_pool_cycles, a4_n_full_cycles, a4_n_pool_target, a4_n_trunc_cycles,
                a4_n_valid_cycles, a4_n_empty_cycles,
                a_k_hist.empty() ? "-" : a_k_hist.c_str(),
                n_draft_hist.empty() ? "-" : n_draft_hist.c_str(),
                a4_n_valid_cycles > 0 ? 1.0 + (double) a4_sum_a_valid / (double) a4_n_valid_cycles : 0.0);
    }

    bool need_embd() const override {
        return false;
    }

    bool can_defer_process() const override {
        if (a4_armed) {
            return false;
        }
        return defer_process_cfg;
    }

    void record_ddtree_branch_win() override {
        ddtree_stats.n_branch_accepted++;
    }

    void print_extra_stats() const override {
        const char * name = is_dspark ? "draft-dspark" : "draft-dflash";
        if (ddtree_stats.n_calls > 0) {
            const double chain_pct = 100.0 * (double) ddtree_stats.n_chain_fastpath / (double) ddtree_stats.n_calls;
            const double avg_nodes = (double) ddtree_stats.n_total_nodes / (double) ddtree_stats.n_calls;
            const double avg_leaves = (double) ddtree_stats.n_total_leaves / (double) ddtree_stats.n_calls;
            LOG_INF("statistics %16s: ddtree calls=%" PRIu64 " chain_fastpath=%" PRIu64 " (%.1f%%) "
                    "tree_steps=%" PRIu64 " avg_nodes=%.2f avg_leaves=%.2f branch_wins=%" PRIu64 "\n",
                    name,
                    ddtree_stats.n_calls, ddtree_stats.n_chain_fastpath, chain_pct,
                    ddtree_stats.n_tree_steps, avg_nodes, avg_leaves, ddtree_stats.n_branch_accepted);
        }
        if (adapt_len_cfg.enabled && adapt_len_stats.n_calls > 0) {
            LOG_INF("statistics %16s: adaptive-len calls=%" PRIu64 " trunc=%" PRIu64 " avg_k=%.2f rows_saved=%.1f%%\n",
                    name,
                    adapt_len_stats.n_calls, adapt_len_stats.n_truncated,
                    adapt_len_stats.avg_k_selected(), adapt_len_stats.draft_rows_saved_ratio() * 100.0);
        }
        if (io_adapt_cfg.enabled) {
            common_speculative_io_adaptive_stats agg{};
            for (const auto & st : io_adapt_state) {
                agg.add_from(st.stats);
            }
            if (agg.n_plans > 0) {
                const auto & s0 = io_adapt_state[0];
                LOG_INF("statistics %16s: io-adaptive plans=%" PRIu64 " updates=%" PRIu64
                        " avg_k=%.2f win_clamps=%" PRIu64 " contr=%" PRIu64 " exp=%" PRIu64
                        " hi_hit=%" PRIu64 " hit=%.1f%% miss1=%.1f t_miss=%.2fms t_base=%.1fms t_dft=%.1fms p_geo=%.2f\n",
                        name,
                        agg.n_plans, agg.n_updates,
                        agg.avg_k_planned(), agg.n_win_clamps, agg.n_contractions, agg.n_expansions,
                        agg.n_high_hit_keeps,
                        (1.0 - (double) s0.miss_rate_ema) * 100.0,
                        (double) s0.miss1_ema, (double) s0.t_miss_ema, (double) s0.t_base_ema,
                        (double) s0.t_draft_ms_ema,
                        (double) s0.p_geo());
            }
        }
        if (ngram_cfg.enabled) {
            common_speculative_ngram_stats agg{};
            for (const auto & st : ngram_state) {
                agg.add_from(st.stats);
            }
            if (agg.n_queries > 0) {
                LOG_INF("statistics %16s: ngram-prematch queries=%" PRIu64 " hits=%" PRIu64 " (%.1f%% skip, k0_hits=%" PRIu64 ") "
                        "draft=%" PRIu64 " acc=%" PRIu64 " (%.1f%%) cd_skips=%" PRIu64 " rej_sig=%" PRIu64
                        " long_skips=%" PRIu64 " np_skips=%" PRIu64 "\n",
                        name,
                        agg.n_queries, agg.n_hits, agg.hit_rate() * 100.0, agg.n_k0_hits,
                        agg.n_draft_tokens, agg.n_accepted_tokens, agg.accept_rate() * 100.0,
                        agg.n_cooldown_skips, agg.n_reject_sig_skips,
                        agg.n_long_ctx_skips + agg.n_ev_skips, agg.n_neural_preempt_skips);
            }
        }
    }
};

// ===========================================================================
// DSpine2 speculative implementation (zero-KV CLSM + QSP-Bridge + CausalTail)
// ===========================================================================
struct common_speculative_impl_draft_dspine : public common_speculative_impl {
    common_params_speculative_draft params;

    int32_t n_embd        = 0;
    int32_t n_tgt_expert  = 0;
    int32_t num_proposals = 7;
    std::vector<uint32_t> aux_cap_lids; // target capture layers (target_layer_ids[i] + 1)
    std::vector<uint32_t> qsa_lids = { 23, 27, 31, 35, 39 }; // dynamic per-layer QSA target map (3L/4L/5L)
    uint32_t gdn_lid_0 = 34;
    uint32_t gdn_lid_1 = 38;
    bool     use_qsa_topk_tap = true;

    struct seq_state {
        bool valid_prev = false;
        std::vector<float> h_prev;     // [n_embd]
        std::vector<float> aux_prev;   // [5 * n_embd]
        std::vector<float> gdn_bnd_34; // [3 * n_embd]
        std::vector<float> gdn_bnd_38; // [3 * n_embd]
        int32_t gdn_bnd_valid[3] = { 0, 0, 0 };
        int32_t qsa_n_kv = -1;
        std::array<std::vector<int32_t>, 5> qsa_sel_slots;
        std::vector<uint32_t> qsa_seen_stamp;
        uint32_t qsa_seen_gen = 0;
        llama_pos last_pos = -1;
    };

    bool tgt_configured = false;

    std::vector<seq_state> seq_states;

    // MoE I/O-aware online adaptive speculative depth controller (default ON for MoE, matching draft-dflash)
    common_speculative_adaptive_config                adapt_cfg;
    common_speculative_io_adaptive_config             io_adapt_cfg;
    std::vector<common_speculative_io_adaptive_state> io_adapt_state;
    std::vector<int64_t>                              io_step_start_us;
    std::vector<llama_moe_io_telemetry>               io_step_snap;
    std::vector<int32_t>                              io_step_caller_cap;
    std::vector<int32_t>                              io_step_k_planned;
    std::vector<float>                                io_step_pruned_prob;
    std::vector<int32_t>                              io_last_verified;
    std::vector<uint8_t>                              io_step_active;
    std::vector<float>                                io_step_draft_ms;
    std::vector<int32_t>                              io_step_n_kv;
    std::vector<uint8_t>                              io_zero_step_active;

    // Per-step selector confidence cutoff (hit-rate-gated in AUTO mode)
    common_speculative_dspine_conf_config                  conf_cfg;
    common_speculative_dspine_conf_stats                   conf_stats;
    std::vector<common_speculative_dspine_conf_gate_state> conf_gate_state;

    // Zero-cost prompt N-gram pre-matcher (LLAMA_SPEC_NGRAM_PREMATCH, default OFF)
    common_speculative_ngram_config                        ngram_cfg;
    std::vector<common_speculative_ngram_state>            ngram_state;
    std::vector<uint8_t>                                   ngram_last_step;

    common_speculative_impl_draft_dspine(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;
        if (!ctx_dft || !ctx_tgt) {
            throw std::invalid_argument("draft-dspine requires both target and draft contexts");
        }

        const auto * model_dft = llama_get_model(ctx_dft);
        const auto * model_tgt = llama_get_model(ctx_tgt);
        if (!llama_model_is_dspine(model_dft)) {
            throw std::invalid_argument("draft-dspine requires a DSpine2 GGUF draft model");
        }

        n_embd = llama_model_n_embd(model_tgt);
        if (llama_model_n_embd(model_dft) != n_embd) {
            throw std::invalid_argument("draft-dspine embedding dimension mismatch with target model");
        }
        n_tgt_expert = llama_model_n_expert(model_tgt);
        const uint32_t n_tgt_layer = (uint32_t) llama_model_n_layer(model_tgt);

        num_proposals = llama_model_dspine_num_proposals(model_dft);
        const int32_t pre_rs_n_max = common_speculative_dspine_resolve_n_max(
                this->params.n_max, this->params.n_max_explicit, num_proposals, /*tgt_n_rs=*/ 0);
        const uint32_t tgt_n_rs = llama_n_rs_seq(ctx_tgt);
        this->params.n_max = common_speculative_dspine_resolve_n_max(
                this->params.n_max, this->params.n_max_explicit, num_proposals, tgt_n_rs);
        if (tgt_n_rs > 0 && pre_rs_n_max > this->params.n_max) {
            LOG_WRN("%s: clamping draft-dspine n_max from %d to target n_rs_seq=%u to avoid rollback overflow\n",
                    __func__, pre_rs_n_max, tgt_n_rs);
        }

        // Read GGUF target capture layers (already 1-based shifted, default [20,24,28,32,36])
        const uint32_t n_aux_lids = llama_model_target_layer_ids_n(model_dft);
        const int32_t * aux_lids_ptr = llama_model_target_layer_ids(model_dft);
        if (aux_lids_ptr && n_aux_lids == 5) {
            for (uint32_t i = 0; i < 5; ++i) {
                if (aux_lids_ptr[i] < 0 || (uint32_t) aux_lids_ptr[i] >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine target_layer_id out of range for target model");
                }
                aux_cap_lids.push_back((uint32_t) aux_lids_ptr[i]);
            }
        } else {
            const std::array<uint32_t, 5> fallback_lids = { 20, 24, 28, 32, 36 };
            for (uint32_t lid : fallback_lids) {
                if (lid >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine fallback target_layer_id out of range for target model");
                }
                aux_cap_lids.push_back(lid);
            }
        }

        uint32_t n_gdn = 0;
        const int32_t * gdn_lids = llama_model_dspine_gdn_target_layers(model_dft, &n_gdn);
        if (gdn_lids && n_gdn >= 2) {
            std::vector<int32_t> uniq;
            for (uint32_t i = 0; i < n_gdn; ++i) {
                if (gdn_lids[i] >= 0 && std::find(uniq.begin(), uniq.end(), gdn_lids[i]) == uniq.end()) {
                    uniq.push_back(gdn_lids[i]);
                }
            }
            if (uniq.size() >= 2) {
                gdn_lid_0 = (uint32_t) uniq[0];
                gdn_lid_1 = (uint32_t) uniq[1];
            }
        }
        if (gdn_lid_0 >= n_tgt_layer || gdn_lid_1 >= n_tgt_layer) {
            throw std::invalid_argument("draft-dspine gdn_target_layer out of range for target model");
        }

        uint32_t n_qsa = 0;
        const int32_t * qsa_tgt = llama_model_dspine_qsa_target_layers(model_dft, &n_qsa);
        if (qsa_tgt && n_qsa >= 1 && n_qsa <= 5) {
            qsa_lids.clear();
            qsa_lids.reserve(n_qsa);
            for (uint32_t i = 0; i < n_qsa; ++i) {
                if (qsa_tgt[i] < 0 || (uint32_t) qsa_tgt[i] >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine qsa_target_layer out of range for target model");
                }
                qsa_lids.push_back((uint32_t) qsa_tgt[i]);
            }
        } else if (qsa_tgt && n_qsa > 5) {
            throw std::invalid_argument("draft-dspine supports at most 5 QSA draft layers");
        } else {
            for (uint32_t lid : qsa_lids) {
                if (lid >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine fallback qsa_target_layer out of range for target model");
                }
            }
        }

        use_qsa_topk_tap = common_runtime_config::parse_bool_env(
                common_runtime_config::raw_env("LLAMA_DSPINE_QSA_TOPK_TAP"), true);

        // Configure target post-HC layer-input capture on aux_cap_lids U {gdn_lid_0, gdn_lid_1},
        // masked post-HC embeddings (output rows only, never forcing output_all on prefill chunks),
        // and sparse QSA indexer top-k capture on qsa_lids.
        // DSpine2 is zero-KV and only reads the last <= max(3, n_max+1) rows of each single-sequence batch,
        // so capping captured rows to tail_cap avoids reserving ~45 MiB HTP0 compute + ~28 MiB HTP0-HOST output ION.
        const uint32_t tail_cap = (n_seq == 1)
                ? (uint32_t) std::max<int32_t>(8, this->params.n_max + 2)
                : 0u;
        llama_set_embeddings_masked(ctx_tgt, true);
        llama_set_embeddings_layer_inp_post_hc(ctx_tgt, true);
        llama_set_embeddings_layer_inp_tail_rows(ctx_tgt, tail_cap);
        for (uint32_t lid : aux_cap_lids) {
            llama_set_embeddings_layer_inp(ctx_tgt, lid, true);
        }
        llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_0, true);
        llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_1, true);
        if (use_qsa_topk_tap) {
            for (uint32_t lid : qsa_lids) {
                llama_set_qsa_topk_capture(ctx_tgt, lid, true);
            }
        }
        tgt_configured = true;
        llama_sched_reserve(ctx_tgt);

        // Eagerly stage persistent device-resident token_embd mirror and QSP-Bridge core tables
        // at init so Draft Call #1 incurs zero one-time materialization latency.
        llama_dspine_warmup(ctx_dft);

        seq_states.resize(n_seq);
        for (auto & st : seq_states) {
            st.h_prev.assign((size_t) n_embd, 0.0f);
            st.aux_prev.assign((size_t) 5 * n_embd, 0.0f);
            st.gdn_bnd_34.assign((size_t) 3 * n_embd, 0.0f);
            st.gdn_bnd_38.assign((size_t) 3 * n_embd, 0.0f);
        }

        // Configure MoE I/O-aware adaptive depth controller (default ON matching draft-dflash;
        // LLAMA_DSPINE_IO_ADAPTIVE overrides LLAMA_SPEC_IO_ADAPTIVE when explicitly set).
        adapt_cfg.enabled     = false;
        adapt_cfg.n_max_cap   = std::max<int32_t>(1, this->params.n_max);
        adapt_cfg.n_base      = adapt_cfg.n_max_cap;
        adapt_cfg.n_min_adapt = std::min<int32_t>(3, adapt_cfg.n_base);
        adapt_cfg.p_min_base  = this->params.p_min;

        io_adapt_cfg = common_speculative_resolve_io_adaptive_config();
        // CLSM-DFlash draft forward pass reads live target QSA KV + GDN state (~7-10 ms vs ~55-65 ms base).
        // Calibrate draft_overhead_frac accordingly, while keeping the unified zero_bypass_min_n_kv
        // (default 4096, overridable via LLAMA_SPEC_DEPTH_LONG_CTX_KV) matching draft-dflash.
        io_adapt_cfg.draft_overhead_frac = 0.16f;
        if (!io_adapt_cfg.depth_mode_explicit) {
            if (const char * env_io = common_runtime_config::raw_env("LLAMA_DSPINE_IO_ADAPTIVE");
                env_io != nullptr && *env_io != '\0') {
                io_adapt_cfg.enabled = common_runtime_config::parse_bool_env(env_io, io_adapt_cfg.enabled);
            }
        }
        if (this->params.n_max < 1) {
            io_adapt_cfg.enabled = false;
        }
        io_adapt_state.resize(n_seq);
        io_step_start_us.assign(n_seq, 0);
        io_step_snap.assign(n_seq, llama_moe_io_telemetry{});
        io_step_caller_cap.assign(n_seq, 0);
        io_step_k_planned.assign(n_seq, 0);
        io_step_pruned_prob.assign(n_seq, -1.0f);
        io_last_verified.assign(n_seq, 0);
        io_step_active.assign(n_seq, 0);
        io_step_draft_ms.assign(n_seq, 0.0f);
        io_step_n_kv.assign(n_seq, 0);
        io_zero_step_active.assign(n_seq, 0);
        for (auto & ist : io_adapt_state) {
            ist.reset();
        }

        conf_cfg = common_speculative_dspine_conf_apply_env(common_speculative_dspine_conf_config{});
        conf_gate_state.resize(n_seq);
        for (auto & gs : conf_gate_state) {
            gs.reset();
        }

        // Configure zero-cost prompt N-gram pre-matcher (default OFF).
        ngram_cfg = common_speculative_resolve_ngram_prematch_config();
        if (this->params.n_max < 1) {
            ngram_cfg.enabled = false;
        }
        ngram_state.resize(n_seq);
        ngram_last_step.assign(n_seq, 0);

        LOG_INF("%s: adding speculative implementation 'draft-dspine'\n", __func__);
        LOG_INF("%s: - n_layer=%zu, num_proposals=%d, n_max=%d, selector=%s, gdn_lids=[%u, %u]\n",
                __func__, qsa_lids.size(), num_proposals, this->params.n_max,
                llama_model_dspine_has_selector(model_dft) ? "on" : "off",
                gdn_lid_0, gdn_lid_1);
        if (io_adapt_cfg.enabled) {
            llama_moe_io_telemetry io_probe{};
            if (llama_moe_get_io_telemetry(ctx_tgt, &io_probe)) {
                LOG_INF("%s: - io-adaptive spec enabled: min=%d, win_cap=%d (W=%d, max_rows=%d), hyst=%.2f, high_hit=%.2f, miss_exp=%.2f\n",
                        __func__, io_adapt_cfg.min_draft, io_adapt_cfg.win_cap_enabled ? 1 : 0,
                        io_probe.window_width, io_probe.window_max_rows,
                        (double) io_adapt_cfg.hysteresis, (double) io_adapt_cfg.high_hit_bypass,
                        (double) io_adapt_cfg.miss_exp);
            }
        }
        if (ngram_cfg.enabled) {
            LOG_INF("%s: - prompt n-gram pre-matcher enabled: n_min=%d, n_max_gram=%d, min_draft=%d, window=%d, "
                    "cooldown=%d, unique=%d, long_ctx_kv=%d (min=%d, ambig=%d, k0_fb=%d)\n",
                    __func__, ngram_cfg.effective_n_min(), ngram_cfg.effective_n_max_gram(),
                    ngram_cfg.effective_min_draft(), ngram_cfg.effective_window_pow2(),
                    ngram_cfg.cooldown_steps, ngram_cfg.require_unique ? 1 : 0,
                    ngram_cfg.long_ctx_n_kv, ngram_cfg.effective_long_ctx_n_min(),
                    ngram_cfg.effective_long_ctx_ambig_min(), ngram_cfg.fallback_on_k0 ? 1 : 0);
        }
        float hit_gate_en = 0.0f;
        float hit_gate_dis = 0.0f;
        conf_cfg.effective_hit_gate_thresholds(hit_gate_en, hit_gate_dis);
        LOG_INF("%s: - conf-cutoff spec: mode=%s, p_min_tok=%.2f, p_min_cum=%.2f, min_keep=%d, bypass_p_geo=%.2f, hit_gate=[<=%.2f on, >=%.2f off, min_upd=%u, low_res<%.2f]\n",
                __func__, common_speculative_dspine_conf_mode_name(conf_cfg.mode),
                (double) conf_cfg.p_min_tok, (double) conf_cfg.p_min_cum,
                conf_cfg.min_keep, (double) conf_cfg.bypass_p_geo,
                (double) hit_gate_en, (double) hit_gate_dis,
                conf_cfg.effective_hit_gate_min_updates(),
                (double) conf_cfg.effective_low_residency_ratio());
    }

    ~common_speculative_impl_draft_dspine() override {
        if (!tgt_configured || !this->params.ctx_tgt) {
            return;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        llama_set_embeddings_masked(ctx_tgt, false);
        llama_set_embeddings_layer_inp_post_hc(ctx_tgt, false);
        llama_set_embeddings_layer_inp_tail_rows(ctx_tgt, 0);
        for (uint32_t lid : aux_cap_lids) {
            llama_set_embeddings_layer_inp(ctx_tgt, lid, false);
        }
        llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_0, false);
        llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_1, false);
        if (use_qsa_topk_tap) {
            for (uint32_t lid : qsa_lids) {
                llama_set_qsa_topk_capture(ctx_tgt, lid, false);
            }
        }
    }

    bool need_embd() const override { return false; }
    bool can_defer_process() const override { return true; }

    void reset_seq(llama_seq_id seq_id) {
        if (seq_id < 0 || (size_t) seq_id >= seq_states.size()) {
            return;
        }
        auto & st = seq_states[seq_id];
        st.valid_prev = false;
        st.last_pos   = -1;
        std::fill(st.h_prev.begin(), st.h_prev.end(), 0.0f);
        std::fill(st.aux_prev.begin(), st.aux_prev.end(), 0.0f);
        std::fill(st.gdn_bnd_34.begin(), st.gdn_bnd_34.end(), 0.0f);
        std::fill(st.gdn_bnd_38.begin(), st.gdn_bnd_38.end(), 0.0f);
        st.gdn_bnd_valid[0] = st.gdn_bnd_valid[1] = st.gdn_bnd_valid[2] = 0;
        st.qsa_n_kv = -1;
        for (auto & slots : st.qsa_sel_slots) {
            slots.clear();
        }
    }

    void reset_io_adapt_seq(llama_seq_id seq_id) {
        if (seq_id < 0 || (size_t) seq_id >= io_adapt_state.size()) {
            return;
        }
        io_adapt_state[seq_id].reset();
        if ((size_t) seq_id < conf_gate_state.size()) {
            conf_gate_state[seq_id].reset();
        }
        io_step_start_us[seq_id]    = 0;
        io_step_caller_cap[seq_id]  = 0;
        io_step_k_planned[seq_id]   = 0;
        io_step_pruned_prob[seq_id] = -1.0f;
        io_last_verified[seq_id]    = 0;
        io_step_active[seq_id]      = 0;
        io_step_draft_ms[seq_id]    = 0.0f;
        io_step_n_kv[seq_id]        = 0;
        io_zero_step_active[seq_id] = 0;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || (size_t) seq_id >= seq_states.size()) {
            return;
        }
        // Always reset per-request IO-adaptive controller so previous prompts' EMA/n_kv never leak.
        reset_io_adapt_seq(seq_id);
        ngram_last_step[seq_id] = 0;
        if (ngram_cfg.enabled) {
            ngram_state[seq_id].reset(ngram_cfg, prompt);
        }

        if (prompt.empty()) {
            // Explicit reset signal from server SLOT_RESTORE / SLOT_ERASE.
            reset_seq(seq_id);
            return;
        }

        // Preserve prompt-captured target state when process_rows() already populated
        // the exact prompt tail (matches draft_dflash / draft_mtp lifecycle).
        const auto & st = seq_states[seq_id];
        if (st.valid_prev && st.last_pos == (llama_pos) prompt.size() - 1) {
            return;
        }
        reset_seq(seq_id);
    }

    bool process(const llama_batch & batch) override {
        return process_rows(batch, nullptr);
    }

    bool process_rows(const llama_batch & batch, const int32_t * src_rows) override {
        if (batch.n_tokens <= 0) {
            return true;
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        const size_t H = (size_t) n_embd;

        std::array<const float *, 5> aux_ptrs = {};
        for (int t = 0; t < 5; ++t) {
            aux_ptrs[t] = llama_get_embeddings_layer_inp(ctx_tgt, aux_cap_lids[t]);
            if (!aux_ptrs[t]) {
                return false;
            }
        }
        const float * gdn34_ptr = llama_get_embeddings_layer_inp(ctx_tgt, gdn_lid_0);
        const float * gdn38_ptr = llama_get_embeddings_layer_inp(ctx_tgt, gdn_lid_1);
        if (!gdn34_ptr || !gdn38_ptr) {
            return false;
        }

        const uint32_t row_off = llama_get_embeddings_layer_inp_row_offset(ctx_tgt);

        // Group batch row indices by seq_id
        std::map<llama_seq_id, std::vector<int32_t>> seq_rows;
        for (int32_t r = 0; r < batch.n_tokens; ++r) {
            const int32_t n_sid = batch.n_seq_id ? batch.n_seq_id[r] : 1;
            for (int32_t s = 0; s < n_sid; ++s) {
                const llama_seq_id sid = (batch.seq_id && batch.seq_id[r]) ? batch.seq_id[r][s] : 0;
                if (sid >= 0 && (size_t) sid < seq_states.size()) {
                    seq_rows[sid].push_back(r);
                }
            }
        }

        for (const auto & kv : seq_rows) {
            const llama_seq_id sid = kv.first;
            const auto & rows = kv.second;
            if (rows.empty()) {
                continue;
            }
            auto & st = seq_states[sid];

            // Detect fresh prompt start (pos == 0) or non-monotonic position jump
            // (.kvsnap restore, checkpoint rollback, or multi-turn prefix switch)
            // so the 3-token GDN boundary ring is never contaminated by stale states.
            if (batch.pos && common_speculative_dspine_should_reset_seq(
                    (int32_t) batch.pos[rows.front()], (int32_t) st.last_pos)) {
                reset_seq(sid);
            }

            // Update 3-token rolling GDN boundary rings from the last min(3, rows.size()) tokens
            const size_t n_push = std::min<size_t>(3, rows.size());
            if (n_push == 3) {
                for (size_t k = 0; k < 3; ++k) {
                    const int32_t r = rows[rows.size() - 3 + k];
                    const int32_t sr = src_rows ? src_rows[r] : r;
                    if (sr < (int32_t) row_off) {
                        return false;
                    }
                    const size_t loc = (size_t) (sr - (int32_t) row_off);
                    std::memcpy(st.gdn_bnd_34.data() + k * H, gdn34_ptr + loc * H, H * sizeof(float));
                    std::memcpy(st.gdn_bnd_38.data() + k * H, gdn38_ptr + loc * H, H * sizeof(float));
                    st.gdn_bnd_valid[k] = 1;
                }
            } else {
                for (size_t k = 0; k < n_push; ++k) {
                    const int32_t r = rows[rows.size() - n_push + k];
                    const int32_t sr = src_rows ? src_rows[r] : r;
                    if (sr < (int32_t) row_off) {
                        return false;
                    }
                }
                const size_t keep = 3 - n_push;
                std::memmove(st.gdn_bnd_34.data(), st.gdn_bnd_34.data() + n_push * H, keep * H * sizeof(float));
                std::memmove(st.gdn_bnd_38.data(), st.gdn_bnd_38.data() + n_push * H, keep * H * sizeof(float));
                for (size_t k = 0; k < keep; ++k) {
                    st.gdn_bnd_valid[k] = st.gdn_bnd_valid[k + n_push];
                }
                for (size_t k = 0; k < n_push; ++k) {
                    const int32_t r = rows[rows.size() - n_push + k];
                    const int32_t sr = src_rows ? src_rows[r] : r;
                    const size_t loc = (size_t) (sr - (int32_t) row_off);
                    std::memcpy(st.gdn_bnd_34.data() + (keep + k) * H, gdn34_ptr + loc * H, H * sizeof(float));
                    std::memcpy(st.gdn_bnd_38.data() + (keep + k) * H, gdn38_ptr + loc * H, H * sizeof(float));
                    st.gdn_bnd_valid[keep + k] = 1;
                }
            }

            // Capture last row's aux_prev[0..4] and h_prev (when logits/embeddings are enabled for that row)
            const int32_t last_r   = rows.back();
            const int32_t last_src = src_rows ? src_rows[last_r] : last_r;
            if (last_src < (int32_t) row_off) {
                return false;
            }
            const size_t last_loc = (size_t) (last_src - (int32_t) row_off);
            for (int t = 0; t < 5; ++t) {
                std::memcpy(st.aux_prev.data() + (size_t) t * H, aux_ptrs[t] + last_loc * H, H * sizeof(float));
            }
            const bool row_has_embd = (batch.logits == nullptr)
                    ? (last_r == batch.n_tokens - 1)
                    : (batch.logits[last_r] != 0);
            if (row_has_embd) {
                const float * embd_row = llama_get_embeddings_ith(ctx_tgt, last_src);
                if (embd_row) {
                    std::memcpy(st.h_prev.data(), embd_row, H * sizeof(float));
                    st.valid_prev = true;
                }

                // Capture exact target QSA indexer top-k cell indices when sparse QSA ran (L_c > 2048)
                st.qsa_n_kv = -1;
                if (use_qsa_topk_tap && !qsa_lids.empty()) {
                    const size_t n_qsa_layers = qsa_lids.size();
                    std::array<const int32_t *, 5> tk_ptrs = {};
                    std::array<uint32_t, 5>        tk_w    = {};
                    bool all_sparse = true;
                    for (size_t li = 0; li < n_qsa_layers; ++li) {
                        tk_ptrs[li] = llama_get_qsa_topk_ith(ctx_tgt, qsa_lids[li], last_src, &tk_w[li]);
                        if (!tk_ptrs[li] || tk_w[li] == 0) {
                            all_sparse = false;
                            break;
                        }
                    }
                    if (all_sparse) {
                        constexpr int32_t k_sel_cap = 2048;
                        int32_t min_n = k_sel_cap;
                        std::array<int32_t, 5> layer_max_cell = {};
                        for (size_t li = 0; li < n_qsa_layers; ++li) {
                            auto & dst = st.qsa_sel_slots[li];
                            dst.clear();
                            dst.reserve(std::min<uint32_t>(tk_w[li], (uint32_t) k_sel_cap));
                            if (++st.qsa_seen_gen == 0) {
                                std::fill(st.qsa_seen_stamp.begin(), st.qsa_seen_stamp.end(), 0u);
                                st.qsa_seen_gen = 1;
                            }
                            const uint32_t gen = st.qsa_seen_gen;
                            const int32_t * tk_row = tk_ptrs[li];
                            const uint32_t w = tk_w[li];
                            int32_t max_cell = 0;
                            for (uint32_t k = 0; k < w && (int32_t) dst.size() < k_sel_cap; ++k) {
                                const int32_t cell = tk_row[k];
                                if (cell < 0 || cell >= (1 << 24)) {
                                    continue;
                                }
                                const size_t ucell = (size_t) cell;
                                if (ucell >= st.qsa_seen_stamp.size()) {
                                    st.qsa_seen_stamp.resize(ucell + 256u, 0u);
                                }
                                if (st.qsa_seen_stamp[ucell] != gen) {
                                    st.qsa_seen_stamp[ucell] = gen;
                                    dst.push_back(cell);
                                    if (cell > max_cell) {
                                        max_cell = cell;
                                    }
                                }
                            }
                            layer_max_cell[li] = max_cell;
                            min_n = std::min<int32_t>(min_n, (int32_t) dst.size());
                        }
                        if (min_n > 0) {
                            int32_t radix_tmp[k_sel_cap];
                            for (size_t li = 0; li < n_qsa_layers; ++li) {
                                auto & vec = st.qsa_sel_slots[li];
                                vec.resize((size_t) min_n);
                                // Attention over prefix slots [0..min_n-1] is permutation-invariant;
                                // O(N) LSD radix sort restores ascending KV cache runs for 1D DMA coalescing.
                                const size_t n = vec.size();
                                if (n > 1 && n <= (size_t) k_sel_cap) {
                                    const uint32_t max_u = (uint32_t) layer_max_cell[li];
                                    const int n_passes = (max_u < 256u) ? 1 : (max_u < 65536u ? 2 : 3);
                                    int32_t * src_p = vec.data();
                                    int32_t * dst_p = radix_tmp;
                                    for (int pass = 0; pass < n_passes; ++pass) {
                                        uint32_t cnt[256] = {};
                                        const int shift = pass * 8;
                                        for (size_t i = 0; i < n; ++i) {
                                            cnt[((uint32_t) src_p[i] >> shift) & 0xFFu]++;
                                        }
                                        uint32_t sum = 0;
                                        for (int b = 0; b < 256; ++b) {
                                            const uint32_t c = cnt[b];
                                            cnt[b] = sum;
                                            sum += c;
                                        }
                                        for (size_t i = 0; i < n; ++i) {
                                            const int32_t v = src_p[i];
                                            dst_p[cnt[((uint32_t) v >> shift) & 0xFFu]++] = v;
                                        }
                                        std::swap(src_p, dst_p);
                                    }
                                    if (src_p != vec.data()) {
                                        std::memcpy(vec.data(), src_p, n * sizeof(int32_t));
                                    }
                                } else {
                                    std::sort(vec.begin(), vec.end());
                                }
                            }
                            st.qsa_n_kv = min_n;
                        }
                    }
                }
            }
            if (batch.pos) {
                st.last_pos = batch.pos[last_r];
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        struct pending_slot {
            size_t                  sid      = 0;
            int32_t                 n_draft  = 0;
            bool                    use_io   = false;
            llama_dspine_step_input inp      = {};
        };
        std::vector<pending_slot> pending;
        pending.reserve(dparams.size());

        for (size_t sid = 0; sid < dparams.size(); ++sid) {
            auto & dp = dparams[sid];
            if (sid < ngram_last_step.size()) {
                ngram_last_step[sid] = 0;
            }
            if (!dp.drafting || sid >= seq_states.size()) {
                if (sid < io_step_active.size()) {
                    io_step_active[sid]      = 0;
                    io_zero_step_active[sid] = 0;
                }
                continue;
            }
            dp.result->clear();
            const auto & st = seq_states[sid];

            llama_moe_io_telemetry io_snap{};
            const bool moe_io_available = llama_moe_get_io_telemetry(ctx_tgt, &io_snap);
            const bool use_io_adapt     = io_adapt_cfg.enabled && moe_io_available && n_seq == 1;
            const float window_ratio    = (moe_io_available && n_tgt_expert > 0 && io_snap.window_width >= 0)
                    ? (float) io_snap.window_width / (float) n_tgt_expert
                    : -1.0f;

            // Settle any pending k=0 (nospec) baseline observation BEFORE N-gram pre-match runs,
            // so a subsequent N-gram hit neither drops the completed k=0 sample nor leaks
            // io_zero_step_active across a multi-row N-gram verify into the following step.
            if (use_io_adapt) {
                if (io_zero_step_active[sid]) {
                    io_zero_step_active[sid] = 0;
                    const int64_t settle_us = ggml_time_us();
                    const float z_ms = (settle_us > io_step_start_us[sid])
                            ? (float) (settle_us - io_step_start_us[sid]) / 1000.0f
                            : 0.0f;
                    const int64_t d_uniq = std::max<int64_t>(0, io_snap.total_unique - io_step_snap[sid].total_unique);
                    if (z_ms >= 2.0f && z_ms <= 5000.0f && d_uniq >= 8) {
                        common_speculative_io_adaptive_observation zobs{};
                        zobs.k_verified      = 0;
                        zobs.n_accepted      = 0;
                        zobs.step_ms         = z_ms;
                        zobs.d_unique        = d_uniq;
                        zobs.d_miss          = std::max<int64_t>(0, io_snap.total_miss - io_step_snap[sid].total_miss);
                        zobs.d_io_ms         = (io_snap.total_wait_ns > io_step_snap[sid].total_wait_ns)
                                ? (float) (io_snap.total_wait_ns - io_step_snap[sid].total_wait_ns) / 1e6f
                                : 0.0f;
                        zobs.window_width    = io_snap.window_width;
                        zobs.window_max_rows = io_snap.window_max_rows;
                        zobs.draft_ms        = 0.0f;
                        zobs.n_kv            = io_step_n_kv[sid];
                        io_adapt_state[sid].observe(io_adapt_cfg, zobs, io_step_caller_cap[sid]);
                    }
                }
                if (io_adapt_state[sid].has_io_sample) {
                    const uint32_t n_upd = (uint32_t) std::min<uint64_t>(
                            io_adapt_state[sid].stats.n_updates,
                            (uint64_t) std::numeric_limits<uint32_t>::max());
                    conf_gate_state[sid].update_hit_rate(
                            conf_cfg, 1.0f - io_adapt_state[sid].miss_rate_ema, n_upd, window_ratio);
                }
            } else {
                io_step_active[sid]      = 0;
                io_zero_step_active[sid] = 0;
                if (moe_io_available) {
                    conf_gate_state[sid].observe_telemetry_counters(
                            conf_cfg, io_snap.total_unique, io_snap.total_miss, window_ratio);
                } else {
                    conf_gate_state[sid].on_no_telemetry();
                }
            }

            int32_t n_draft = this->params.n_max > 0 ? this->params.n_max : num_proposals;
            if (dp.n_max > 0) {
                n_draft = std::min(n_draft, dp.n_max);
            }
            n_draft = std::min(n_draft, num_proposals);

            // Zero-cost prompt N-gram pre-matcher runs BEFORE llama_dspine_draft_step / _batch
            // (and still runs as a zero-cost fallback when io_adapt contracts neural draft
            // to k=0). Respects MoE window_max_rows safety cap and long-context precision gating,
            // preserves process_rows() GDN boundary ring updates on verify batches, and keeps
            // io_adapt EMAs / k=0 tracking 100% isolated from 0 ms N-gram hits.
            if (ngram_cfg.enabled && dp.prompt != nullptr) {
                const int32_t raw_cap = n_draft;
                int32_t ngram_cap = raw_cap;
                common_speculative_ngram_context ng_ctx{};
                ng_ctx.n_kv = std::max<int32_t>(
                        std::max<int32_t>(0, (int32_t) dp.n_past),
                        static_cast<int32_t>(dp.prompt->size()));
                if (io_adapt_cfg.enabled && moe_io_available && raw_cap > 0) {
                    const int32_t k_win_cap = common_speculative_io_adaptive_state::compute_win_cap(
                            io_adapt_cfg, raw_cap, io_snap.window_width, io_snap.window_max_rows);
                    ngram_cap = k_win_cap;
                    if (use_io_adapt) {
                        const auto & io_st = io_adapt_state[sid];
                        ng_ctx.compute_inflated = io_st.compute_inflation_detected(io_adapt_cfg, k_win_cap) ||
                                (io_adapt_cfg.zero_bypass_min_n_kv > 0 && ng_ctx.n_kv >= io_adapt_cfg.zero_bypass_min_n_kv);
                        ng_ctx.neural_bypassed_k0 = (io_st.k_cur == 0) &&
                                (io_st.effective_min_draft(io_adapt_cfg, k_win_cap) == 0);
                        ng_ctx.verify_row_cost_frac = io_st.estimate_total_verify_row_cost_frac(io_adapt_cfg, ng_ctx.n_kv);
                        if (io_st.stats.n_updates >= 2 && io_st.k_cur > 0) {
                            ng_ctx.neural_p_geo = io_st.p_geo();
                            ng_ctx.neural_k_cur = std::min(io_st.k_cur, k_win_cap);
                            float fit_v0 = 0.0f;
                            float fit_slope = 0.0f;
                            const float v0_ms = (io_st.fit_verify_linear_model(io_adapt_cfg, fit_v0, fit_slope) && fit_v0 >= 5.0f)
                                    ? fit_v0
                                    : std::max(5.0f, io_st.t_base_ema);
                            const float io_1_ms = (io_st.has_io_sample && io_st.miss1_ema > 0.1f)
                                    ? (io_st.miss1_ema * std::clamp(io_st.t_miss_ema, 0.05f, 8.0f))
                                    : 0.0f;
                            const float base_tot_ms = std::max(5.0f, v0_ms + io_1_ms);
                            ng_ctx.neural_draft_frac = (io_st.t_draft_cnt > 0 && io_st.t_draft_ms_ema > 0.0f)
                                    ? std::clamp(io_st.t_draft_ms_ema / base_tot_ms, 0.0f, 0.50f)
                                    : io_adapt_cfg.draft_overhead_frac;
                        }
                    }
                }
                if (ngram_cap > 0 &&
                    ngram_state[sid].try_draft(ngram_cfg, *dp.prompt, dp.id_last, ngram_cap, *dp.result, ng_ctx)) {
                    ngram_last_step[sid]     = 1;
                    io_step_active[sid]      = 0;
                    io_zero_step_active[sid] = 0;
                    io_step_k_planned[sid]   = 0;
                    io_step_pruned_prob[sid] = -1.0f;
                    io_last_verified[sid]    = 0;
                    io_step_draft_ms[sid]    = 0.0f;
                    continue;
                }
            }

            if (use_io_adapt) {
                const int64_t now_us = ggml_time_us();
                int32_t caller_cap = 0;
                const common_speculative_step_plan plan = common_speculative_plan_step_io_adaptive(
                        adapt_cfg, io_adapt_cfg, io_adapt_state[sid],
                        n_draft, dp.p_min,
                        io_snap.window_width, io_snap.window_max_rows,
                        &caller_cap);
                io_step_start_us[sid]    = now_us;
                io_step_snap[sid]        = io_snap;
                io_step_caller_cap[sid]  = caller_cap;
                io_last_verified[sid]    = 0;
                io_step_draft_ms[sid]    = 0.0f;
                io_step_n_kv[sid]        = std::max<int32_t>(0, (int32_t) dp.n_past);
                n_draft                  = std::min(plan.n_max, num_proposals);
                io_step_k_planned[sid]   = n_draft;
                io_step_pruned_prob[sid] = -1.0f;
                if (n_draft <= 0) {
                    io_step_active[sid]      = 0;
                    io_zero_step_active[sid] = 1;
                    continue;
                }
                io_step_active[sid] = 1;
            } else {
                // Multi-seq (--parallel >= 2) or non-io-adapt path: still enforce the hard
                // window_max_rows - 1 hardware clamp whenever MoE telemetry is active so
                // verify batches never drop to cold bank mode.
                if (io_adapt_cfg.enabled && moe_io_available && n_draft > 0) {
                    const int32_t clamped = common_speculative_io_adaptive_state::compute_win_cap(
                            io_adapt_cfg, n_draft, io_snap.window_width, io_snap.window_max_rows);
                    if (clamped < n_draft) {
                        ++io_adapt_state[sid].stats.n_win_clamps;
                    }
                    n_draft = clamped;
                }
                io_step_k_planned[sid]   = n_draft;
                io_step_pruned_prob[sid] = -1.0f;
                io_last_verified[sid]    = 0;
                if (n_draft <= 0) {
                    continue;
                }
            }

            pending_slot ps;
            ps.sid     = sid;
            ps.n_draft = n_draft;
            ps.use_io  = use_io_adapt;
            ps.inp.anc_tok    = dp.id_last;
            ps.inp.anc_pos    = dp.n_past;
            ps.inp.seq_id     = (llama_seq_id) sid;
            ps.inp.valid_prev = st.valid_prev;
            ps.inp.h_prev     = st.valid_prev ? st.h_prev.data() : nullptr;
            ps.inp.aux_prev   = st.valid_prev ? st.aux_prev.data() : nullptr;
            ps.inp.gdn_bnd_34 = st.gdn_bnd_34.data();
            ps.inp.gdn_bnd_38 = st.gdn_bnd_38.data();
            for (int k = 0; k < 3; ++k) {
                ps.inp.gdn_bnd_valid[k] = st.gdn_bnd_valid[k];
            }
            ps.inp.qsa_n_kv = st.qsa_n_kv;
            if (st.qsa_n_kv > 0) {
                for (size_t li = 0; li < qsa_lids.size(); ++li) {
                    ps.inp.qsa_sel_slots[li] = st.qsa_sel_slots[li].data();
                }
            }
            ps.inp.use_ext_clsm  = false;
            ps.inp.tail_steps    = -1; // default (or LLAMA_DSPINE_TAIL_STEPS env override)
            ps.inp.pass1_topk    = -1; // default (or LLAMA_DSPINE_TOPK_CAND env override)
            ps.inp.no_bridge     = false;
            ps.inp.capture_debug = false;
            pending.push_back(ps);
        }

        if (pending.empty()) {
            return;
        }

        auto apply_conf_and_store = [&](size_t sid, int32_t n_draft, const llama_token * toks, int32_t n_out, const float * valid_probs) {
            if (n_out <= 0) {
                return;
            }
            auto & dp = dparams[sid];
            const float obs_p_geo = (io_adapt_state[sid].acc_samples >= 3u)
                    ? io_adapt_state[sid].p_geo()
                    : -1.0f;
            const bool gate_bypassed = (conf_cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_AUTO) &&
                    !conf_gate_state[sid].should_apply(conf_cfg);
            const float coupled_row_cost = common_speculative_coupled_row_cost_ratio(
                    conf_cfg.row_cost_ratio, conf_cfg.row_cost_explicit,
                    io_adapt_cfg, io_adapt_state[sid], std::max<int32_t>(0, (int32_t) dp.n_past));
            const int32_t n_take = common_speculative_dspine_conf_truncate(
                    conf_cfg, valid_probs, n_out, n_draft, obs_p_geo, &conf_gate_state[sid],
                    coupled_row_cost);
            if (valid_probs != nullptr && n_take >= 0 && n_take < n_out) {
                const float p_cut = valid_probs[n_take];
                if (std::isfinite(p_cut)) {
                    io_step_pruned_prob[sid] = std::min(1.0f, std::max(0.0f, p_cut));
                }
            }
            conf_stats.record(n_out, n_take, gate_bypassed);
            if (n_take > 0) {
                dp.result->assign(toks, toks + n_take);
            }
        };

        // Fastpath: single active slot routes directly to llama_dspine_draft_step() (zero overhead for B == 1).
        if (pending.size() == 1) {
            const auto & ps = pending[0];
            std::vector<llama_token> buf((size_t) num_proposals);
            const int64_t t_draft0 = ps.use_io ? ggml_time_us() : 0;
            const int32_t n_out = llama_dspine_draft_step(ctx_dft, &ps.inp, buf.data(), ps.n_draft);
            if (ps.use_io && t_draft0 > 0) {
                io_step_draft_ms[ps.sid] = std::max(0.0f, (float) (ggml_time_us() - t_draft0) / 1000.0f);
            }
            if (n_out > 0) {
                size_t n_probs = 0;
                const float * probs = llama_dspine_get_last_probs(ctx_dft, &n_probs);
                const float * valid_probs = (probs != nullptr && n_probs >= (size_t) n_out) ? probs : nullptr;
                apply_conf_and_store(ps.sid, ps.n_draft, buf.data(), n_out, valid_probs);
            }
            return;
        }

        // Batched multi-sequence path: execute all active slots in ONE batched ggml graph.
        const int32_t n_active = (int32_t) pending.size();
        std::vector<llama_dspine_step_input> inps((size_t) n_active);
        std::vector<llama_token>             tok_storage((size_t) n_active * (size_t) num_proposals);
        std::vector<float>                   prob_storage((size_t) n_active * (size_t) num_proposals, 1.0f);
        std::vector<llama_token *>           tok_ptrs((size_t) n_active);
        std::vector<float *>                 prob_ptrs((size_t) n_active);
        std::vector<int32_t>                 max_outs((size_t) n_active);
        std::vector<int32_t>                 out_counts((size_t) n_active, 0);

        for (int32_t i = 0; i < n_active; ++i) {
            inps[i]      = pending[i].inp;
            tok_ptrs[i]  = tok_storage.data()  + (size_t) i * (size_t) num_proposals;
            prob_ptrs[i] = prob_storage.data() + (size_t) i * (size_t) num_proposals;
            max_outs[i]  = pending[i].n_draft;
        }

        const int32_t rc = llama_dspine_draft_batch(
                ctx_dft, n_active, inps.data(), tok_ptrs.data(), max_outs.data(), out_counts.data(), prob_ptrs.data());
        if (rc == n_active) {
            for (int32_t i = 0; i < n_active; ++i) {
                apply_conf_and_store(pending[i].sid, pending[i].n_draft, tok_ptrs[i], out_counts[i], prob_ptrs[i]);
            }
        }
    }

    void set_verified(llama_seq_id seq_id, uint16_t n_verified) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified((int32_t) n_verified);
        } else {
            io_last_verified[seq_id] = (int32_t) n_verified;
        }
    }

    void draft_empty(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified(0);
            ngram_last_step[seq_id] = 0;
        }
        io_step_active[seq_id]      = 0;
        io_step_k_planned[seq_id]   = 0;
        io_step_pruned_prob[seq_id] = -1.0f;
        io_last_verified[seq_id]    = 0;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!is_other) {
            if (ngram_last_step[seq_id]) {
                ngram_state[seq_id].on_accept(ngram_cfg, (int32_t) n_accepted);
                ngram_last_step[seq_id] = 0;
            } else if (io_adapt_cfg.enabled && io_step_active[seq_id]) {
                llama_moe_io_telemetry io_after{};
                if (llama_moe_get_io_telemetry(params.ctx_tgt, &io_after)) {
                    const int64_t now_us = ggml_time_us();
                    common_speculative_io_adaptive_observation obs{};
                    obs.k_verified      = io_last_verified[seq_id];
                    obs.n_accepted      = (int32_t) n_accepted;
                    obs.step_ms         = (now_us > io_step_start_us[seq_id])
                            ? (float) (now_us - io_step_start_us[seq_id]) / 1000.0f
                            : 0.0f;
                    obs.d_unique        = std::max<int64_t>(0, io_after.total_unique - io_step_snap[seq_id].total_unique);
                    obs.d_miss          = std::max<int64_t>(0, io_after.total_miss   - io_step_snap[seq_id].total_miss);
                    obs.d_io_ms         = (io_after.total_wait_ns > io_step_snap[seq_id].total_wait_ns)
                            ? (float) (io_after.total_wait_ns - io_step_snap[seq_id].total_wait_ns) / 1e6f
                            : 0.0f;
                    obs.window_width    = io_after.window_width;
                    obs.window_max_rows = io_after.window_max_rows;
                    obs.draft_ms        = io_step_draft_ms[seq_id];
                    obs.n_kv            = io_step_n_kv[seq_id];
                    obs.k_planned       = io_step_k_planned[seq_id];
                    obs.pruned_pos_prob = io_step_pruned_prob[seq_id];
                    io_adapt_state[seq_id].observe(io_adapt_cfg, obs, io_step_caller_cap[seq_id]);
                } else if (io_last_verified[seq_id] > 0) {
                    io_adapt_state[seq_id].observe_acceptance_only(
                            io_last_verified[seq_id], (int32_t) n_accepted,
                            io_step_k_planned[seq_id], io_step_pruned_prob[seq_id]);
                }
            } else if (io_last_verified[seq_id] > 0) {
                // Multi-seq (--parallel >= 2) or non-MoE path: keep lightweight per-seq p_geo EMA live
                // so conf-cutoff bypass_p_geo continues to work.
                io_adapt_state[seq_id].observe_acceptance_only(
                        io_last_verified[seq_id], (int32_t) n_accepted,
                        io_step_k_planned[seq_id], io_step_pruned_prob[seq_id]);
            }
            io_step_active[seq_id]      = 0;
            io_step_k_planned[seq_id]   = 0;
            io_step_pruned_prob[seq_id] = -1.0f;
            io_last_verified[seq_id]    = 0;
            io_step_draft_ms[seq_id]    = 0.0f;
        }
    }

    void print_extra_stats() const override {
        if (conf_stats.n_calls > 0) {
            LOG_INF("statistics %16s: conf-cutoff calls=%" PRIu64 " trunc=%" PRIu64
                    " hit_bypass=%" PRIu64
                    " avg_k_in=%.2f avg_k_out=%.2f rows_saved=%.1f%%\n",
                    "draft-dspine",
                    conf_stats.n_calls, conf_stats.n_truncated,
                    conf_stats.n_hit_bypass,
                    conf_stats.avg_k_in(), conf_stats.avg_k_out(),
                    conf_stats.rows_saved_ratio() * 100.0);
        }
        if (io_adapt_cfg.enabled) {
            common_speculative_io_adaptive_stats agg{};
            for (const auto & st : io_adapt_state) {
                agg.add_from(st.stats);
            }
            if (agg.n_plans > 0) {
                const auto & s0 = io_adapt_state[0];
                LOG_INF("statistics %16s: io-adaptive plans=%" PRIu64 " updates=%" PRIu64
                        " avg_k=%.2f win_clamps=%" PRIu64 " contr=%" PRIu64 " exp=%" PRIu64
                        " hi_hit=%" PRIu64 " hit=%.1f%% miss1=%.1f t_miss=%.2fms t_base=%.1fms t_dft=%.1fms p_geo=%.2f\n",
                        "draft-dspine",
                        agg.n_plans, agg.n_updates,
                        agg.avg_k_planned(), agg.n_win_clamps, agg.n_contractions, agg.n_expansions,
                        agg.n_high_hit_keeps,
                        (1.0 - (double) s0.miss_rate_ema) * 100.0,
                        (double) s0.miss1_ema, (double) s0.t_miss_ema, (double) s0.t_base_ema,
                        (double) s0.t_draft_ms_ema,
                        (double) s0.p_geo());
            }
        }
        if (ngram_cfg.enabled) {
            common_speculative_ngram_stats agg{};
            for (const auto & st : ngram_state) {
                agg.add_from(st.stats);
            }
            if (agg.n_queries > 0) {
                LOG_INF("statistics %16s: ngram-prematch queries=%" PRIu64 " hits=%" PRIu64 " (%.1f%% skip, k0_hits=%" PRIu64 ") "
                        "draft=%" PRIu64 " acc=%" PRIu64 " (%.1f%%) cd_skips=%" PRIu64 " rej_sig=%" PRIu64
                        " long_skips=%" PRIu64 " np_skips=%" PRIu64 "\n",
                        "draft-dspine",
                        agg.n_queries, agg.n_hits, agg.hit_rate() * 100.0, agg.n_k0_hits,
                        agg.n_draft_tokens, agg.n_accepted_tokens, agg.accept_rate() * 100.0,
                        agg.n_cooldown_skips, agg.n_reject_sig_skips,
                        agg.n_long_ctx_skips + agg.n_ev_skips, agg.n_neural_preempt_skips);
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    // Per-seq draft length from the last draft() call, used in accept() to
    // roll back ctx_dft's recurrent state past the AR draft's redundant
    // pre-advancement before process() mirrored the verify batch.
    std::vector<uint16_t> last_n_drafted;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));

        LOG_INF("%s: adding speculative implementation 'draft-mtp'\n", __func__);
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        LOG_INF("%s: - gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n", __func__,
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    LOG_WRN("%s: backend offload failed for seq_id=%d; using CPU sampler\n", __func__, (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_pre_norm(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_pre_norm(ctx_dft, true, /*masked*/ true);

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        last_n_drafted.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        return process_rows(batch_in, nullptr);
    }

    bool process_rows(const llama_batch & batch_in, const int32_t * src_rows) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // remember the frist and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        common_batch_clear(batch);

        for (int k = 0; k < n_tokens; ++k) {
            common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, 0);
        }

        // shift the tgt embeddings to the right by one position
        // assumes that the tokens in the batch are sequential for each sequence
        // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
        //                                                       ^--- this is a problem
        // TODO:this is generally true, but would be nice to assert it
        {
            const float * h_tgt = llama_get_embeddings_pre_norm(ctx_tgt);
            if (src_rows == nullptr) {
                if (n_tokens > 1) {
                    std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (size_t) (n_tokens - 1));
                }
            } else {
                for (int32_t i = 1; i < n_tokens; ++i) {
                    const int32_t feat_row = src_rows[i - 1];
                    GGML_ASSERT(feat_row >= 0);
                    std::memcpy(batch.embd + (size_t) i * n_embd,
                            h_tgt + (size_t) feat_row * n_embd, row_bytes);
                }
            }
        }

        // fill the pending embeddings from a previous run
        auto set_h = [&](int idx, const float * h_row) {
            std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }

            set_h(i_batch_beg[seq_id], pending_h[seq_id].data());
        }

        const int32_t rc = llama_decode(ctx_dft, batch);
        if (rc != 0) {
            LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (pos=%d)\n", __func__, (int) rc, (int) batch_in.pos[0]);
            return false;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const int32_t batch_row = i_batch_beg[seq_id] + i;
                const int32_t feat_row  = src_rows ? src_rows[batch_row] : batch_row;
                GGML_ASSERT(feat_row >= 0);
                const float * h = llama_get_embeddings_pre_norm_ith(ctx_tgt, feat_row);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const float * h_row = nullptr;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);

            h_row = pending_h[seq_id].data();
            std::memcpy(batch.embd + n_embd*(batch.n_tokens - 1), h_row, row_bytes);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                h_row = llama_get_embeddings_pre_norm_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                std::memcpy(batch.embd + n_embd*(batch.n_tokens - 1), h_row, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d\n", __func__, i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }

            last_n_drafted[seq_id] = (uint16_t) dp.result->size();
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool need_embd() const override {
        return false;
    }

    bool need_embd_pre_norm() const override {
        return true;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config)
    {
        LOG_INF("%s: adding speculative implementation 'ngram-simple'\n", __func__);
        LOG_INF("%s: - size_n=%d, size_m=%d, min_hits=%d\n", __func__,
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, n_seq)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(this->type).c_str());
        LOG_INF("%s: - size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n", __func__,
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        LOG_INF("%s: adding speculative implementation 'ngram-mod'\n", __func__);
        LOG_INF("%s: - n_match=%d, n_max=%d, n_min=%d\n", __func__,
                this->params.n_match, this->params.n_max, this->params.n_min);
        LOG_INF("%s: - mod size=%zu (%.3f MB)\n", __func__,
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            LOG_WRN("%s: ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        LOG_WRN("%s: low acceptance streak (%d) - resetting ngram_mod\n", __func__, sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        LOG_INF("%s: adding speculative implementation 'ngram-cache'\n", __func__);
        LOG_INF("%s: - n_draft=%d, cache_static=%s, cache_dynamic=%s\n", __func__,
                n_draft,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

void common_speculative_validate_a4_models(const common_params_speculative & params,
        const struct llama_model * model_tgt, const struct llama_model * model_dft) {
    if (!params.a4_selected()) {
        return;
    }
    if (model_tgt == nullptr || model_dft == nullptr) {
        throw std::invalid_argument("G2-A4: target and draft models must be loaded before validation");
    }
    if (!llama_model_dflash_a4_supported(model_dft)) {
        throw std::invalid_argument("G2-A4: the draft model did not load DSpark Markov weights "
                "(a plain DFlash GGUF cannot run the pool chain)");
    }
    char arch_tgt[64] = {};
    if (llama_model_meta_val_str(model_tgt, "general.architecture", arch_tgt, sizeof(arch_tgt)) < 0 ||
        std::strcmp(arch_tgt, "qwen35moe") != 0) {
        throw std::invalid_argument(std::string("G2-A4: the aux head is only implemented for the "
                "qwen35moe target graph (target arch = ") + arch_tgt + ")");
    }
    const int32_t n_embd_tgt = llama_model_n_embd(model_tgt);
    const int32_t n_embd_dft = llama_model_n_embd(model_dft);
    if (n_embd_tgt != n_embd_dft) {
        throw std::invalid_argument("G2-A4: aux hidden needs draft n_embd == target n_embd (" +
                std::to_string(n_embd_dft) + " != " + std::to_string(n_embd_tgt) + ")");
    }
    const int32_t n_vocab_tgt = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
    const int32_t n_vocab_dft = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
    if (n_vocab_tgt != n_vocab_dft) {
        throw std::invalid_argument("G2-A4: target and draft vocab sizes must be identical "
                "(the target pool ids are used verbatim in the draft gathers): " +
                std::to_string(n_vocab_tgt) + " != " + std::to_string(n_vocab_dft));
    }
    const int32_t * target_layer_ids = llama_model_target_layer_ids(model_dft);
    const uint32_t target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
    if (target_layer_ids == nullptr || target_layer_ids_n == 0) {
        throw std::invalid_argument("G2-A4: the draft model has no target_layer_ids metadata");
    }
    const int32_t n_layer_tgt = common_a4_target_layer_limit(model_tgt);
    for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
        const int32_t id = target_layer_ids[k];
        if (id < 0 || id >= n_layer_tgt) {
            throw std::invalid_argument("G2-A4: draft target_layer_ids[" + std::to_string(k) +
                    "]=" + std::to_string(id) + " is outside target layer range [0, " +
                    std::to_string(n_layer_tgt) + ") - the draft does not match this target");
        }
    }
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE:  return "draft-dspine";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}
// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_model_path = !params.draft.mparams.path.empty();

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp    = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    && params.draft.ctx_dft != nullptr;
        bool has_draft_dflash = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dspark = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dspine = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE)) && params.draft.ctx_dft != nullptr;

        if (params.draft.ctx_dft != nullptr &&
            llama_model_is_dspine(llama_get_model(params.draft.ctx_dft))) {
            const bool had_other_draft = has_draft_simple || has_draft_dflash || has_draft_dspark ||
                                         has_draft_eagle3 || has_draft_mtp;
            if (!has_draft_dspine && had_other_draft) {
                LOG_WRN("%s: draft model is a DSpine2 GGUF; overriding mismatched draft speculative type(s) with 'draft-dspine'\n",
                        __func__);
            } else if (has_draft_dspine && had_other_draft) {
                LOG_WRN("%s: draft model is a DSpine2 GGUF; clearing mutually exclusive draft speculative type(s) alongside 'draft-dspine'\n",
                        __func__);
            }
            has_draft_dspine = true;
            has_draft_simple = false;
            has_draft_dflash = false;
            has_draft_dspark = false;
            has_draft_eagle3 = false;
            has_draft_mtp    = false;
        }

        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 12);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            if (!has_draft_model_path) {
                LOG_WRN("%s: draft model is not specified - cannot use 'draft' type\n", __func__);
                has_draft_simple = false;
            }
        } else if (has_draft_model_path && !has_draft_mtp && !has_draft_eagle3 &&
                   !has_draft_dflash && !has_draft_dspark && !has_draft_dspine) {
            LOG_WRN("%s: draft model is specified but 'draft' speculative type is not explicitly enabled - enabling it\n", __func__);
            has_draft_simple = true;
        }

        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_draft_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
        if (has_draft_dflash) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params));
        }
        if (has_draft_dspark) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params));
        }
        if (has_draft_dspine) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dspine>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s: no implementations specified for speculative decoding\n", __func__);
        return nullptr;
    }

    const auto ddtree_cfg = common_speculative_resolve_ddtree_config(params.draft);
    if (ddtree_cfg.enabled) {
        const llama_model * model_tgt = params.draft.ctx_tgt ? llama_get_model(params.draft.ctx_tgt) : nullptr;
        if (common_speculative_ddtree_supported(model_tgt, params.draft.ctx_tgt, ddtree_cfg.effective_max_rows())) {
            LOG_INF("%s: Conditional Dynamic DDTree enabled: max_rows=%d, temp=%.2f, top_k=%d\n",
                    __func__, ddtree_cfg.effective_max_rows(), (double) ddtree_cfg.effective_temp(),
                    ddtree_cfg.effective_top_k());
        } else {
            LOG_WRN("%s: LLAMA_SPEC_DDTREE=1 requested, but target context does not satisfy DDTree "
                    "verification requirements (m <= 8 with n_rs_seq >= %d for hybrid/recurrent models, "
                    "or n_seq_max >= 1 for full-attention models); keeping lossless chain verification\n",
                    __func__, std::max<int32_t>(1, ddtree_cfg.effective_max_rows() - 1));
        }
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr)
    };

    return result;
}

common_speculative_ddtree_config common_speculative_resolve_ddtree_config(
        const common_params_speculative_draft & params) {
    common_speculative_ddtree_config cfg{};
    cfg.enabled  = params.ddtree_enabled;
    cfg.max_rows = params.ddtree_max_rows;
    cfg.temp     = params.ddtree_temp;
    cfg.top_k    = params.ddtree_top_k;
    return common_speculative_ddtree_apply_env(cfg);
}

common_speculative_adaptive_len_config common_speculative_resolve_adaptive_len_config() {
    common_speculative_adaptive_len_config cfg{};
    return common_speculative_adaptive_len_apply_env(cfg);
}

common_speculative_io_adaptive_config common_speculative_resolve_io_adaptive_config() {
    common_speculative_io_adaptive_config cfg{};
    return common_speculative_io_adaptive_apply_env(cfg);
}

common_speculative_ngram_config common_speculative_resolve_ngram_prematch_config() {
    common_speculative_ngram_config cfg{};
    return common_speculative_ngram_apply_env(cfg);
}

bool common_speculative_ddtree_supported(
        const struct llama_model * model_tgt,
        const struct llama_context * ctx_tgt,
        int32_t max_rows) {
    return common_speculative_ddtree::can_use_single_seq_tree(model_tgt, ctx_tgt, max_rows) ||
           common_speculative_ddtree::can_use_unified_kv_tree(model_tgt, ctx_tgt, max_rows);
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

static std::atomic<int> g_test_fail_process_skip{0};
static std::atomic<int> g_test_fail_process_count{0};

void common_speculative_set_test_fail_process_count(int count, int skip) {
    g_test_fail_process_skip.store(std::max(0, skip), std::memory_order_release);
    g_test_fail_process_count.store(std::max(0, count), std::memory_order_release);
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    return common_speculative_process_rows(spec, batch, nullptr);
}

bool common_speculative_process_rows(
        common_speculative * spec,
        const llama_batch  & batch,
        const int32_t      * src_rows) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    if (g_test_fail_process_count.load(std::memory_order_acquire) > 0) {
        int skip_rem = g_test_fail_process_skip.load(std::memory_order_acquire);
        bool skipped = false;
        while (skip_rem > 0) {
            if (g_test_fail_process_skip.compare_exchange_weak(
                    skip_rem, skip_rem - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                skipped = true;
                break;
            }
        }
        if (!skipped) {
            int fail_rem = g_test_fail_process_count.load(std::memory_order_acquire);
            while (fail_rem > 0) {
                if (g_test_fail_process_count.compare_exchange_weak(
                        fail_rem, fail_rem - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return false;
                }
            }
        }
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_process_us, !impl->gen_perf);
        result = result && impl->process_rows(batch, src_rows);
        impl->n_call_process++;
    }

    return result;
}

void common_speculative_ddtree_record_branch_win(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->record_ddtree_branch_win();
    }
}

bool common_speculative_can_defer_process(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (!impl->can_defer_process()) {
            return false;
        }
    }
    return true;
}

bool common_speculative_need_embd(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_need_embd_pre_norm(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_pre_norm()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.result == nullptr) {
                dp.drafting = false;
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        LOG_DBG("%s: truncating draft to %d tokens\n", __func__, dp.n_max);
                        if (dp.ddtree_result != nullptr && dp.ddtree_result->n_leaves() > 1) {
                            // Never silently truncate a branching tree's flat token list; fall back to primary chain.
                            result = dp.ddtree_result->extract_primary_chain();
                            dp.ddtree_result->clear();
                        }
                        if ((int) result.size() > dp.n_max) {
                            result.resize(dp.n_max);
                        }
                    }
                }

                // report the post-wrapper count; callers may truncate further (budget) and call
                // common_speculative_set_verified() again before accept()
                impl->set_verified(seq_id, (uint16_t) result.size());

                if (!result.empty()) {
                    LOG_DBG("%s: called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", __func__,
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            } else if (dp.drafting && result.empty()) {
                impl->draft_empty(seq_id);
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_set_verified(common_speculative * spec, llama_seq_id seq_id, uint16_t n_verified) {
    common_speculative_impl * impl = spec->impl_last[seq_id];
    if (impl != nullptr) {
        impl->set_verified(seq_id, n_verified);
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
            if (impl->n_call_process > 0) {
                std::ostringstream poss;
                poss << std::fixed << std::setprecision(3) << impl->t_process_us / 1000.0;
                str_perf += ", proc(" + std::to_string(impl->n_call_process) + ") = " + poss.str() + " ms";
            }
        } else {
            str_perf = "";
        }

        LOG_INF("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());
        impl->print_extra_stats();
    }
}
