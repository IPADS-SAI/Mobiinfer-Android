#include <cmath>
#include "speculative-internal.h"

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

std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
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

// Layers actually executed by the ordinary qwen35moe verify graph. NextN/MTP tail blocks are
// loaded as extra decoder blocks but skipped in the main pass, so a DSpark target_layer_ids entry
// pointing at them must be rejected even though it is inside llama_model_n_layer().
int32_t common_a4_target_layer_limit(const llama_model * model_tgt) {
    char arch[64] = {};
    if (llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) < 0) {
        return 0;
    }
    const std::string key = std::string(arch) + ".nextn_predict_layers";
    char buf[32] = {};
    int32_t nextn = 0;
    if (llama_model_meta_val_str(model_tgt, key.c_str(), buf, sizeof(buf)) >= 0) {
        int32_t parsed = 0;
        if (common_runtime_config::parse_i32_env(buf, parsed)) {
            nextn = parsed;
        }
    }
    int32_t n_layer = llama_model_n_layer(model_tgt);
    if (nextn > 0 && nextn < n_layer) {
        n_layer -= nextn;
    }
    return n_layer;
}

// true if any device of the model is the Hexagon/HTP backend (device names are "HTP0", ...).
bool common_speculative_model_is_htp(const llama_model * model) {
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

// Safe maximum context length (positions [0, limit)) supported by a draft context.
// Combines draft context capacity, draft model n_ctx_train, and optional LLAMA_DRAFT_MAX_CTX.
int32_t common_speculative_draft_safe_ctx(const llama_context * ctx_dft) {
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

// Maximum tokens per llama_decode(ctx_dft, ...) call.
// Respects both llama_n_batch(ctx_dft) and llama_n_ubatch(ctx_dft) so neither
// GGML_ASSERT(n_tokens_all <= cparams.n_batch) nor the non-causal n_ubatch check can fire.
int32_t common_speculative_draft_max_chunk(const llama_context * ctx_dft) {
    if (ctx_dft == nullptr) {
        return 0;
    }
    const uint32_t n_batch = llama_n_batch(ctx_dft);
    if (n_batch == 0) {
        return 0;
    }
    const uint32_t n_ubatch = llama_n_ubatch(ctx_dft);
    const uint32_t cap = (n_ubatch > 0 && n_ubatch < n_batch) ? n_ubatch : n_batch;
    return (cap > (uint32_t) std::numeric_limits<int32_t>::max())
        ? std::numeric_limits<int32_t>::max()
        : (int32_t) cap;
}

bool common_speculative_rope_uses_4d_pos(enum llama_rope_type rope_type) {
    return rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE;
}

void common_speculative_repack_4d_pos_chunk(
        const llama_pos * src_pos, int32_t total_tokens,
        int32_t offset, int32_t n_chunk, llama_pos * dst_pos) {
    if (src_pos == nullptr || dst_pos == nullptr || total_tokens <= 0 || offset < 0 || n_chunk <= 0 ||
        offset > total_tokens - n_chunk) {
        return;
    }
    for (int32_t axis = 0; axis < 4; ++axis) {
        std::memcpy(
                dst_pos + (size_t) axis * (size_t) n_chunk,
                src_pos + (size_t) axis * (size_t) total_tokens + (size_t) offset,
                (size_t) n_chunk * sizeof(llama_pos));
    }
}

// Decode `batch_in` on `ctx_dft` in chunks of at most `common_speculative_draft_max_chunk(ctx_dft)` tokens.
// Returns 0 on success, or the first non-zero error code returned by `llama_decode()` (or -1 on invalid args).
int common_speculative_decode_batch_chunked(llama_context * ctx_dft, const llama_batch & batch_in) {
    if (batch_in.n_tokens <= 0) {
        return 0;
    }
    if (ctx_dft == nullptr) {
        return -1;
    }

    const int32_t max_chunk = common_speculative_draft_max_chunk(ctx_dft);
    if (max_chunk <= 0) {
        LOG_ERR("%s: invalid draft batch capacity (n_batch=%u, n_ubatch=%u)\n",
                __func__, llama_n_batch(ctx_dft), llama_n_ubatch(ctx_dft));
        return -1;
    }

    if (batch_in.n_tokens <= max_chunk) {
        return llama_decode(ctx_dft, batch_in);
    }

    const llama_model * model_dft = llama_get_model(ctx_dft);
    const bool has_embd     = (batch_in.embd != nullptr);
    const bool is_embd_only = has_embd && (batch_in.token == nullptr);
    const int32_t n_embd_inp = (has_embd && model_dft != nullptr) ? llama_model_n_embd_inp(model_dft) : 0;
    if (has_embd && n_embd_inp <= 0) {
        LOG_ERR("%s: cannot chunk embedding batch with invalid draft n_embd_inp=%d\n",
                __func__, n_embd_inp);
        return -1;
    }
    const llama_rope_type rope_type = model_dft != nullptr ? llama_model_rope_type(model_dft) : LLAMA_ROPE_TYPE_NONE;
    const bool is_mrope_embd = is_embd_only && batch_in.pos != nullptr &&
        common_speculative_rope_uses_4d_pos(rope_type);
    std::vector<llama_pos> mrope_pos;
    if (is_mrope_embd) {
        mrope_pos.resize((size_t) 4 * (size_t) max_chunk);
    }

    for (int32_t offset = 0; offset < batch_in.n_tokens; offset += max_chunk) {
        const int32_t n_chunk = std::min(max_chunk, batch_in.n_tokens - offset);
        llama_pos * chunk_pos = batch_in.pos ? (batch_in.pos + offset) : nullptr;
        if (is_mrope_embd) {
            common_speculative_repack_4d_pos_chunk(
                    batch_in.pos, batch_in.n_tokens, offset, n_chunk, mrope_pos.data());
            chunk_pos = mrope_pos.data();
        }

        llama_batch chunk = {
            /* .n_tokens = */ n_chunk,
            /* .token    = */ batch_in.token    ? (batch_in.token    + offset) : nullptr,
            /* .embd     = */ has_embd          ? (batch_in.embd     + (size_t) offset * (size_t) n_embd_inp) : nullptr,
            /* .pos      = */ chunk_pos,
            /* .n_seq_id = */ batch_in.n_seq_id ? (batch_in.n_seq_id + offset) : nullptr,
            /* .seq_id   = */ batch_in.seq_id   ? (batch_in.seq_id   + offset) : nullptr,
            /* .logits   = */ batch_in.logits   ? (batch_in.logits   + offset) : nullptr,
        };
        const int ret = llama_decode(ctx_dft, chunk);
        if (ret != 0) {
            return ret;
        }
    }

    return 0;
}

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;
    int32_t     batch_cap = 0;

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

        batch_cap = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(batch_cap, 0, 1);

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
            // Mixed token batch: filter out suspended sequences while preserving all active seq_ids per token,
            // flushing in chunks of at most max_chunk tokens so ctx_dft never exceeds n_batch/n_ubatch.
            const int32_t max_chunk = common_speculative_draft_max_chunk(ctx_dft);
            if (max_chunk <= 0) {
                LOG_WRN("%s: invalid draft batch capacity (n_batch=%u, n_ubatch=%u); suspending active draft seqs\n",
                        __func__, llama_n_batch(ctx_dft), llama_n_ubatch(ctx_dft));
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (active_seqs[seq_id]) {
                        ctx_guard_suspended[seq_id] = true;
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
                return true;
            }
            const int32_t filtered_cap = std::min(batch_in.n_tokens, max_chunk);
            llama_batch filtered = llama_batch_init(filtered_cap, 0, max_seq_per_tok);
            std::vector<llama_seq_id> keep_seqs;
            keep_seqs.reserve((size_t) max_seq_per_tok);
            int ret = 0;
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
                if (filtered.n_tokens == filtered_cap) {
                    ret = llama_decode(ctx_dft, filtered);
                    common_batch_clear(filtered);
                    if (ret != 0) {
                        break;
                    }
                }
            }
            if (ret == 0 && filtered.n_tokens > 0) {
                ret = llama_decode(ctx_dft, filtered);
            }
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

        const int ret = common_speculative_decode_batch_chunked(ctx_dft, batch_in);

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
        const int32_t capacity = std::min(batch_cap, common_speculative_draft_max_chunk(params.ctx_dft));
        common_speculative_for_draft_groups(dparams, capacity, [&](llama_seq_id first, llama_seq_id end) {
            draft_group(dparams, first, end);
        });
    }

    void draft_group(common_speculative_draft_params_vec & dparams, llama_seq_id first, llama_seq_id end) {
        auto & ctx_dft = params.ctx_dft;
        const int32_t safe_ctx = common_speculative_draft_safe_ctx(ctx_dft);

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(end - first);
        std::vector<std::vector<float>> draft_probs;
        if (adapt_len_cfg.enabled) {
            draft_probs.resize(end - first);
        }

        for (llama_seq_id seq_id = first; seq_id < end; ++seq_id) {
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
            drafting[seq_id - first] = true;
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

            for (llama_seq_id seq_id = first; seq_id < end; ++seq_id) {
                if (!drafting[seq_id - first]) {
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
                    drafting[seq_id - first] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                if (adapt_len_cfg.enabled) {
                    draft_probs[seq_id - first].push_back(cur_p->data[0].p);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id - first] = false;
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

        for (llama_seq_id seq_id = first; seq_id < end; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (adapt_len_cfg.enabled && !ngram_last_step[seq_id] && !dp.result->empty() &&
                draft_probs[seq_id - first].size() == dp.result->size()) {
                const int32_t req_draft = dp.n_max > 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
                const auto dec = common_speculative_adaptive_len_select(
                        adapt_len_cfg, draft_probs[seq_id - first].data(),
                        static_cast<int32_t>(draft_probs[seq_id - first].size()), req_draft,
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
        common_speculative_print_adaptive_len_stats("draft-simple", adapt_len_cfg, adapt_len_stats);
        common_speculative_print_ngram_stats("draft-simple", ngram_cfg, ngram_state, /*include_neural_preempt=*/false);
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
    int32_t     batch_cap = 0;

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
        batch_cap = n_b;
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
        if (n_ubatch_dft <= 0) {
            LOG_ERR("%s: invalid draft n_ubatch=%d\n", __func__, n_ubatch_dft);
            return false;
        }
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
        const int32_t max_chunk = std::min(batch_cap, common_speculative_draft_max_chunk(ctx_dft));
        if (max_chunk <= 0) {
            LOG_ERR("%s: invalid draft batch capacity (n_batch=%u, n_ubatch=%u)\n",
                    __func__, llama_n_batch(ctx_dft), llama_n_ubatch(ctx_dft));
            return false;
        }

        common_batch_clear(batch);

        auto flush_decode = [&]() -> bool {
            if (batch.n_tokens <= 0) {
                return true;
            }
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, first_pos=%d)\n",
                        __func__, rc, (int) batch.n_tokens, (int) batch.pos[0]);
                common_batch_clear(batch);
                return false;
            }
            common_batch_clear(batch);
            return true;
        };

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
                    if (batch.n_tokens >= max_chunk && !flush_decode()) {
                        return false;
                    }
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                if (batch.n_tokens >= max_chunk && !flush_decode()) {
                    return false;
                }
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }
        }

        if (!flush_decode()) {
            return false;
        }

        // refresh deferred state only after all decoder chunks succeed
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        const int32_t capacity = std::min(batch_cap, common_speculative_draft_max_chunk(params.ctx_dft));
        common_speculative_for_draft_groups(dparams, capacity, [&](llama_seq_id first, llama_seq_id end) {
            draft_group(dparams, first, end);
        });
    }

    void draft_group(common_speculative_draft_params_vec & dparams, llama_seq_id first, llama_seq_id end) {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(end - first);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = first; seq_id < end; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id - first] = true;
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

            for (llama_seq_id seq_id = first; seq_id < end; ++seq_id) {
                if (!drafting[seq_id - first]) {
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
                    drafting[seq_id - first] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id - first] = false;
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

        for (llama_seq_id seq_id = first; seq_id < end; ++seq_id) {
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
        , verbose(common_runtime_config::raw_env("LLAMA_TRACE") != nullptr) {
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
                impls.push_back(common_speculative_make_draft_mtp(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(common_speculative_make_draft_dflash(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(common_speculative_make_draft_dflash(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE: {
                impls.push_back(common_speculative_make_draft_dspine(config.params, n_seq));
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

static std::atomic<int> g_test_fail_finish_skip{0};
static std::atomic<int> g_test_fail_finish_count{0};

void common_speculative_set_test_fail_finish_count(int count, int skip) {
    g_test_fail_finish_skip.store(std::max(0, skip), std::memory_order_release);
    g_test_fail_finish_count.store(std::max(0, count), std::memory_order_release);
}

bool common_speculative_finish(common_speculative * spec, llama_seq_id seq_id) {
    if (spec != nullptr) {
        if (g_test_fail_finish_count.load(std::memory_order_acquire) > 0) {
            int skip_rem = g_test_fail_finish_skip.load(std::memory_order_acquire);
            bool skipped = false;
            while (skip_rem > 0) {
                if (g_test_fail_finish_skip.compare_exchange_weak(
                        skip_rem, skip_rem - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    skipped = true;
                    break;
                }
            }
            if (!skipped) {
                int rem = g_test_fail_finish_count.load(std::memory_order_acquire);
                while (rem > 0) {
                    if (g_test_fail_finish_count.compare_exchange_weak(
                            rem, rem - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                        return false;
                    }
                }
            }
        }
        for (auto & impl : spec->impls) {
            if (!impl->finish(seq_id)) {
                return false;
            }
        }
    }
    return true;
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

bool common_speculative_need_target_logits(const common_speculative * spec) {
    return spec && std::any_of(spec->impls.begin(), spec->impls.end(),
                               [](const auto & impl) { return impl->need_target_logits(); });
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
            dp.first_row_confidence_rejected = false;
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
