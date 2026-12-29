#include "llama-context.h"
#include "llama-dflash-fused-plan.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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
        return nullptr;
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
        return nullptr;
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
        return nullptr;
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


void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value || cparams.embeddings_only;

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

namespace {

std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        // Embeddings occupy output rows even when no sample was requested.
        if (ubatch.wants_sampling(i)) {
            seq_to_row[ubatch.seq_id[i][0]] = row_offset + local;
        }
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

} // namespace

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
                LLAMA_LOG_ERROR("%s: unknown pooling type\n", __func__);
            } break;
    }
}

void llama_context::decode_extract_pre_norm(ggml_tensor * t_h_pre_norm, const llama_ubatch & ubatch,
        int64_t n_outputs_prev, int64_t n_tokens_prev, int64_t n_outputs) {
    // extract pre-norm embeddings (hidden state before the final output norm)
    // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
    const auto & hparams = model.hparams;
    const bool masked    = cparams.embeddings_pre_norm_masked;
    const auto pn_slice  = llama_dflash::compute_pre_norm_slice(
            masked, (int32_t) ubatch.n_tokens, dflash_fused_inject_n,
            n_tokens_prev, n_outputs_prev, n_outputs);
    const int64_t n_rows = pn_slice.n_rows;
    const int64_t offset = pn_slice.offset;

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

    bool has_logits        = !cparams.embeddings_only && model.arch != LLM_ARCH_DSPINE &&
                             !(model.arch == LLM_ARCH_DFLASH &&
                               model.dspark_markov_w1 != nullptr &&
                               model.dflash_shortlist_ids != nullptr) &&
                             !(model.arch == LLM_ARCH_QWEN3 && model.output == nullptr);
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
            LLAMA_LOG_ERROR("%s: output layer input buffer not allocated for layer %u\n", __func__, il);
            return;
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            LLAMA_LOG_ERROR("%s: layer input tensor not found for layer %u\n", __func__, il);
            return;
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
    const int32_t pos_offset = res->dflash_sel_pos_offset;
    const int32_t block_size = res->dflash_sel_block_size;
    const auto sel_layout = llama_dflash::compute_selector_layout(
            (int32_t) ubatch.n_tokens, dflash_fused_inject_n, n_blocks, pos_offset, block_size);
    if (top_k <= 0 || rank <= 0 || !sel_layout.valid) {
        dflash_sel.valid = false;
        return false;
    }

    const int32_t sel_per_block = sel_layout.sel_per_block;
    const int32_t n_sel_tokens  = sel_layout.n_sel_tokens;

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

