#pragma once

#include "llama.h"

#include <cstdlib>

// Returns true iff LLAMA_Q4_GREEDY_ARGMAX is explicitly set to "1".
inline bool server_greedy_argmax_env_enabled() {
    const char * v = std::getenv("LLAMA_Q4_GREEDY_ARGMAX");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Per-batch gating for device-side greedy argmax:
// Returns true ONLY when:
//   1. env_enabled is true (LLAMA_Q4_GREEDY_ARGMAX=1),
//   2. batch_is_embd is false and batch.n_tokens > 0,
//   3. at least one output row is requested in `batch`, AND
//   4. EVERY sequence ID attached to EVERY output row satisfies `is_seq_eligible(seq_id)`.
// Mixed batches (e.g. one greedy slot + one sampled/grammar/n_probs slot) return false
// so all slots receive full-vocab logits via the standard D2H path.
template <typename SeqEligibleFn>
inline bool server_batch_greedy_argmax_eligible(
        bool                env_enabled,
        bool                batch_is_embd,
        const llama_batch & batch,
        SeqEligibleFn    && is_seq_eligible) {
    if (!env_enabled || batch_is_embd || batch.n_tokens <= 0) {
        return false;
    }
    if (batch.n_seq_id == nullptr || batch.seq_id == nullptr) {
        return false;
    }
    int32_t n_output_rows = 0;
    for (int32_t r = 0; r < batch.n_tokens; ++r) {
        const bool is_output = batch.logits != nullptr
            ? (batch.logits[r] != 0)
            : (r == batch.n_tokens - 1);
        if (!is_output) {
            continue;
        }
        ++n_output_rows;
        const int32_t n_seq = batch.n_seq_id[r];
        if (n_seq <= 0 || batch.seq_id[r] == nullptr) {
            return false;
        }
        for (int32_t s = 0; s < n_seq; ++s) {
            if (!is_seq_eligible(batch.seq_id[r][s])) {
                return false;
            }
        }
    }
    return n_output_rows > 0;
}
