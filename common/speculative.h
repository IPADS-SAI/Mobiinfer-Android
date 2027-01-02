#pragma once

#include "llama.h"
#include "common.h"
#include "speculative-adaptive.h"
#include "speculative-ddtree.h"
#include "speculative-ngram.h"

struct common_speculative;

// Resolve effective Conditional Dynamic DDTree config from draft params + LLAMA_SPEC_DDTREE* env vars.
common_speculative_ddtree_config common_speculative_resolve_ddtree_config(
        const common_params_speculative_draft & params);

// Resolve effective intra-step Entropy-Adaptive Verification Length config from LLAMA_SPEC_ADAPTIVE_LEN* env vars.
common_speculative_adaptive_len_config common_speculative_resolve_adaptive_len_config();

// Resolve effective MoE I/O-Aware Adaptive Speculative Depth (n_max) config from LLAMA_SPEC_IO_ADAPTIVE* env vars.
common_speculative_io_adaptive_config common_speculative_resolve_io_adaptive_config();

// Resolve effective Zero-Cost Prompt N-gram Pre-Matcher config from LLAMA_SPEC_NGRAM_PREMATCH* env vars.
common_speculative_ngram_config common_speculative_resolve_ngram_prematch_config();

// True iff the target model + context can safely execute Stage-1 unified-KV DDTree verification
// (full-attention / non-recurrent, non-hybrid architecture with sufficient n_seq_max).
bool common_speculative_ddtree_supported(
        const struct llama_model * model_tgt,
        const struct llama_context * ctx_tgt,
        int32_t max_rows);

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// Validate an A4 (DSpark) target/draft model pair before creating the draft context. The draft
// context reserve graph already links target token embeddings into the draft Q/K/V weights, so a
// hidden-width/arch mismatch must be rejected here rather than as a ggml dimension assert.
void common_speculative_validate_a4_models(const common_params_speculative & params,
        const struct llama_model * model_tgt, const struct llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   n_past  = 0;
    llama_token id_last = LLAMA_TOKEN_NULL;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt = nullptr;

    // the generated draft from the last _draft() call
    llama_tokens * result = nullptr;

    // optional per-step confidence cutoff override (< 0.0f uses static params.p_min)
    float p_min = -1.0f;

    // optional effective resident MoE window width in slots (<= 0 = unknown / non-MoE)
    int32_t eff_window_slots = -1;

    // true when elastic chunk paging has shrunk the window below its full budget under pressure
    bool window_pressure_shrunk = false;

    // optional DDTree output: when non-null and DDTree is enabled + supported on ctx_tgt,
    // populated by draft() when the expanded tree has n_leaves() > 1 (genuine branching tree).
    // When n_leaves() == 1 (pure chain), draft() leaves ddtree_result empty and writes the chain
    // directly into *result so callers take the zero-overhead linear verify fast path.
    common_speculative_ddtree * ddtree_result = nullptr;

    // When true (e.g., greedy decoding temp <= 0 or an explicit non-default RNG seed),
    // speculative depth controllers avoid branching on wall-clock timing or mutable
    // cross-request MoE slot-cache miss counters so repeated identical requests execute
    // identical verify batch sizes (B = k + 1) and produce bit-identical greedy outputs.
    bool deterministic = false;

    // Enable the duplex DSpark confidence policy for this draft request.
    bool duplex_first_row_p_min_cal = false;

    // Output: at least one DSpark attempt rejected its first confidence row.
    // Reset by common_speculative_draft; meaningful to callers only for empty results.
    bool first_row_confidence_rejected = false;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// Finish pending draft KV updates before reusing this sequence. A failed
// update invalidates the paired prefix for this slot.
bool common_speculative_finish(common_speculative * spec, llama_seq_id seq_id);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const llama_batch & batch);

// process a gathered subset of rows from the most recent target llama_decode() batch
// (e.g., winning DDTree path rows mapped via src_rows[0 .. batch.n_tokens - 1]).
bool common_speculative_process_rows(
        common_speculative * spec,
        const llama_batch  & batch,
        const int32_t      * src_rows);

// Test-only hook: after skipping `skip` calls, force the next `count` calls to
// common_speculative_process[_rows]() to fail immediately (0 disables injection).
void common_speculative_set_test_fail_process_count(int count, int skip = 0);

// Test-only hook: after skipping `skip` calls, force the next `count` calls to
// common_speculative_finish() to fail immediately (0 disables injection).
void common_speculative_set_test_fail_finish_count(int count, int skip = 0);

// record a non-primary DDTree branch win for statistics reporting
void common_speculative_ddtree_record_branch_win(common_speculative * spec);

// true if every active speculative implementation supports deferring process() until
// after target verify sampling so only the accepted prefix rows are encoded/injected.
bool common_speculative_can_defer_process(const common_speculative * spec);

// true if any implementation consumes full target logits after sampling
bool common_speculative_need_target_logits(const common_speculative * spec);

// true if any implementation requires target post-norm embeddings to be extracted
bool common_speculative_need_embd(common_speculative * spec);

// true if any implementation requires target pre-norm embeddings to be extracted
bool common_speculative_need_embd_pre_norm(common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);
// Record the number of proposals actually sent to the verifier after all caller-side truncation.
// Must be called before common_speculative_accept(); A4 uses it for stats and pool admission.
void common_speculative_set_verified(common_speculative * spec, llama_seq_id, uint16_t n_verified);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;
