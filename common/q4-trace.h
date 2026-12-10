#pragma once

#include <cstddef>
#include <cstdint>

// Device-reachable accounting for the Qwen4 rollback experiments.
//
// Enabled only when LLAMA_Q4_TRACE is set to a non-empty value other than "0".
// The legacy LLAMA_Q4_CKPT_TRACE switch keeps working for checkpoint lines.
// Every event is written to logcat (tag "Qwen4Trace") on Android and to stderr
// on all platforms; with the switch off, this module does not touch the normal
// decode path.
namespace q4trace {

bool enabled();
bool ckpt_enabled();
void init_from_env();

void target_graph(const char * phase, int n_tokens, int n_rs_seq, bool recompute, int ret, int64_t wall_us);
void draft_call(int n_draft, int n_rs_seq);
void ckpt_update(size_t bytes, int64_t us, int n_rs_seq);
void ckpt_load(size_t bytes, int64_t us, int n_rs_seq);
void summary(const char * where);

} // namespace q4trace
