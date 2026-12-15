#pragma once

struct llama_model;
struct llama_context;

// Runs the Qwen4 rollback logits probe on an already-loaded target context.
// The probe is a no-op unless LLAMA_Q4_PROBE is set.  It is called from
// server_context_impl::load_model() before start_loop(), so the normal App
// server loop still sees an empty sequence when it begins.
//
// Returns the number of probe cases attempted (0 when disabled or skipped),
// or -1 when the probe ran but hit an unrecoverable error.  Probe failures
// never fail model loading.
int q4_rs_probe_run(llama_model * model, llama_context * ctx, const char * model_path);
