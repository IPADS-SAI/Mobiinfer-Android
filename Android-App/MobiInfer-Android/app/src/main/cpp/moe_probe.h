#pragma once

// Internal GGUF/bundle metadata probing, KV-type/thinking text parsing, and
// Android non-prime CPU affinity helpers extracted from moe_runtime.cpp.

#include "common.h"
#include "ggml.h"
#include "moe_memory.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>

namespace mobiinfer {

// Measure resident dense tensor bytes in a GGUF file (excluding external experts
// and unused trailing nextn_predict_layers).
int64_t probe_gguf_resident_dense_bytes(const std::string & model_path, bool has_external_experts);

struct DraftGgufMeta {
    std::string arch;
    int n_swa = 0;
    int dspine_block_size = 0;
};

// Probe architecture, sliding window (honoring LLAMA_DFLASH_SWA), and DSpine
// block size from a draft GGUF header without allocating tensors.
DraftGgufMeta probe_gguf_draft_meta(const std::string & draft_path);

// Probe manifest.json and layer_NNN.bin files inside an unpacked MoE experts
// directory, populating `probe`, `min_quant_group_layers`, and `qwen3_entries`.
std::string probe_experts_bundle(const std::string & experts_dir,
                                 MoeMemoryProbe & probe,
                                 int & min_quant_group_layers,
                                 nlohmann::json & qwen3_entries);

// Convert a resolved MoeKvType to its corresponding ggml_type for llama.cpp context/params.
inline ggml_type moe_kv_type_to_ggml(MoeKvType type) {
    switch (type) {
        case MoeKvType::Q8_0:  return GGML_TYPE_Q8_0;
        case MoeKvType::Q4_0:  return GGML_TYPE_Q4_0;
        case MoeKvType::TQ4_0: return GGML_TYPE_TQ4_0;
        case MoeKvType::TQ3_0: return GGML_TYPE_TQ3_0;
        case MoeKvType::F16:
        case MoeKvType::DEFAULT:
        default:               return GGML_TYPE_F16;
    }
}

// Probe a GGUF header (no tensor allocation) to verify every attention layer's
// K and V head dimensions are positive multiples of 128, as required by
// GGML_TYPE_TQ4_0 and GGML_TYPE_TQ3_0.
bool probe_gguf_supports_tq4_kv(const std::string & model_path);

// Reasoning tag markers shared by MoeRuntime streaming & restore.
inline const std::string kThinkOpen  = "\x3Cthink\x3E";
inline const std::string kThinkClose = "\x3C/think\x3E";

// Split `<think>...</think>` reasoning content from an assistant message.
bool split_thinking_content(const std::string & raw, std::string & reasoning, std::string & content);

#ifdef __ANDROID__
bool pin_non_prime_enabled();
void apply_non_prime_cpumask(common_cpu_params & cp);
void pin_current_thread_non_prime();
#endif

} // namespace mobiinfer
