#pragma once
#include <cstdint>
#include <string>

struct llama_model;
struct llama_context;

namespace mobiinfer {

struct BorrowedLlmHandles {
    llama_model *   model    = nullptr;
    llama_context * ctx      = nullptr;
    int32_t         n_ctx    = 0;
    int32_t         n_batch  = 0;
    int32_t         n_ubatch = 0;
    std::string     moe_experts;
};

// Parks the resident MoeRuntime worker if its loaded model path matches
// expected_model_path (canonical/realpath or exact string match) and no
// external Local API request is active. Returns true and populates `out`
// when borrowed; caller MUST invoke release_shared_llm_from_omni() once
// all Omni threads have stopped using `out.model` / `out.ctx`.
bool try_acquire_shared_llm_for_omni(
    const std::string & expected_model_path,
    BorrowedLlmHandles & out,
    int32_t sidecar_headroom_mb = 1800);

void release_shared_llm_from_omni();

bool is_shared_llm_borrowed_by_omni();

} // namespace mobiinfer
