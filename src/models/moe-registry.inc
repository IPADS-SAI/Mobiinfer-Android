// Single source of truth for external-MoE registered architectures.
// One entry supplies both the native model factory and metadata-only preflight.
LLAMA_MOE_MODEL(LLM_ARCH_QWEN3MOE,     llama_model_qwen3moe,     qwen3_registration)
LLAMA_MOE_MODEL(LLM_ARCH_QWEN35MOE,    llama_model_qwen35moe,    qwen_hybrid_registration)
LLAMA_MOE_MODEL(LLM_ARCH_QWEN4EXP,     llama_model_qwen4exp,     qwen_hybrid_registration)
LLAMA_MOE_MODEL(LLM_ARCH_MINICPM5_MOE, llama_model_minicpm5_moe, minicpm5_moe_registration)
LLAMA_MOE_MODEL(LLM_ARCH_DEEPSEEK2,    llama_model_deepseek2,    deepseek2_registration)
