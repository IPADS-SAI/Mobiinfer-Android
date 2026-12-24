#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "llama-model.h"
#include "llama-model-config.h"
#include "llama-residual-proj.h"
#include <fstream>

#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-moe-bindings.h"
#include "llama-moe-env.h"
#include "llama-moe-experts.h"
#include "llama-moe-slot.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cfloat>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
#define LLAMA_MOE_MODEL(id, cls, describe) case id: return new cls(params);
#include "models/moe-registry.inc"
#undef LLAMA_MOE_MODEL
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_MINICPM4:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_DSPINE:
            return new llama_model_dspine(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        auto & devices = model->devices;
        if (!devices.empty() && devices[0].is_meta && !llm_arch_supports_sm_tensor(arch)) {
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    const std::string tensor_name = tensor->name;

    const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a");
    const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    const std::regex pattern_r_cache         ("cache_r_l\\d*");
    const std::regex pattern_s_cache         ("cache_s_l\\d*");
    const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d*");
    const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");

    const std::regex pattern_ffn_up_gate_weight("blk\\.\\d*\\.ffn_(up|gate)(_exps)?.weight");
    const std::regex pattern_ffn_up_gate_bias  ("blk\\.\\d*\\.ffn_(up|gate)(_exps)?.bias");
    const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    const std::regex pattern_ffn_down_bias     ("blk\\.\\d*\\.ffn_down.bias");
    const std::regex pattern_ffn_down_exps_bias("blk\\.\\d*\\.ffn_down_exps.bias");

    const std::regex pattern_output_weight("output\\.weight");
    const std::regex pattern_output_bias  ("output\\.bias");

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recurrent = hparams.is_recurrent(il);
            const bool il_is_swa       = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recurrent(il_prev) == il_is_recurrent && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            rotation = get_il_eff(il) % ud->n_devices;
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff(il) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL);
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<int64_t> {
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_QWEN4EXP) {
            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {key_dim, key_dim, value_dim};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return std::vector<int64_t>(2 + head_ratio, key_dim);
                }
                if (std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return std::vector<int64_t>(head_ratio, key_dim);
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return std::vector<int64_t>(head_ratio, n_k_heads);
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    return std::vector<int64_t>(2 + head_ratio, key_dim * (hparams.ssm_d_conv - 1));
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return std::vector<int64_t>(head_ratio, n_k_heads * head_v_dim * head_v_dim);
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp;
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {n_ff_exp, n_ff_exp};
            }
            return {tensor->ne[axis]};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd      = hparams.n_embd;
            const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(hparams.n_embd_k_gqa() == n_embd_gqa);
            GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
            return {n_embd, n_embd_gqa, n_embd_gqa};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp;
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {n_ff_exp, n_ff_exp};
        }
        return {tensor->ne[axis]};
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<int64_t> & segments) -> std::vector<int64_t> {
        if (hparams.is_recurrent(il)) {
            // linear attention
            const int64_t head_dim  = hparams.ssm_d_state;
            const int64_t granularity_qkv = std::lcm(blck_size, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * (hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                return {std::lcm(n_embd_q, blck_size)/n_embd_q * n_gqa};
            }

            const int64_t granularity_q = std::lcm(n_embd_q, blck_size);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_QWEN4EXP) {
                    return {std::lcm(2*n_embd_q, blck_size)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                GGML_ASSERT(segments.size() == 3);
                return {granularity_q, granularity_kv, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_gate_weight) || std::regex_match(tensor_name, pattern_ffn_up_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) || std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            GGML_ASSERT(segments.size() <= 2);
            return std::vector<int64_t>(segments.size(), blck_size);
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t ne_full = tensor->ne[split_state.axis];
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<int64_t> segments = get_split_segments(split_state.axis, tc.il);
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t ne_s = segments[is];
            const int64_t g_s = granularity[is];
            GGML_ASSERT(ne_full % g_s == 0);
            int64_t low = 0;
            size_t j = 0;
            for (; j < ud->n_devices - 1; j++) {
                int64_t high = tensor_split_scan.back() == 0.0f ?
                    ne_s * (j+1)/ud->n_devices : ne_s * tensor_split_scan[j]/tensor_split_scan.back();
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = high - low;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = ne_s - low;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.n_segments = 1;
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

// M-RoPE: which input position slot feeds each RoPE section
static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
// 向设备要一个「张量必须自己分配」的 buffer type：它的张量不会被换成本地映射
// （mmap）包装的 buffer。
//
// 为什么需要：启用 mmap 时，llama_model::load_tensors 会把**默认 buft** 的张量
// 整体包进模型文件的映射区（见那里的 is_default_buft 判断）。而 MoE 专家张量
// 的内容来自 experts、由 preadv 在运行时写入，跟文件映射无关 —— 落进映射区就
// 写不进去（映射是 MAP_PRIVATE 只读）。把它们放到这个 buft 上，走正常分配。
//
// 后端若不提供，返回 nullptr，调用方回退到默认行为。
static ggml_backend_buffer_type_t make_alloc_only_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    auto fn = (ggml_backend_buffer_type_t (*)(size_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_buffer_type_alloc_only");
    if (!fn) {
        return nullptr;
    }
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) {
            return fn(i);
        }
    }
    return nullptr;
}

static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

// LLAMA_MOE_* 布尔开关的统一解析：0/false/off = 关，1/true/on = 开，未设 = def，
// 其它非空值按开并告警一次（每进程每变量一条）。
static bool llama_moe_env_flag(const char * name, bool def) {
    const std::string v = llama_moe::env::str(name);
    if (v.empty()) {
        return def;
    }
    if (v == "0" || v == "false" || v == "off") {
        return false;
    }
    if (v == "1" || v == "true" || v == "on") {
        return true;
    }
    LLAMA_LOG_WARN("%s: %s=%s is not one of 0/1/true/false/on/off; treating it as enabled\n", "llama-model", name, v.c_str());
    return true;
}

struct llama_model::impl {
    impl() = default;
    ~impl() {
        for (const auto & item : pending_compact_tensors) {
            llama_unmark_pending_compact_tensor(item.first, item.second);
        }
        pending_compact_tensors.clear();
    }

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    // model memory mapped files
    llama_mmaps mappings;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    // Members are destroyed in reverse order. Unlock before releasing the backing buffers.
    llama_mlocks mlock_bufs;

    // Pending compact Q3_K markers transferred from `llama_model_loader` under
    // `no_alloc` (e.g., `llama_params_fit`). Declared after `ctxs_bufs` and
    // explicitly unmarked before `ctxs_bufs` frees tensor metadata.
    std::vector<std::pair<ggml_backend_buffer_type_t, struct ggml_tensor *>> pending_compact_tensors;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    /// 每个设备上「张量必须自己分配」的 buft（见 make_alloc_only_buft）。
    /// MoE 专家张量走它，避免被 mmap 的文件映射包住。nullptr = 后端不支持。
    std::map<ggml_backend_dev_t, ggml_backend_buffer_type_t> alloc_only_buft;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;
    std::unique_ptr<llama_moe_experts> moe_experts;
    bool moe_shared_decode = false;
    std::atomic<bool> moe_shared_bank_in_use{false};
    size_t moe_prefill_bank_bytes = 0;
    int32_t moe_prefill_bank_slots = 0;
    mutable std::atomic<int> moe_dynamic_contexts{0};
};

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;

    const bool has_experts = params.moe_experts_path && params.moe_experts_path[0] != '\0';
    const bool has_slots = params.moe_slot_bank > 0;
    if (has_experts != has_slots) {
        throw std::invalid_argument("MoE experts path and slot bank size must be set together");
    }
    if (has_experts) {
        pimpl->moe_experts = std::make_unique<llama_moe_experts>(params.moe_experts_path);
        // 布尔开关：0/false/off = 关，1/true/on = 开，未设 = 默认关；
        // 其它非空值按"开"并告警（与本仓库 LLAMA_MOE_PHASE_REUSE 等只在"首字符非 0"上一致，
        // 但显式把 false/off 当成关 —— 否则 `=false` 会静默把窗口模式换成共享模式，
        // 连带让 lookahead/matmul-split 被禁用、bank 变常驻）。
        pimpl->moe_shared_decode = llama_moe_env_flag("LLAMA_MOE_SHARED_DECODE", false);
    }
}

llama_model::~llama_model() {
    if (pimpl) {
        for (const auto & item : pimpl->pending_compact_tensors) {
            llama_unmark_pending_compact_tensor(item.first, item.second);
        }
        pimpl->pending_compact_tensors.clear();
    }
    for (auto * lora : loras) {
        delete lora;
    }
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    ml.get_key(LLM_KV_EXPERT_USED_COUNT,       hparams.n_expert_used,   false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert      = 0;
            hparams.n_expert_used = 0;
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);
    }

    GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
    GGML_ASSERT(hparams.n_expert_used <= hparams.n_expert);
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_used > 0);
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(hparams.n_expert_used == 0);
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),    hparams.n_head_arr.end(),    0);
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 0);
    std::fill(hparams.n_ff_arr.begin(),      hparams.n_ff_arr.end(),      0);
    std::fill(
        hparams.recurrent_layer_arr.begin(),
        hparams.recurrent_layer_arr.end(),
        llm_arch_is_recurrent(ml.get_arch()));

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.swa_layers.begin(), hparams.swa_layers.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(), hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(), hparams.xielu_eps.end(), 0.0f);
    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer, false);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    // M-RoPE section order (MiniCPM-V 4.7 uses "zyxt" for its image canvas)
    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR, hparams.rope_attn_factor, false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,       hparams.rope_scaling_alpha, false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // per-arch hparams
    load_arch_hparams(ml);

    // Optional SWA attention-sink size (GGUF metadata key "<arch>.attention.sliding_window_sink").
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_SINK, hparams.n_swa_sink, false);

    // Runtime overrides for DFlash/DFlash2 SWA window and sink count (LLAMA_DFLASH_SWA / LLAMA_DFLASH_SWA_SINK).
    if (arch == LLM_ARCH_DFLASH) {
        const llama_model_config mcfg = llama_model_config::from_env();
        const uint64_t max_swa = hparams.n_ctx_train > 0 ? (uint64_t) hparams.n_ctx_train : (uint64_t) UINT32_MAX;
        if (mcfg.dflash_swa_sink_present) {
            if (mcfg.dflash_swa_sink < 0) {
                LLAMA_LOG_WARN("%s: ignoring invalid LLAMA_DFLASH_SWA_SINK value (must be non-negative integer)\n", __func__);
            } else if ((uint64_t) mcfg.dflash_swa_sink >= max_swa) {
                LLAMA_LOG_WARN("%s: ignoring LLAMA_DFLASH_SWA_SINK=%d >= n_ctx_train (%" PRIu64 ")\n",
                        __func__, mcfg.dflash_swa_sink, max_swa);
            } else {
                hparams.n_swa_sink = (uint32_t) mcfg.dflash_swa_sink;
                LLAMA_LOG_INFO("%s: DFlash n_swa_sink overridden via LLAMA_DFLASH_SWA_SINK = %u\n",
                        __func__, hparams.n_swa_sink);
            }
        }
        if (mcfg.dflash_swa_present) {
            if (mcfg.dflash_swa <= 0) {
                LLAMA_LOG_WARN("%s: ignoring invalid LLAMA_DFLASH_SWA value (must be positive integer)\n", __func__);
            } else {
                uint64_t req_swa = (uint64_t) mcfg.dflash_swa;
                const uint64_t sink_floor = ((uint64_t) hparams.n_swa_sink < max_swa)
                    ? std::min<uint64_t>(max_swa, (uint64_t) hparams.n_swa_sink + 64ULL)
                    : 64ULL;
                if (req_swa < sink_floor) {
                    LLAMA_LOG_WARN("%s: LLAMA_DFLASH_SWA=%" PRIu64 " is smaller than min allowed (%" PRIu64 "); clamping to %" PRIu64 "\n",
                            __func__, req_swa, sink_floor, sink_floor);
                    req_swa = sink_floor;
                }
                if (hparams.n_ctx_train > 0 && req_swa > max_swa) {
                    LLAMA_LOG_WARN("%s: LLAMA_DFLASH_SWA=%" PRIu64 " exceeds n_ctx_train (%" PRIu64 "); clamping to %" PRIu64 "\n",
                            __func__, req_swa, max_swa, max_swa);
                    req_swa = max_swa;
                }
                if (hparams.swa_type == LLAMA_SWA_TYPE_NONE) {
                    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                    hparams.set_swa_pattern(0);
                    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
                    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
                }
                hparams.n_swa = (uint32_t) req_swa;
                LLAMA_LOG_INFO("%s: DFlash n_swa overridden via LLAMA_DFLASH_SWA = %u\n",
                        __func__, hparams.n_swa);
            }
        }
    }

    // Validate n_swa_sink: requires standard SWA with 0 <= n_swa_sink < n_swa.
    if (hparams.n_swa == 0 || hparams.swa_type != LLAMA_SWA_TYPE_STANDARD) {
        if (hparams.n_swa_sink > 0) {
            LLAMA_LOG_WARN("%s: ignoring n_swa_sink=%u (requires standard SWA with n_swa > 0; got n_swa=%u, swa_type=%d)\n",
                    __func__, hparams.n_swa_sink, hparams.n_swa, (int) hparams.swa_type);
            hparams.n_swa_sink = 0;
        }
    } else if (hparams.n_swa_sink >= hparams.n_swa) {
        LLAMA_LOG_WARN("%s: invalid n_swa_sink=%u >= n_swa=%u; disabling attention sink (n_swa_sink=0)\n",
                __func__, hparams.n_swa_sink, hparams.n_swa);
        hparams.n_swa_sink = 0;
    }

    if (pimpl->moe_experts) {
        if (!llama_moe::moe_model_spec_for(arch).external_experts) {
            throw std::runtime_error("MoE experts currently supports qwen35moe, qwen3moe, qwen4exp and minicpm5_moe");
        }
        if (pimpl->moe_experts->expert_count() != (int32_t) hparams.n_expert ||
            pimpl->moe_experts->expert_used_count() != (int32_t) hparams.n_expert_used) {
            throw std::runtime_error("MoE experts expert counts do not match model metadata");
        }
        // bank 的下界是 top-k（一层的 unique 至少要能装下）。
        //
        // 上界**不再**限制到 n_expert：原先认为「slot 数超过专家数没意义」，
        // 但那只在「所有层共享同一个 slot 编号空间」的假设下成立。
        // 一旦要按层分区（每层留自己的跨 token 窗口），slot 数就可以大于专家数 ——
        // 同一个专家在不同层的窗口里占不同的 slot。真正的上界是下面的 RAM 预算。
        if (params.moe_slot_bank < (int32_t) hparams.n_expert_used) {
            throw std::runtime_error("MoE slot bank must be at least expert_used_count");
        }
        const int32_t n_moe_layers = pimpl->moe_experts->layer_count();
        constexpr int32_t kMoeSlotBankRamBaseline = 32;
        if (moe_shared_decode()) {
            if (moe_decode_window() != 0) {
                throw std::runtime_error("LLAMA_MOE_SHARED_DECODE requires LLAMA_MOE_DECODE_WINDOW=0");
            }
            // 共享 decode 依赖打包专家包里的 CRC 索引来校验 bank 槽位。原先这条前置条件
            // 只在 context 构造（init_shared_decode）里才查：llama_init_from_model 返回
            // null 之后，调用方（如 tools/server）还会去用 ctx → 实测 SIGSEGV。
            // 挪到模型加载期失败，既能给出清晰错误，也不会走到那条空指针路径。
            // 运行期 init_shared_decode() 拿 index 还要 LLAMA_MOE_HTP_PACKED_DIR 非空
            // （get_tiled_span() 没有这个 env 就直接返回空 index），所以载入期一并查：
            // 只查 manifest 的 checksums 会让"忘设 PACKED_DIR"这种情况漏到 context 构造期。
            if (!pimpl->moe_experts->packed_index_complete() || !llama_moe::env::nonempty("LLAMA_MOE_HTP_PACKED_DIR")) {
                throw std::runtime_error(
                    "LLAMA_MOE_SHARED_DECODE requires a CRC-indexed packed expert manifest: "
                    "point both --moe-experts and LLAMA_MOE_HTP_PACKED_DIR at the same packed dir "
                    "(see tools/moe/HEXAGON.md)");
            }
            if (params.moe_slot_bank > (int64_t) n_moe_layers * hparams.n_expert) {
                throw std::runtime_error("MoE shared decode bank exceeds the total number of experts");
            }
        } else if (n_moe_layers > 0 && params.moe_slot_bank > kMoeSlotBankRamBaseline * n_moe_layers) {
            throw std::runtime_error("MoE shared slot bank exceeds the bank=32-per-layer RAM budget");
        }
        const size_t bytes_all = pimpl->moe_experts->bytes_per_slot_all_layers();
        const size_t bytes_one = n_moe_layers > 0 ? bytes_all / (size_t) n_moe_layers : 0;
        LLAMA_LOG_INFO(
            "%s: MoE experts shared slot bank: %d slots, %d layers, %.2f MiB resident (bank=32 x layers was %.2f MiB)\n",
            __func__,
            params.moe_slot_bank,
            n_moe_layers,
            (bytes_one * (size_t) params.moe_slot_bank) / 1024.0 / 1024.0,
            (bytes_all * (size_t) kMoeSlotBankRamBaseline) / 1024.0 / 1024.0);
        // bank 在两种模式下都是常驻的（分层窗口模式只是把 bank 再切成每层窗口），
        // 超过 8 GiB 时提醒一次：这已经不是"多开一个开关"的量级。
        const double resident_gib =
            (double) (bytes_one * (size_t) params.moe_slot_bank) / 1024.0 / 1024.0 / 1024.0;
        if (resident_gib > 8.0) {
            LLAMA_LOG_WARN(
                "%s: MoE slot bank keeps %d slots resident: %.2f GiB (%.2f MiB per expert, %s); "
                "reduce --moe-slot-bank or free memory on this device\n",
                __func__, params.moe_slot_bank, resident_gib, bytes_one / 1024.0 / 1024.0,
                moe_shared_decode() ? "shared decode" : "per-layer windows");
        }
    }

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    // M-RoPE section order needs the 4-slot position layout, only known once rope_type is set
    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const auto & use_mlock    = params.use_mlock;
    const auto & tensor_split = params.tensor_split;

    const int n_layer      = hparams.n_layer;
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    // Keep the large CPU PLE table file-backed when using the mobile expert bank.
    // HTP tensors still use allocated device buffers and are copied from the mapping.
    const bool demand_page_ple = arch == LLM_ARCH_QWEN4EXP && hparams.ple_n_heads && moe_slot_bank_enabled();
    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO && !demand_page_ple) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));

        if (ggml_backend_buffer_type_t buft = make_alloc_only_buft(dev.dev)) {
            pimpl->alloc_only_buft.emplace(dev.dev, buft);
        }
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] /= split_sum;
    }

    const int i_gpu_start = std::max(int(hparams.n_layer) + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, int(n_layer) + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < int(hparams.n_layer) && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer);

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert      = hparams.n_expert;
        const int64_t n_expert_used = hparams.n_expert_used;

        if (n_expert > 0 && n_expert_used == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer);

        // call the per-model loading function
        load_arch_tensors(ml);

        // generic pass: load optional per-tensor/per-expert ".scale" tensors (e.g. NVFP4 scale2)
        // this avoids having to add scale loading to every architecture
        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            // attention weight scales (per-tensor, shape {1})
            if (!layer.wq_s && layer.wq) {
                layer.wq_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_s && layer.wk) {
                layer.wk_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_s && layer.wv) {
                layer.wv_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_s && layer.wo) {
                layer.wo_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_s && layer.wqkv) {
                layer.wqkv_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_s && layer.wqkv_gate) {
                layer.wqkv_gate_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // dense FFN weight scales (per-tensor, shape {1})
            if (!layer.ffn_gate_s && layer.ffn_gate) {
                layer.ffn_gate_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_s && layer.ffn_down) {
                layer.ffn_down_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_s && layer.ffn_up) {
                layer.ffn_up_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // MoE expert weight scales (per-expert, shape {n_expert})
            if (!layer.ffn_gate_exps_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }

            // recurrent / linear-attention weight scales (per-tensor, shape {1})
            if (!layer.ssm_in_s && layer.ssm_in) {
                layer.ssm_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_s && layer.ssm_out) {
                layer.ssm_out_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_s && layer.ssm_alpha) {
                layer.ssm_alpha_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_s && layer.ssm_beta) {
                layer.ssm_beta_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "scale", i), {1}, TENSOR_NOT_REQUIRED);
            }

            // input scales
            if (!layer.wq_in_s && layer.wq) {
                layer.wq_in_s = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wk_in_s && layer.wk) {
                layer.wk_in_s = create_tensor(tn(LLM_TENSOR_ATTN_K,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wv_in_s && layer.wv) {
                layer.wv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_V,   "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wo_in_s && layer.wo) {
                layer.wo_in_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_in_s && layer.wqkv) {
                layer.wqkv_in_s = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.wqkv_gate_in_s && layer.wqkv_gate) {
                layer.wqkv_gate_in_s = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_in_s && layer.ffn_gate) {
                layer.ffn_gate_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_in_s && layer.ffn_down) {
                layer.ffn_down_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_in_s && layer.ffn_up) {
                layer.ffn_up_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_exps_in_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_exps_in_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_exps_in_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "input_scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_gate_shexp_in_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_down_shexp_in_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ffn_up_shexp_in_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_in_s = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_in_in_s && layer.ssm_in) {
                layer.ssm_in_in_s = create_tensor(tn(LLM_TENSOR_SSM_IN, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_out_in_s && layer.ssm_out) {
                layer.ssm_out_in_s = create_tensor(tn(LLM_TENSOR_SSM_OUT, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_alpha_in_s && layer.ssm_alpha) {
                layer.ssm_alpha_in_s = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.ssm_beta_in_s && layer.ssm_beta) {
                layer.ssm_beta_in_s = create_tensor(tn(LLM_TENSOR_SSM_BETA, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.eh_proj_in_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
            if (!layer.nextn.shared_head_head_in_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_in_s = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "input_scale", i), {1}, TENSOR_NOT_REQUIRED);
            }
        }
        // output scales
        if (output && output->type == GGML_TYPE_NVFP4) {
            // weight scale
            if (!output_s) {
                output_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "scale"), {1}, TENSOR_NOT_REQUIRED);
            }
            // input scale
            if (!output_in_s) {
                output_in_s = create_tensor(tn(LLM_TENSOR_OUTPUT, "input_scale"), {1}, TENSOR_NOT_REQUIRED);
            }
        }
    }
    ml.done_getting_tensors(ml.partial_load);

    GGML_ASSERT(!(output && tok_embd &&
            strcmp(output->name, tok_embd->name) == 0 &&
            output->type == GGML_TYPE_NVFP4));
    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    // On early return these locks must be released before the loader drops its mappings.
    llama_mlocks mlock_mmaps;
    ml.init_mappings(!demand_page_ple, use_mlock ? &mlock_mmaps : nullptr);
    pimpl->mappings.reserve(ml.mappings.size());

    // create the backend buffers
    std::vector<std::pair<ggml_context *, llama_buf_map>> ctx_buf_maps;
    ctx_buf_maps.reserve(ml.ctx_map.size());

    // Ensure we have enough capacity for the maximum backend buffer we will potentially create
    const size_t n_max_backend_buffer = ml.ctx_map.size() * ml.files.size();
    pimpl->ctxs_bufs.reserve(n_max_backend_buffer);

    for (auto & [buft, ctx_ptr] : ml.ctx_map) {
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        llama_buf_map buf_map;
        buf_map.reserve(n_max_backend_buffer);

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;
        std::unique_ptr<llama_mlock> mlock_buf;
        if (ml.use_mmap && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // only the mmap region containing the tensors in the model is mapped to the backend buffer
                // this is important for metal with apple silicon: if the entire model could be mapped to a metal buffer,
                //     then we could just use metal for all layers
                // this allows using partial offloading when the model size exceeds the metal buffer size, but not the RAM size
                void * addr = nullptr;
                size_t first, last; // NOLINT
                ml.get_mapping_range(&first, &last, &addr, idx, ctx);
                if (first >= last) {
                    continue;
                }
                const size_t max_size = ggml_get_max_tensor_size(ctx);
                ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + first, last - first, max_size);
                if (buf == nullptr) {
                    throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                }
                bufs.emplace_back(buf);
                buf_map.emplace(idx, buf);
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            bufs.emplace_back(buf);
            if (use_mlock && ggml_backend_buffer_is_host(buf)) {
                mlock_buf = std::make_unique<llama_mlock>();
                mlock_buf->init   (ggml_backend_buffer_get_base(buf));
                mlock_buf->grow_to(ggml_backend_buffer_get_size(buf));
            }
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                buf_map.emplace(idx, buf);
            }
        }

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        auto buft_pending = ml.take_pending_compact_tensors(buft);
        if (ml.no_alloc) {
            if (!buft_pending.empty()) {
                pimpl->pending_compact_tensors.insert(
                    pimpl->pending_compact_tensors.end(),
                    buft_pending.begin(), buft_pending.end());
            }
        } else {
            for (const auto & item : buft_pending) {
                llama_unmark_pending_compact_tensor(item.first, item.second);
            }
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));
        if (mlock_buf) {
            pimpl->mlock_bufs.emplace_back(std::move(mlock_buf));
        }

        ctx_buf_maps.emplace_back(ctx, buf_map);
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, int(hparams.n_layer));

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = hparams.n_layer + 1;
        const int max_offloadable_layers       = hparams.n_layer + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        return true;
    }

    // load tensor data
    for (auto & [ctx, buf_map] : ctx_buf_maps) {
        if (!ml.load_all_data(ctx, buf_map, use_mlock ? &mlock_mmaps : nullptr, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }

    // Validate shortlist token IDs after tensor data is loaded so corrupted/malicious GGUFs
    // cannot cause out-of-bounds GET_ROWS indexing into full-vocab Markov/selector tables.
    auto validate_shortlist_ids = [&](const ggml_tensor * sl_t, const char * label) -> bool {
        if (sl_t == nullptr) {
            return true;
        }
        const int64_t n_vocab = (int64_t) vocab.n_tokens();
        if (sl_t->type != GGML_TYPE_I32 ||
                sl_t->ne[0] <= 0 || sl_t->ne[0] > n_vocab ||
                sl_t->ne[1] != 1 || sl_t->ne[2] != 1 || sl_t->ne[3] != 1) {
            LLAMA_LOG_ERROR("%s: invalid %s shape/type (type=%s, ne=[%lld, %lld, %lld, %lld], n_vocab=%lld)\n",
                    __func__, label, ggml_type_name(sl_t->type),
                    (long long) sl_t->ne[0], (long long) sl_t->ne[1],
                    (long long) sl_t->ne[2], (long long) sl_t->ne[3],
                    (long long) n_vocab);
            return false;
        }
        const int64_t n_sl = sl_t->ne[0];
        std::vector<int32_t> sl_host;
        const int32_t * sl_ptr = nullptr;
        if (sl_t->buffer != nullptr &&
                ggml_backend_buffer_is_host(sl_t->buffer) &&
                sl_t->data != nullptr &&
                sl_t->extra == nullptr) {
            sl_ptr = reinterpret_cast<const int32_t *>(sl_t->data);
        } else {
            sl_host.resize((size_t) n_sl);
            ggml_backend_tensor_get(sl_t, sl_host.data(), 0, (size_t) n_sl * sizeof(int32_t));
            sl_ptr = sl_host.data();
        }
        for (int64_t i = 0; i < n_sl; ++i) {
            if (sl_ptr[i] < 0 || sl_ptr[i] >= n_vocab) {
                LLAMA_LOG_ERROR("%s: %s[%lld]=%d out of vocab range [0, %lld)\n",
                        __func__, label, (long long) i, sl_ptr[i], (long long) n_vocab);
                return false;
            }
        }
        return true;
    };
    if (!validate_shortlist_ids(dflash_shortlist_ids, "dflash_shortlist.ids") ||
            !validate_shortlist_ids(dspine.shortlist_ids, "dspine_shortlist.ids")) {
        return false;
    }

#if defined(__linux__)
    // Each PLE head reads one hash-selected row. Sequential readahead pulls
    // unrelated pages into RAM for a table much larger than the page cache.
    if (demand_page_ple && ml.use_mmap && per_layer_tok_embd && per_layer_tok_embd->data) {
        const uintptr_t data = reinterpret_cast<uintptr_t>(per_layer_tok_embd->data);
        for (const auto & mapping : ml.mappings) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(mapping->addr());
            const size_t bytes = ggml_nbytes(per_layer_tok_embd);
            if (data >= base && data - base < mapping->size() && bytes <= mapping->size() - (data - base)) {
                const long page_size = sysconf(_SC_PAGESIZE);
                if (page_size <= 0) {
                    break;
                }
                const uintptr_t page = data - data % (uintptr_t) page_size;
                if (madvise(reinterpret_cast<void *>(page), bytes + (data - page), MADV_RANDOM) != 0) {
                    LLAMA_LOG_WARN("%s: PLE random access advice failed: %s\n", __func__, strerror(errno));
                }
                break;
            }
        }
    }
#endif

    const char * pf_file = std::getenv("LLAMA_MOE_SPEC_PROJECTION");
    if (pf_file && *pf_file && arch == LLM_ARCH_QWEN4EXP && layers.size() == 40 &&
        hparams.n_expert == 256 && hparams.n_embd == 2048) {
        constexpr int pairs = 2 * (sizeof(spec_targets) / sizeof(int));
        std::ifstream file(pf_file, std::ios::binary);
        char magic[8];
        if (!file.read(magic, 8) || std::memcmp(magic, "MOELIN01", 8) != 0) {
            throw std::runtime_error("invalid linear lookahead header");
        }
        auto * gate = layers[2].ffn_gate_inp;
        if (!gate || !gate->buffer) {
            throw std::runtime_error("missing lookahead router backend");
        }
        ggml_context_ptr meta(ggml_init({ 2 * pairs * ggml_tensor_overhead(), nullptr, true }));
        if (!meta) {
            throw std::runtime_error("cannot allocate lookahead metadata");
        }
        for (int i = 0; i < 2 * pairs; ++i) {
            auto * w = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, 2048, 256);
            ggml_format_name(w, "spec_pf.%d", i);
            spec_pf.push_back(w);
        }
        std::vector<ggml_backend_buffer_ptr> buffers;
        buffers.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(meta.get(), ggml_backend_buffer_get_type(gate->buffer)));
        if (!buffers.back()) {
            throw std::runtime_error("cannot allocate lookahead weights");
        }
        ggml_backend_buffer_set_usage(buffers.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        spec_bias.resize(pairs * 256);
        auto read_values = [&](std::vector<float> & values) {
            if (!file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float)) ||
                !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) {
                throw std::runtime_error("invalid linear lookahead values");
            }
        };
        read_values(spec_bias);
        std::vector<float> tmp(2048 * 256);
        for (auto * w : spec_pf) {
            read_values(tmp);
            ggml_backend_tensor_set(w, tmp.data(), 0, ggml_nbytes(w));
        }
        if (file.peek() != EOF) {
            throw std::runtime_error("extra linear lookahead data");
        }
        pimpl->ctxs_bufs.emplace_back(std::move(meta), std::move(buffers));
        LLAMA_LOG_INFO("linear MoE lookahead projections loaded for six targets\n");
    }

    if (use_mmap_buffer) {
        for (auto & mapping : ml.mappings) {
            pimpl->mappings.emplace_back(std::move(mapping));
        }
    }

    if (!hparams.vocab_only && !hparams.no_alloc && hparams.n_layer > 0 && hparams.n_embd > 0) {
        auto loaded = llama_residual_proj::from_params_or_env(
                params.residual_proj_path,
                params.residual_proj_scale,
                (int32_t) hparams.n_layer,
                (int32_t) hparams.n_embd,
                [this](int32_t il) { return this->select_buft(il); });
        if (loaded) {
            std::lock_guard<std::mutex> lock(residual_proj_mtx);
            residual_proj = std::shared_ptr<llama_residual_proj>(std::move(loaded));
            residual_proj_gen.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    if (const std::string model_cfg_summary = llama_model_config::from_env().format_summary(); !model_cfg_summary.empty()) {
        LLAMA_LOG_INFO("[model-cfg] %s\n", model_cfg_summary.c_str());
    }

    return true;
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const buft_list_t * buft_list_layer = tn.bid == -1 ? nullptr : pimpl->dev_layer.at(tn.bid).buft_list;
    const buft_list_t * buft_list_out   = pimpl->dev_output.buft_list;
    buft_list_t plain_cpu_buft;
    if (tn.tensor == LLM_TENSOR_DFLASH_SHORTLIST_IDS && dspark_markov_w1 == nullptr) {
        buft_list_out = &pimpl->cpu_buft_list;
    } else if (tn.tensor == LLM_TENSOR_DSPINE_SHORTLIST_IDS && hparams.dspine_tail_steps == 0) {
        buft_list_out = &pimpl->cpu_buft_list;
    } else if (tn.tensor == LLM_TENSOR_DFLASH_SELECTOR_PREV || tn.tensor == LLM_TENSOR_DFLASH_SELECTOR_NEXT || tn.tensor == LLM_TENSOR_DFLASH_SELECTOR_DECAY) {
        if (arch == LLM_ARCH_DSPINE || llama_model_config::dflash_sel_cpu_from_env()) {
            buft_list_out = &pimpl->cpu_buft_list;
        }
    } else if (tn.tensor >= LLM_TENSOR_DSPINE_MINITAIL_H_PROJ && tn.tensor <= LLM_TENSOR_DSPINE_MINITAIL_ALPHA) {
        // MiniTail-GRU tensors always stay in plain CPU host RAM (0 MiB HTP0 ION, no opaque repack).
        for (const auto & entry : pimpl->cpu_buft_list) {
            if (entry.second == ggml_backend_cpu_buffer_type()) {
                plain_cpu_buft.push_back(entry);
                break;
            }
        }
        buft_list_out = plain_cpu_buft.empty() ? &pimpl->cpu_buft_list : &plain_cpu_buft;
    } else if (arch == LLM_ARCH_DSPINE &&
               tn.tensor == LLM_TENSOR_OUTPUT &&
               hparams.dspine_minitail_type != LLAMA_DSPINE_MINITAIL_TYPE_NONE &&
               pimpl->dev_output.dev != nullptr &&
               ggml_backend_dev_type(pimpl->dev_output.dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        // When DSpine2+MiniTail runs its Pass-1 lm_head on CPU (no accelerator offload), keep
        // output.weight in plain host CPU layout instead of CPU_REPACK (which has get_tensor == nullptr)
        // so MiniTail can do zero-copy row dots directly against candidate lm_head rows.
        for (const auto & entry : pimpl->cpu_buft_list) {
            if (entry.second == ggml_backend_cpu_buffer_type()) {
                plain_cpu_buft.push_back(entry);
                break;
            }
        }
        buft_list_out = plain_cpu_buft.empty() ? &pimpl->cpu_buft_list : &plain_cpu_buft;
    }
    return ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, buft_list_out, buft_list_layer,
        tn, ne, flags);
}

ggml_tensor * llama_model_base::create_tensor_own_alloc(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // 内容不由模型文件提供、而是在运行时写入的张量走这里（目前只有 MoE 专家）。
    //
    // 关键是把 buft_list 换成**只含一个 buft** 的列表：那个 buft 不是设备默认值，
    // 于是 llama_model::load_tensors 里「默认 buft 的张量包进 mmap 映射区」那段
    // 不会命中它，张量会走正常分配（见 make_alloc_only_buft）。
    //
    // 未开 mmap 时行为与原来一致（那个 buft 的 alloc_buffer 就是普通的 shared 分配），
    // 所以这个改动对现有路径是透明的。
    ggml_backend_dev_t dev = tn.bid == -1
        ? nullptr
        : ggml_backend_buft_get_device(pimpl->dev_layer.at(tn.bid).buft_list->front().second);

    // 诊断开关：退回「和非专家权重共用一个 buffer」的旧行为，用于 A/B。
    const bool disabled = llama_moe::env::flag("LLAMA_MOE_NO_OWN_ALLOC", false);

    const auto it = dev ? pimpl->alloc_only_buft.find(dev) : pimpl->alloc_only_buft.end();
    if (it == pimpl->alloc_only_buft.end() || disabled) {
        return create_tensor(ml, tn, ne, flags);
    }

    static std::map<ggml_backend_dev_t, buft_list_t> lists;
    buft_list_t & list = lists[dev];
    if (list.empty()) {
        list.emplace_back(dev, it->second);
    }

    return ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, &list,
        tn, ne, flags);
}

ggml_tensor * llama_model_base::create_expert_tensor_from_manifest(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, ggml_type type) {
    // gguf 里没有这个专家张量（已剥离），只能用 experts manifest 的形状/类型合成。
    // 必须放在 alloc_only_buft 上：专家内容是 preadv 运行时写入的，不能被 mmap
    // 的文件映射包住（见 create_tensor_own_alloc 的说明）。
    ggml_backend_dev_t dev = tn.bid == -1
        ? nullptr
        : ggml_backend_buft_get_device(pimpl->dev_layer.at(tn.bid).buft_list->front().second);

    const auto it = dev ? pimpl->alloc_only_buft.find(dev) : pimpl->alloc_only_buft.end();
    if (it == pimpl->alloc_only_buft.end()) {
        throw std::runtime_error(format(
            "%s: backend has no alloc-only buft, cannot synthesize stripped expert tensor '%s'",
            __func__, tn.str().c_str()));
    }

    return ml.create_tensor_alloc(hparams, it->second, tn.str(), ne, type);
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (hparams.no_alloc) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<uint32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<uint32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, hparams.no_alloc);

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        if (hparams.n_swa_sink > 0) {
            LLAMA_LOG_INFO("%s: n_swa_sink            = %u\n",     __func__, hparams.n_swa_sink);
        }
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used);
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR || arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_MISTRAL4) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_QWEN3MOE || arch == LLM_ARCH_OPENAI_MOE || arch == LLM_ARCH_QWEN3VLMOE || arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_MINICPM4 ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MINICPM5_MOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.2f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: nextn_predict_layers  = %d\n",     __func__, hparams.nextn_predict_layers);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp);
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

llama_moe::moe_model_spec llama_model::moe_model_spec() const {
    return llama_moe::moe_model_spec_for(arch);
}

llama_moe::moe_model_declaration llama_model::moe_model_declaration() const {
    llama_moe::moe_model_meta meta;
    meta.n_layer = hparams.n_layer;
    meta.n_layer_dense_lead = hparams.n_layer_dense_lead;
    meta.nextn_predict_layers = hparams.nextn_predict_layers;
    meta.n_expert = hparams.n_expert;
    meta.n_expert_used = hparams.n_expert_used;
    meta.n_embd = hparams.n_embd;
    meta.n_ff_exp = hparams.n_ff_exp;
    return llama_moe::moe_model_declare(arch, meta);
}

llama_moe_routed_views llama_model::moe_routed_views(const llama_layer & layer, bool use_dec_window) const {
    return llama_moe_detail::expert_views(layer, use_dec_window, /*fallback_to_prefill=*/true);
}

bool llama_model::moe_slot_bank_enabled() const {
    return pimpl->moe_experts != nullptr;
}

int32_t llama_model::moe_slot_bank_size() const {
    return pimpl->moe_experts ? params.moe_slot_bank : 0;
}

void llama_model::moe_set_prefill_bank_slots(int32_t slots) const {
    pimpl->moe_prefill_bank_slots = slots;
}

int32_t llama_model::moe_prefill_bank_slots() const {
    return pimpl->moe_prefill_bank_slots > 0 ? pimpl->moe_prefill_bank_slots : moe_slot_bank_size();
}

void llama_model::moe_set_prefill_bank_bytes(size_t bytes) const {
    pimpl->moe_prefill_bank_bytes = bytes;
}

size_t llama_model::moe_prefill_bank_bytes() const {
    return pimpl->moe_prefill_bank_bytes;
}

int32_t llama_model::moe_experts_layer_count() const {
    return pimpl->moe_experts ? pimpl->moe_experts->layer_count() : 0;
}

bool llama_model::moe_phase_reuse() const {
    if (moe_dynamic_window()) {
        return false;
    }
    return llama_moe::moe_model_spec_for(arch).phase_reuse &&
           llama_moe::env::flag("LLAMA_MOE_PHASE_REUSE", false);
}

bool llama_model::moe_shared_pf_dec_pool() const {
    if (!llama_moe::moe_model_spec_for(arch).shared_pf_dec_pool ||
        !moe_dynamic_window() || moe_decode_window() <= 0 ||
        moe_slot_bank_size() != (int32_t) hparams.n_expert ||
        hparams.n_expert <= 0 || hparams.n_expert > 256) {
        return false;
    }
    return llama_moe::env::flag("LLAMA_MOE_SHARED_PF_DEC_POOL", false);
}

bool llama_model::moe_dynamic_window() const {
    if (!pimpl->moe_experts || !llama_moe::moe_model_spec_for(arch).dynamic_window) {
        return false;
    }
    const bool env_present = llama_moe::env::present("LLAMA_MOE_DYNAMIC_WINDOW");
    const bool env_val     = env_present ? llama_moe::env::flag("LLAMA_MOE_DYNAMIC_WINDOW", false) : false;
    bool has_hex_32bit_vmem = false;
    if (!env_present) {
        for (const auto & ld : pimpl->dev_layer) {
            if (!ld.dev) continue;
            if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ld.dev)) {
                using has_dma64_fn = bool (*)(ggml_backend_reg_t);
                auto has_dma64 = (has_dma64_fn) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_hexagon_has_dma64");
                if (has_dma64 && !has_dma64(reg)) {
                    has_hex_32bit_vmem = true;
                    break;
                }
            }
        }
    }
    return llama_moe::config::should_auto_enable_32bit_vmem_dynamic_window(
        env_present,
        env_val,
        llama_moe::env::flag("LLAMA_MOE_PHASE_REUSE", false),
        moe_decode_window(),
        has_hex_32bit_vmem);
}

bool llama_model::moe_claim_dynamic_context() const {
    int expected = 0;
    return pimpl->moe_dynamic_contexts.compare_exchange_strong(expected, 1);
}

void llama_model::moe_release_dynamic_context() const {
    pimpl->moe_dynamic_contexts.fetch_sub(1);
}

int32_t llama_model::moe_prefill_banks() const {
    // Under Design A+ shared prefill/decode pool (LLAMA_MOE_SHARED_PF_DEC_POOL=1),
    // Bank 1 uses a 2 MiB stub plus temporary reclaimable delta chunks freed on decode
    // (0 MiB steady decode RAM overhead), so default to 2 banks when unset to unlock
    // double-buffered prefill overlap. Explicit LLAMA_MOE_PREFILL_BANKS always wins.
    const int def_banks = moe_shared_pf_dec_pool() ? 2 : 1;
    const int v = llama_moe::env::int_clamped("LLAMA_MOE_PREFILL_BANKS", def_banks, 1, 2);
    if (v >= 2 && moe_slot_bank_size() == (int32_t) hparams.n_expert) {
        return 2;
    }
    return 1;
}

bool llama_model::moe_shared_decode() const {
    return pimpl->moe_shared_decode;
}

bool llama_model::acquire_moe_shared_bank() const {
    return !pimpl->moe_shared_bank_in_use.exchange(true, std::memory_order_acq_rel);
}

void llama_model::release_moe_shared_bank() const {
    pimpl->moe_shared_bank_in_use.store(false, std::memory_order_release);
}

int32_t llama_model::moe_decode_window() const {
    if (llama_moe::env::str("LLAMA_MOE_BASELESS_POOL") == "1" || !pimpl->moe_experts) {
        return 0;
    }
    const int32_t n_moe = pimpl->moe_experts->layer_count();
    if (n_moe <= 0) {
        return 0;
    }
    const std::string s = llama_moe::env::str("LLAMA_MOE_DECODE_WINDOW");
    if (s.empty()) {
        // **默认 80**（2026-11-05 起）：实测最优，见
        // exps/pipe-in-layer-20261105/README.md §3.22/§3.23。
        //
        // 代价要写清楚：每层窗口 = (W + 预读暂存 K) 个槽 × 每专家约 1.29 MB，
        // 40 层的 MoE 在 W=80/K=8 时约 4.5 GB。这是**拿内存换解码速度**的开关，
        // 内存不够的机器请显式设 LLAMA_MOE_DECODE_WINDOW=0（关闭，退回整块 bank）
        // 或一个更小的值（如 52）。
        return 80;
    }

    int32_t want;
    if (s == "auto") {
        want = params.moe_slot_bank / n_moe;
    } else {
        want = atoi(s.c_str());
        // "0" 表示**关闭**，不是「自动」。以前 0 会落到 auto 分支算出
        // bank/层数（本模型是 6），而 6 < n_expert_used(8) —— 一个 token 装不下，
        // 会在运行时抛错。这个语义陷阱让 `-moeDecodeWindow 0` 直接崩，已修。
        if (want <= 0) {
            return 0;
        }
    }

    // 下界：一步至少要能装下本层用到的专家数，否则该层必然分配失败。
    // 上界：每层张量的 ne[2] = 窗口宽度，Metal 的 mul_mat_id 要求 ne[2] <= 1024
    // （这是每层张量的限制而不是总量，所以总量可以更大，受 RAM 约束）。
    const int32_t lo = (int32_t) std::max<int64_t>(1, hparams.n_expert_used);
    if (want < lo) {
        LLAMA_LOG_WARN("%s: MoE decode window %d < n_expert_used %d, clamped up\n",
                __func__, (int) want, (int) lo);
        want = lo;
    }
    return std::min(want, 1024);
}

std::vector<int32_t> llama_model::moe_layer_windows() const {
    std::vector<int32_t> out;
    if (!pimpl->moe_experts) {
        return out;
    }
    const int32_t n_moe = pimpl->moe_experts->layer_count();
    if (n_moe <= 0) {
        return out;
    }
    const int32_t base = moe_decode_window();
    out.assign((size_t) n_moe, base);
    if (base <= 0) {
        return out;                     // 未启用窗口
    }

    const std::string s = llama_moe::env::str("LLAMA_MOE_LAYER_WINDOWS");
    if (s.empty()) {
        return out;                     // 没有按层覆盖 = 全部均匀
    }

    // 解析 "0:128,1:80" 这类覆盖。语义与旧实现逐位一致：非法项跳过/截断，
    // 宁可直接退回均匀也不崩；解析器额外返回被忽略的项，这里打警告，
    // 避免配置笔误再被静默吞掉（见 llama-moe-config.h、tests/test-moe-config.cpp）。
    const int32_t lo = (int32_t) std::max<int64_t>(1, hparams.n_expert_used);
    const auto parsed = llama_moe::config::parse_layer_windows(s.c_str(), n_moe, base, lo, 1024);
    for (const auto & ignored : parsed.ignored) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_LAYER_WINDOWS: %s\n", __func__, ignored.c_str());
    }
    return parsed.widths;
}

int32_t llama_model::moe_layer_windows_total() const {
    const auto w = moe_layer_windows();
    int32_t sum = 0;
    for (int32_t x : w) {
        sum += x;
    }
    return sum;
}

int32_t llama_model::moe_prefetch_slots() const {
    if (!pimpl->moe_experts) {
        return 0;
    }
    if (!llama_moe::env::flag("LLAMA_MOE_LOOKAHEAD_PREFETCH", false)) {
        return 0;
    }
    const int32_t k = llama_moe::env::int_clamped("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", 8, INT32_MIN, INT32_MAX);
    return llama_moe_slot_runtime::normalize_prefetch_depth(params.moe_slot_bank, k);
}

const std::vector<int32_t> * llama_model::moe_experts_order(int32_t layer) const {
    if (!pimpl->moe_experts) {
        return nullptr;
    }
    return pimpl->moe_experts->expert_order(layer);
}

const llama_moe_experts_entry * llama_model::moe_experts_entry(const char * tensor_name) const {
    if (!pimpl->moe_experts || !tensor_name) {
        return nullptr;
    }
    // decode 窗口张量的名字是 `<原名>.dec`（见 qwen35moe 的窗口布局），
    // 它们是同一份权重、同一个 experts entry，所以查表前剥掉后缀。
    std::string name = tensor_name;
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".dec") == 0) {
        name.resize(name.size() - 4);
    }
    return pimpl->moe_experts->find(name.c_str());
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    llama_memory_i * res;

    switch (arch) {
        // Models that need specific instantiation should be handled in the
        // switch statement
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_DSPINE:
            // DSpine2 is stateless (reads target QSA KV + GDN state directly)
            res = nullptr;
            break;
        case LLM_ARCH_DREAM:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
            {
                res = nullptr;
            } break;
        case LLM_ARCH_DEEPSEEK32:
            {
                res = new llama_kv_cache_dsa(
                        *this,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        1,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        nullptr,
                        params.kv_paged);
            } break;
        // Models that need standard caching should rely on recurrent/hybrid
        // checks
        default:
            {
                // The MTP head is dense-attention only on hybrid Qwen3.5/3.6, so use a plain
                // attention KV cache for the MTP context instead of the hybrid wrapper.
                const bool mtp_on_hybrid_qwen35 =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE);

                if (llm_arch_is_recurrent(arch)) {
                    res = new llama_memory_recurrent(
                            *this,
                            GGML_TYPE_F32,
                            GGML_TYPE_F32,
                            cparams.offload_kqv,
                            std::max((uint32_t) 1, cparams.n_seq_max),
                            cparams.n_seq_max,
                            cparams.n_rs_seq,
                            nullptr);
                } else if (llm_arch_is_hybrid(arch) && !mtp_on_hybrid_qwen35) {
                    // The main difference between hybrid architectures is the
                    // layer filters, so pick the right one here
                    llama_memory_hybrid::layer_filter_cb filter_attn = nullptr;
                    llama_memory_hybrid::layer_filter_cb filter_recr = nullptr;
                    // only the sparse-attention architectures use llama_memory_hybrid_idx
                    // a null filter_idx means the GGUF has no indexer tensors
                    llama_memory_hybrid::layer_filter_cb filter_idx  = nullptr;
                    const bool needs_mem_idx = (arch == LLM_ARCH_QWEN4EXP);
                    if (arch == LLM_ARCH_FALCON_H1) {
                        filter_attn = [&](int32_t) { return true; };
                        filter_recr = [&](int32_t) { return true; };
                    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
                        filter_attn = [&](int32_t il) {
                            return !hparams.is_recurrent(il) && hparams.n_ff(il) == 0;
                        };
                        filter_recr = [&](int32_t il) {
                            return hparams.is_recurrent(il) && hparams.n_ff(il) == 0;
                        };
                    } else if (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP) {
                        const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
                        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && arch == LLM_ARCH_QWEN4EXP) {
                            filter_attn = [&, n_main](int32_t il) {
                                return (uint32_t)il >= n_main;
                            };
                            filter_recr = [](int32_t) {
                                return false;
                            };
                        } else {
                            filter_attn = [&, n_main](int32_t il) {
                                return (uint32_t)il < n_main && !hparams.is_recurrent(il);
                            };
                            filter_recr = [&, n_main](int32_t il) {
                                return (uint32_t)il < n_main && hparams.is_recurrent(il);
                            };
                        }

                        if (arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0) {
                            // QSA runs on the dense-attention layers only
                            filter_idx = filter_attn;
                        }
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        // Use hybrid-iswa for hybrid models with SWA
                        res = new llama_memory_hybrid_iswa(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_swa_full     */ params.swa_full,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_ubatch     */ cparams.n_ubatch,
                            /* attn_n_pad        */ 1,
                            /* recurrent_type_r  */ GGML_TYPE_F32,
                            /* recurrent_type_s  */ GGML_TYPE_F32,
                            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* paged             */ params.kv_paged);
                    } else if (needs_mem_idx) {
                        // sparse attention over a per-token indexer cache, in its own memory type
                        res = new llama_memory_hybrid_idx(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_pad        */ 1,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* filter_idx        */ std::move(filter_idx),
                            /* paged             */ params.kv_paged);
                    } else {
                        res = new llama_memory_hybrid(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_pad        */ 1,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* paged             */ params.kv_paged);
                    }
                } else {
                    llama_memory_i::layer_reuse_cb reuse = nullptr;
                    llama_kv_cache::layer_filter_cb filter = nullptr;

                    if (arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4) {
                        reuse = [&](int32_t il) {
                            if (il >= (int32_t) hparams.n_layer_kv_from_start) {
                                return (int32_t) hparams.n_layer_kv_from_start - (hparams.is_swa(il) ? 2 : 1);
                            }

                            return -1;
                        };
                    }

                    if (mtp_on_hybrid_qwen35) {
                        const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
                        filter = [n_main](int32_t il) { return (uint32_t)il >= n_main; };
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        GGML_ASSERT(hparams.is_swa_any());

                        res = new llama_kv_cache_iswa(
                                *this,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                params.swa_full,
                                cparams.kv_unified,
                                cparams.n_ctx_seq,
                                cparams.n_seq_max,
                                cparams.n_ubatch,
                                1,
                                filter,
                                reuse,
                                params.kv_paged);
                    } else {
                        GGML_ASSERT(!hparams.is_swa_any());

                        res = new llama_kv_cache(
                                *this,
                                hparams,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                cparams.kv_unified,
                                cparams.n_ctx_seq,
                                cparams.n_seq_max,
                                1,
                                hparams.n_swa,
                                hparams.swa_type,
                                filter,
                                nullptr,
                                "",
                                params.kv_paged);
                    }
                }
            }
    }

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add backend sampling layers (if any)
    llm->build_sampling();

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    llm->res->set_outputs(params);

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.moe_experts_path            =*/ nullptr,
        /*.moe_slot_bank               =*/ 0,
        /*.residual_proj_path          =*/ nullptr,
        /*.residual_proj_scale         =*/ 1.0f,
        /*.vocab_only                  =*/ false,
        /*.use_mmap                    =*/ true,
        /*.use_direct_io               =*/ false,
        /*.use_mlock                   =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.partial_load                =*/ false,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_compact_draft_vocab(llama_model * model) {
    if (model != nullptr) {
        model->vocab.release_tokenizer_tables();
    }
}

void llama_free_model(llama_model * model) {
    llama_model_free(model);
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

// 取 token 的**输入** embedding（即 token_embd 的第 token 行），不做任何前向。
//
// 用途：把一段「文本 token + 多模态 embedding」的序列整条当作 embedding 批次送进
// llama_decode()。llama 的 ubatch 只能是「全 token」或「全 embedding」（见
// llama-batch.cpp 的 ubatch_add：embd 缓冲区全有或全无），所以想让图文进同一个前向，
// 唯一的办法是把文本 token 也转成输入向量。
//
// 注意：token 路径在 n_embd_inp != n_embd 时还会补零，这里不处理该情况（直接报错），
// 也不处理 LoRA 对 embedding 的修正 —— 本仓库的多模态路径不用 LoRA。
int32_t llama_model_token_embd(
        const llama_model * model,
        const llama_token * tokens,
        int32_t             n_tokens,
        float *             out) {
    if (model == nullptr || tokens == nullptr || out == nullptr || n_tokens <= 0) {
        return -1;
    }
    const ggml_tensor * t = model->tok_embd;
    if (t == nullptr) {
        LLAMA_LOG_ERROR("%s: 模型没有 token_embd 张量\n", __func__);
        return -1;
    }
    const int32_t n_embd     = model->hparams.n_embd;
    const int32_t n_embd_inp = model->hparams.n_embd_inp();
    if (n_embd_inp != n_embd) {
        LLAMA_LOG_ERROR("%s: n_embd_inp (%d) != n_embd (%d)，暂不支持（需按 token 路径补零）\n",
                        __func__, n_embd_inp, n_embd);
        return -1;
    }
    const bool token_embd_debug = llama_model_config::mb_token_embd_debug_from_env();
    if (token_embd_debug) {
        LLAMA_LOG_INFO("%s: type=%s ne=[%lld,%lld] nb=[%zu,%zu]\n", __func__,
                       ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                       t->nb[0], t->nb[1]);
    }

    // 逐行取回 + 按类型反量化。
    //
    // 为什么这样（CPU 反量化）与 token 路径（GPU 上跑 ggml_get_rows）**逐位相同**：
    // Q4_K 的反量化是逐元素的仿射变换 `d*s*q - dmin*m`，两边用的是同一份查表与同样的
    // float 运算顺序，不涉及任何归约。实测在 1/2/3 个 ubatch 下，两条路径 prompt 末尾的
    // logits 最大绝对差都是 0.000000e+00（见 bench_prefill/test_logits_cmp.cpp）。
    const ggml_type_traits * traits = ggml_get_type_traits(t->type);
    if (traits == nullptr || traits->to_float == nullptr) {
        LLAMA_LOG_ERROR("%s: 类型 %s 没有 to_float，无法反量化\n",
                        __func__, ggml_type_name(t->type));
        return -1;
    }

    const size_t row_bytes = t->nb[1];
    const int64_t n_vocab  = t->ne[1];

    if (token_embd_debug) {
        LLAMA_LOG_INFO("%s: type=%s ne=[%lld,%lld] nb=[%zu,%zu] view_offs=%zu data=%p n_vocab=%lld\n",
                       __func__, ggml_type_name(t->type),
                       (long long) t->ne[0], (long long) t->ne[1],
                       t->nb[0], t->nb[1], (size_t) t->view_offs, t->data, (long long) n_vocab);
    }

    // 逐行取回：tok_embd 可能驻留在 GPU 上，统一走 backend 的 device→host 拷贝。
    // 行与行在词表里可能离得很远，所以不做整段合并。
    std::vector<uint8_t> row(row_bytes);

    for (int32_t i = 0; i < n_tokens; ++i) {
        const llama_token tok = tokens[i];
        if (tok < 0 || (int64_t) tok >= n_vocab) {
            LLAMA_LOG_ERROR("%s: token %d 越界（n_vocab = %lld）\n",
                            __func__, (int) tok, (long long) n_vocab);
            return -1;
        }
        ggml_backend_tensor_get(t, row.data(), (size_t) tok * row_bytes, row_bytes);
        traits->to_float(row.data(), out + (size_t) i * n_embd, n_embd);
    }

    return 0;
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer;
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    return model->hparams.n_swa;
}

int32_t llama_model_n_swa_sink(const llama_model * model) {
    return model ? (int32_t) model->hparams.n_swa_sink : 0;
}

bool llama_model_is_all_swa(const llama_model * model) {
    if (!model || model->hparams.n_swa == 0 || model->hparams.swa_type != LLAMA_SWA_TYPE_STANDARD ||
        model->hparams.n_layer == 0) {
        return false;
    }
    for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
        if (!model->hparams.is_swa(il)) {
            return false;
        }
    }
    return true;
}


uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

// deprecated
int32_t llama_n_ctx_train(const llama_model * model) {
    return llama_model_n_ctx_train(model);
}

// deprecated
int32_t llama_n_embd(const llama_model * model) {
    return llama_model_n_embd(model);
}

// deprecated
int32_t llama_n_layer(const llama_model * model) {
    return llama_model_n_layer(model);
}

// deprecated
int32_t llama_n_head(const llama_model * model) {
    return llama_model_n_head(model);
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_KIMI_LINEAR:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
            return LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_MINICPM4:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_DSPINE:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN4EXP:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

llama_model::residual_proj_snapshot llama_model::get_residual_proj_snapshot() const {
    std::lock_guard<std::mutex> lock(residual_proj_mtx);
    residual_proj_snapshot snap;
    snap.proj  = residual_proj;
    snap.scale = residual_proj ? residual_proj->scale() : 0.0f;
    snap.gen   = residual_proj_gen.load(std::memory_order_acquire);
    return snap;
}

int32_t llama_model::load_residual_proj(const char * path, float scale) {
    if (!std::isfinite(scale)) {
        LLAMA_LOG_ERROR("%s: residual projection scale must be finite\n", __func__);
        return -1;
    }
    if (!path || path[0] == '\0') {
        std::lock_guard<std::mutex> lock(residual_proj_mtx);
        if (residual_proj) {
            residual_proj.reset();
            residual_proj_gen.fetch_add(1, std::memory_order_acq_rel);
            LLAMA_LOG_INFO("[residual-proj] unloaded\n");
        }
        return 0;
    }
    if (hparams.vocab_only || hparams.no_alloc || hparams.n_layer == 0 || hparams.n_embd == 0) {
        LLAMA_LOG_ERROR("%s: model has no active layers/tensors for residual projection\n", __func__);
        return -1;
    }
    try {
        auto next = std::make_shared<llama_residual_proj>();
        next->load_safetensors(
                path,
                (int32_t) hparams.n_layer,
                (int32_t) hparams.n_embd,
                scale,
                [this](int32_t il) { return this->select_buft(il); });
        std::lock_guard<std::mutex> lock(residual_proj_mtx);
        residual_proj = std::move(next);
        residual_proj_gen.fetch_add(1, std::memory_order_acq_rel);
        return 0;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        return -1;
    }
}

int32_t llama_model::set_residual_proj_scale(float scale) {
    if (!std::isfinite(scale)) {
        LLAMA_LOG_ERROR("%s: residual projection scale must be finite\n", __func__);
        return -1;
    }
    std::lock_guard<std::mutex> lock(residual_proj_mtx);
    if (!residual_proj) {
        return scale == 0.0f ? 0 : -1;
    }
    const float prev = residual_proj->scale();
    residual_proj->set_scale(scale);
    if (prev != scale) {
        residual_proj_gen.fetch_add(1, std::memory_order_acq_rel);
        LLAMA_LOG_INFO("[residual-proj] scale %.3f -> %.3f\n", (double) prev, (double) scale);
    }
    return 0;
}

bool llama_model::has_residual_proj() const {
    std::lock_guard<std::mutex> lock(residual_proj_mtx);
    return residual_proj != nullptr;
}

float llama_model::get_residual_proj_scale() const {
    std::lock_guard<std::mutex> lock(residual_proj_mtx);
    return residual_proj ? residual_proj->scale() : 0.0f;
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

int32_t llama_model_load_residual_proj(struct llama_model * model, const char * path, float scale) {
    if (!model) {
        return -1;
    }
    return model->load_residual_proj(path, scale);
}

int32_t llama_model_set_residual_proj_scale(struct llama_model * model, float scale) {
    if (!model) {
        return -1;
    }
    return model->set_residual_proj_scale(scale);
}

bool llama_model_has_residual_proj(const struct llama_model * model) {
    return model ? model->has_residual_proj() : false;
}

float llama_model_get_residual_proj_scale(const struct llama_model * model) {
    return model ? model->get_residual_proj_scale() : 0.0f;
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

bool llama_model_supports_tree_verify(const llama_model * model) {
    if (model == nullptr || llm_arch_is_diffusion(model->arch)) {
        return false;
    }
    if (!llm_arch_is_recurrent(model->arch) && !llm_arch_is_hybrid(model->arch)) {
        return true;
    }
    switch (model->arch) {
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
            return true;
        default:
            return false;
    }
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::load_routed_expert_tensors(llama_model_loader & ml, int n_layers, int n_main, int trunk_flags, int il_start) {
    LLAMA_LOAD_LOCALS;
    if (il_start < 0 || il_start > n_layers) {
        throw std::runtime_error(format("invalid routed expert start layer %d (n_layers=%d)", il_start, n_layers));
    }
    // ── decode 窗口的物理布局：按 (family, 量化档位) 分组，每组一个 base ──────
    //
    // 为什么必须按档位分组：**每个张量的 slot 步长必须等于该层自己的
    // bytes_per_expert**。Q4_K_M 是混合量化 —— 实测 V47 的 down 有 20 层 Q6_K
    // (860160 B/专家)、20 层 Q4_K (589824 B/专家)。若把档位不同的层都 alias 到
    // 同一个 base，非组长的视图会按**自己的**步长寻址：层内读写自洽，但**跨层
    // 会互相覆盖** —— 那是静默错误（不报错、结果错）。
    //
    // 组内所有层同档位，于是可以安全共用一个 base：
    //   base: ne[2] = prefill 容量 + Σ(组内各层宽度)
    //     ├─ prefill view（组内共享）: offset 0,                    ne[2] = prefill 容量
    //     └─ decode view（每层一份） : offset prefill 容量 + Σ前几层, ne[2] = c_il + K
    //
    // prefill 段与各层 decode 窗口**物理分离**（这是「加载/空闲期预热」的前提）：
    // 若两者重叠，prefill 会直接覆盖预热读进去的专家，预热只能在 prefill 之后重做
    // ——那笔读就会串行阻塞首 token。分离后 prefill 只写 [0, prefill 容量)，
    // 各层 decode 窗口 [prefill 容量, …) 不受影响，预热可提前到 prefill 之前。
    //
    // 代价：每组多 `prefill 容量` 个槽位（本模型 256 槽 ≈ 330 MiB/组）。
    // 进图的每个张量 ne[2] 都很小（prefill 容量或 c_il+K），于是 Metal 的
    // mul_mat_id 上限（ne[2] <= 1024）不再把 c 卡在 1024/层数。
    const int64_t dec_c = moe_decode_window();
    // 每层解码视图 = 缓存区 c + 预读暂存区 K。分区见 llama-moe-slot.cpp 的
    // install_prefetch_into_window：预读只在暂存区分配，不会淘汰缓存区条目。
    //
    // **按层宽度**：各层的「容量→miss」曲线差别大（layer 0 要 c≈200 才饱和，多数层
    // c≈96 就饱和），均匀分配会让冷层浪费 slot。逐层宽度由 LLAMA_MOE_LAYER_WINDOWS
    // 指定，见 llama_model::moe_layer_windows()。
    const int64_t k_pf = moe_prefetch_slots();
    const std::vector<int32_t> layer_c = moe_layer_windows();   // 下标 = MoE 层序号
    const bool dec_enabled = dec_c > 0 && !layer_c.empty();
    // 某个模型层号 il 对应的 MoE 窗口总宽度（c_il + K），按 MoE 层序号 (il - il_start) 索引。
    auto width_of = [&](int il) -> int64_t {
        const int moe_idx = il - il_start;
        if (!dec_enabled || moe_idx < 0 || moe_idx >= (int) layer_c.size()) {
            return 0;
        }
        return (int64_t) layer_c[(size_t) moe_idx] + k_pf;
    };
    const int64_t prefill_cap = moe_slot_bank_size();
    const bool phase_reuse = moe_phase_reuse();
    const bool dynamic_window = moe_dynamic_window();
    const int64_t n_pf_banks = moe_prefill_banks();

    constexpr size_t n_fam = llama_moe::expert_families.size();
    // family -> (bytes_per_expert -> 层号升序)
    // A bank belongs to one device; cross-device views cannot share allocation contexts.
    using bank_key = std::tuple<size_t, ggml_type, ggml_backend_dev_t>;
    std::map<bank_key, std::vector<int>> groups[n_fam];
    for (int il = il_start; il < n_layers; ++il) {
        for (size_t fi = 0; fi < n_fam; ++fi) {
            const auto * e = moe_experts_entry(tn(llama_moe::expert_families[fi].tensor, "weight", il).str().c_str());
            if (e) {
                groups[fi][{e->bytes_per_expert, e->type, dev_layer(il)}].push_back(il);
            }
        }
    }

    // Shared zero-evict Prefill/Decode pool: when enabled on a backend supporting
    // wide indirect chunk routes (Hexagon v81/v85 DMA64), allocate only a 1-slot
    // descriptor stub per prefill bank (~1 MiB) instead of 256-slot permanent idle
    // banks (252-768 MiB). Decode-resident experts are read in-place via chunk_routes,
    // and missing experts stream through reclaimable delta chunks freed on Decode.
    bool shared_pf_stub = false;
    if (moe_shared_pf_dec_pool() && dynamic_window && dec_enabled) {
        const bool chunk_paging_on = llama_moe::env::str("LLAMA_MOE_CHUNK_PAGING") == "1";
        const bool baseless_on     = llama_moe::env::str("LLAMA_MOE_BASELESS_POOL") == "1";
        const bool has_packed_dir  = llama_moe::env::nonempty("LLAMA_MOE_HTP_PACKED_DIR");
        const char * reject_reason = nullptr;

        if (phase_reuse) {
            reject_reason = "incompatible with phase_reuse";
        } else if (!chunk_paging_on) {
            reject_reason = "requires LLAMA_MOE_CHUNK_PAGING=1";
        } else if (baseless_on) {
            reject_reason = "incompatible with LLAMA_MOE_BASELESS_POOL=1";
        } else if (!has_packed_dir) {
            reject_reason = "requires offline tiled weights (LLAMA_MOE_HTP_PACKED_DIR)";
        } else if (prefill_cap <= 0 || prefill_cap > 256 || prefill_cap < (int64_t) hparams.n_expert) {
            reject_reason = "prefill slot bank must cover all experts in 1..256";
        }

        bool all_wide_supported = (reject_reason == nullptr);
        bool saw_group = false;
        for (size_t fi = 0; fi < n_fam && all_wide_supported; ++fi) {
            for (const auto & kv : groups[fi]) {
                saw_group = true;
                if (std::get<0>(kv.first) == 0) {
                    all_wide_supported = false;
                    reject_reason = "zero bytes_per_expert in manifest";
                    break;
                }
                ggml_backend_dev_t dev = std::get<2>(kv.first);
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                using wide_ok_fn = bool (*)(ggml_backend_buffer_type_t);
                auto wide_ok = reg ? (wide_ok_fn) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_chunk_routes_wide_supported") : nullptr;
                auto bind_w  = reg ? ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_chunk_routes_bind_wide") : nullptr;
                auto unbind  = reg ? ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_chunk_routes_unbind") : nullptr;
                auto cfd     = reg ? ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_chunk_fd") : nullptr;
                auto bsync   = reg ? ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_buffer_sync") : nullptr;
                ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
                if (!wide_ok || !buft || !wide_ok(buft) || !bind_w || !unbind || !cfd || !bsync) {
                    all_wide_supported = false;
                    reject_reason = "backend lacks wide chunk-routes / buffer-sync procs";
                    break;
                }
            }
        }
        shared_pf_stub = saw_group && all_wide_supported;
        if (!shared_pf_stub) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_SHARED_PF_DEC_POOL=1 requested, falling back to full %lld-slot prefill bank(s) (%s)\n",
                           __func__, (long long) prefill_cap, reject_reason ? reject_reason : "no MoE groups");
        }
    }
    const int64_t prefill_alloc_cap = shared_pf_stub ? 1 : prefill_cap;
    const int64_t prefill_total = prefill_alloc_cap * n_pf_banks;

    // 组长（真正分配内存的那一层）-> 分配的 slot 数。非组长按 prefill 容量建，
    // 稍后统一改写成 base 上的 view。
    std::map<std::string, int64_t> group_slots;
    for (size_t fi = 0; fi < n_fam; ++fi) {
        for (const auto & kv : groups[fi]) {
            // 组内各层的宽度可能不同（按层分配），所以要**逐个累加**，不能用
            // n_members * 单层宽度。
            int64_t group_total = 0;
            for (int il : kv.second) {
                group_total += width_of(il);
            }
            group_slots[tn(llama_moe::expert_families[fi].tensor, "weight", kv.second.front()).str()] =
                (dec_enabled && !dynamic_window)
                    ? (phase_reuse ? std::max(prefill_total, group_total)
                                   : prefill_total + group_total)
                    : prefill_total;
        }
    }
    auto slots_for = [&](const LLM_TN_IMPL & name) -> int64_t {
        const auto it = group_slots.find(name.str());
        return it == group_slots.end() ? prefill_alloc_cap : it->second;
    };

    int n_compact_resident = 0;
    auto create_routed_tensor = [&](const LLM_TN_IMPL & tensor_name,
                                    const std::initializer_list<int64_t> & dims,
                                    int flags) {
        // 专家张量的内容来自 experts（运行时 preadv 写入），跟模型文件无关：
        //  - 必须避开 mmap 的文件映射包装（否则启用 mmap 时落进只读映射，写不进去）
        //  - gguf 里也可能根本没有它（用 strip_experts.py 剥离过），此时按 manifest 合成
        //
        // 这里一律先按「非必需」创建，避免 create_tensor 在 gguf 缺项时直接抛；
        // 找不到来源时再按调用方传的 flags 决定是否报错。
        const bool required = !(flags & TENSOR_NOT_REQUIRED);
        // Only the slot-bank path feeds routed weights from the runtime expert
        // store (pre-packed tiled bytes on the alloc-only buffer). A regular
        // full-GGUF model keeps the normal buffer so the backend can lazily
        // repack it on the first graph.
        ggml_tensor * tensor = moe_slot_bank_enabled()
            ? create_tensor_own_alloc(ml, tensor_name, dims, flags | TENSOR_NOT_REQUIRED)
            : create_tensor         (ml, tensor_name, dims, flags | TENSOR_NOT_REQUIRED);

        const auto * entry = moe_experts_entry(tensor_name.str().c_str());

        if (!tensor && entry && moe_slot_bank_enabled()) {
            tensor = create_expert_tensor_from_manifest(ml, tensor_name, dims, entry->type);
        }
        if (!tensor) {
            if (required && moe_slot_bank_enabled()) {
                throw std::runtime_error(format(
                    "routed tensor '%s' is in neither the GGUF nor the MoE experts",
                    tensor_name.str().c_str()));
            }
            return tensor;
        }
        if (!moe_slot_bank_enabled()) {
            if (ml.try_mark_resident_expert_compact(tensor)) {
                ++n_compact_resident;
            }
            return tensor;
        }
        if (!entry) {
            throw std::runtime_error(format(
                "MoE experts is missing routed tensor '%s'",
                tensor_name.str().c_str()));
        }
        // 核对「dims x 类型」的字节数 == experts 记录的 每专家字节 x 专家数。
        // 模型的 expert_count 或量化档位与 experts 不一致时，这里立刻暴露，
        // 而不是等到运行时读到错位字节（那种错是静默的）。
        if (ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) n_expert) {
            throw std::runtime_error(format(
                "expert tensor '%s' byte size mismatch: tensor=%zu experts=%zu",
                tensor_name.str().c_str(), ggml_nbytes(tensor),
                entry->bytes_per_expert * (size_t) n_expert));
        }

        ml.virtualize_expert_tensor(
            tensor,
            n_expert,
            slots_for(tensor_name),
            entry->type,
            entry->bytes_per_expert,
            entry->compact_q3k);
        return tensor;
    };

    const bool allow_fused_gate_up =
        (llama_moe::moe_model_spec_for(arch).expert_layouts & llama_moe::MOE_MODEL_LAYOUT_BIT_FUSED) != 0;

    auto create_routed_gate_up = [&](llama_layer & layer, int il, int64_t n_ff_exp, int flags) {
        if (allow_fused_gate_up) {
            layer.ffn_gate_up_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il),
                { n_embd, n_ff_exp * 2, n_expert },
                TENSOR_NOT_REQUIRED | flags);
        }
        if (!layer.ffn_gate_up_exps) {
            layer.ffn_gate_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il),
                { n_embd, n_ff_exp, n_expert },
                flags);
            layer.ffn_up_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il),
                { n_embd, n_ff_exp, n_expert },
                flags);
        }
    };

    const int64_t n_ff_exp_default = hparams.n_ff_exp ? hparams.n_ff_exp : n_ff / n_expert_used;
    for (int il = il_start; il < n_layers; ++il) {
        const int flags = il < n_main ? trunk_flags : 0;
        const int64_t n_ff_exp_il = ((size_t) il < hparams.n_ff_exp_arr.size() && hparams.n_ff_exp_arr[(size_t) il] > 0)
            ? (int64_t) hparams.n_ff_exp_arr[(size_t) il]
            : n_ff_exp_default;
        auto & layer = layers[il];
        layer.ffn_down_exps = create_routed_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il),
                { n_ff_exp_il, n_embd, n_expert }, flags);
        create_routed_gate_up(layer, il, n_ff_exp_il, flags);
    }

    if (!moe_slot_bank_enabled() && n_compact_resident > 0 && !ml.no_alloc) {
        LLAMA_LOG_INFO("%s: auto-marked %d resident Q3_K routed expert tensor(s) as Q3_K_COMPACT\n",
            __func__, n_compact_resident);
    }

    // 每组一个物理 base，组内后层是它的 view（RAM = base，而不是每组一个 base × 组内层数）。
    //
    // 名字很关键：运行时 `bind()` 按张量名查 experts，所以 prefill 视图必须沿用
    // 原始 GGUF 名；decode 视图加 `.dec` 后缀，由 `moe_experts_entry()` 剥掉再查。
    if (moe_slot_bank_enabled()) {
        const auto & fams = llama_moe_detail::expert_members;

        size_t resident = 0;
        int n_win = 0;
        int n_grp = 0;

        for (size_t fi = 0; fi < n_fam; ++fi) {
            for (const auto & kv : groups[fi]) {
                const std::vector<int> & members = kv.second;
                if (members.empty()) {
                    continue;
                }
                const int first = members.front();
                ggml_tensor * base = layers[first].*fams[fi].prefill;
                if (!base) {
                    continue;
                }
                const auto * e = moe_experts_entry(ggml_get_name(base));
                if (!e || e->bytes_per_expert == 0) {
                    throw std::runtime_error(format(
                        "MoE base '%s' has no usable experts entry", ggml_get_name(base)));
                }
                if (e->bytes_per_expert != std::get<0>(kv.first)) {
                    throw std::runtime_error(format(
                        "MoE group for '%s' has inconsistent expert bytes", ggml_get_name(base)));
                }
                resident += ggml_nbytes(base);
                n_grp++;

                int64_t group_total = 0;
                if (dec_enabled && !dynamic_window) {
                    for (int il : members) {
                        group_total += width_of(il);
                    }
                }
                // Under phase_reuse, place prefill banks at the tail [group_total - prefill_total, group_total)
                // when the decode pool is larger than prefill_total. Early MoE layers (0..3) have the widest
                // expert dispersion and suffer the most from losing prefill-warm & cross-turn decode cache;
                // overlapping only the concentrated tail layers keeps layers 0..(N-4) hot across turns.
                const int64_t pf_base_slot = (phase_reuse && dec_enabled && !dynamic_window && group_total >= prefill_total)
                    ? (group_total - prefill_total) : 0;

                // 组内非组长的张量先转成 base 的 view —— 不这么做它们会真的分配内存，
                // RAM 会变成「每组 base + 组内层数 × prefill 容量」。
                // n_pf_banks==2 时按层号奇偶分别指到 Bank 0 / Bank 1（相对 pf_base_slot）。
                for (size_t j = 1; j < members.size(); ++j) {
                    ggml_tensor * t = layers[members[j]].*fams[fi].prefill;
                    if (t) {
                        const int64_t bank_id = (n_pf_banks > 1) ? (members[j] % n_pf_banks) : 0;
                        ml.alias_expert_slot_tensor(
                            t, base, (size_t) (pf_base_slot + bank_id * prefill_alloc_cap) * e->bytes_per_expert);
                    }
                }

                // 组长的张量就是 base 本身（ne[2] = 组的容量），必须换成 view 才能进图：
                // 否则 base 的 ne[2] 可能 > 1024，Metal 的 mul_mat_id 会断言崩溃。
                for (size_t j = 0; j < members.size(); ++j) {
                    auto & L = layers[members[j]];
                    if (j == 0) {
                        const std::string orig = ggml_get_name(base);
                        ggml_set_name(base, (orig + ".base").c_str());
                        const int64_t bank_id = (n_pf_banks > 1) ? (members[j] % n_pf_banks) : 0;
                        L.*fams[fi].prefill = ml.window_expert_slot_tensor(
                            orig.c_str(), base, pf_base_slot + bank_id * prefill_alloc_cap, prefill_alloc_cap, e->bytes_per_expert);
                    }
                    n_win++;
                    if (dec_enabled && !dynamic_window) {
                        const std::string n2 = format("%s.dec", ggml_get_name(L.*fams[fi].prefill));
                        // 偏移 = prefill 段之后（非复用时）或 0（复用时，prefill 段在尾部）
                        // + 组内**前面各层**宽度之和（各层宽度可能不同）。
                        int64_t off = phase_reuse ? 0 : prefill_total;
                        for (size_t k2 = 0; k2 < j; ++k2) {
                            off += width_of(members[k2]);
                        }
                        const int64_t wj = width_of(members[j]);
                        L.*fams[fi].decode = ml.window_expert_slot_tensor(
                            n2.c_str(), base, off, wj, e->bytes_per_expert);
                    }
                }
            }
        }

        moe_set_prefill_bank_slots((int32_t) prefill_alloc_cap);
        moe_set_prefill_bank_bytes(resident);
        if (shared_pf_stub) {
            LLAMA_LOG_INFO("%s: shared Prefill/Decode pool enabled: prefill bank stub=%lld slot(s)/bank (%.2f MiB resident vs %.2f MiB full)\n",
                           __func__, (long long) prefill_alloc_cap,
                           resident / 1024.0 / 1024.0,
                           (double) resident * (double) prefill_cap / (double) prefill_alloc_cap / 1024.0 / 1024.0);
        }
        if (phase_reuse && dec_enabled && !dynamic_window) {
            LLAMA_LOG_INFO("%s: phase-reuse enabled: prefill banks placed at pool tail; disjoint layers retain prefill warming\n", __func__);
        }
        LLAMA_LOG_INFO(
            "%s: MoE bank %d groups (family x quant), %.2f MiB resident; %d prefill windows (banks=%lld)%s\n",
            __func__, n_grp, resident / 1024.0 / 1024.0, n_win, (long long) n_pf_banks,
            dynamic_window ? " (dynamic decode arena: owned by slot runtime)"
                           : (dec_enabled ? format(", %d decode windows (c=%d, 按层宽度 %s)",
                                 n_win, (int) dec_c,
                                 llama_moe::env::present("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off").c_str()
                                          : " (no decode windows)"));
    }
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;
    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}
