

#include "token2wav-impl.h"
#include "token2wav-profile.h"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <cmath>
#include "ggml-backend.h"

// Function pointer types for CUDA backend extensions (queried via proc address)
// These types are not exposed by the public ggml API; declare them locally
typedef void (*ggml_backend_cuda_set_allow_batched_add_t)(ggml_backend_t backend, bool allow);
typedef void (*ggml_backend_cuda_set_disable_graph_t)(ggml_backend_t backend, bool disable);
#include "ggml.h"
#include "gguf.h"
#include <chrono>
#include <fstream>
#include <random>
#include <unordered_map>

#if defined(ENABLE_COREML) && defined(__APPLE__)
#include "coreml/coreml_t2w_dit.h"
#endif
#include <vector>
#include "ggml-cpu.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#include <cstring>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include "ggml-alloc.h"
#include <algorithm>
#include <random>

#ifndef ENABLE_STDERR_LOG
#define ENABLE_STDERR_LOG 0
#endif

// token2wav 每次调用图的形状完全固定（chunk_size、n_timesteps、head_dim 都是编译期常量，
// KV cache 到达 max_t_cache 后也不再增长），因此 ggml-cuda 对 GGML_OP_ADD 的
// "src[1]->ne[1]>1 -> disable CUDA graph" 这条保守防御不适用。ggml-cuda 提供了
// per-backend-instance 的 opt-in 扩展 "ggml_backend_cuda_set_allow_batched_add"，
// 通过 ggml_backend_reg_get_proc_address 动态查询。这样：
//   - 只影响当前这一条 CUDA backend 实例（t2m / vocoder），不会以 env/setenv 的方式
//     污染整个进程；同进程内 llama.cpp decoder 等其他模块完全不受影响。
//   - 扩展点不存在时（老版本 ggml、或非 CUDA 构建、或 ggml-cuda 未启用 USE_CUDA_GRAPH），
//     proc_address 返回 nullptr，本函数直接 no-op，继续走原来的 eager 路径。
// 用户仍可通过导出 GGML_CUDA_DISABLE_GRAPHS=1 在运行时全局禁用 CUDA Graph。
static void omni_set_cuda_batched_add(ggml_backend_t backend, bool allow) {
    if (!backend) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return;
    }
    auto setter = (ggml_backend_cuda_set_allow_batched_add_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_allow_batched_add");
    if (setter) {
        setter(backend, allow);
    }
}
static inline void omni_try_enable_cuda_batched_add(ggml_backend_t backend) {
    omni_set_cuda_batched_add(backend, /*allow=*/true);
}

// Temporarily bypass CUDA graph capture on this backend for a single compute call,
// so that ONE graph ("gf_last" in token2wav's case) can run in eager mode WITHOUT
// polluting the hot graph's properties cache / evicting its cached instance.
// Becomes a no-op when the ggml-cuda build does not expose this setter.
static void omni_set_cuda_disable_graph(ggml_backend_t backend, bool disable) {
    if (!backend) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return;
    }
    auto setter = (ggml_backend_cuda_set_disable_graph_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_disable_graph");
    if (setter) {
        setter(backend, disable);
    }
}

static std::string omni_t2w_to_lower(const std::string & s) {
    std::string out = s;
    for (char & ch : out) {
        ch = (char) std::tolower(static_cast<unsigned char>(ch));
    }
    return out;
}

static bool omni_t2w_starts_with_ci(const char * name, const char * prefix) {
    if (!name || !prefix) {
        return false;
    }
    while (*prefix) {
        if (*name == '\0') {
            return false;
        }
        if (std::tolower(static_cast<unsigned char>(*name)) != std::tolower(static_cast<unsigned char>(*prefix))) {
            return false;
        }
        ++name;
        ++prefix;
    }
    return true;
}

static bool omni_t2w_dev_is_htp(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    const char * name = ggml_backend_dev_name(dev);
    const char * desc = ggml_backend_dev_description(dev);
    if (omni_t2w_starts_with_ci(name, "htp") || omni_t2w_starts_with_ci(name, "hexagon")) {
        return true;
    }
    if (desc && (std::strstr(desc, "Hexagon") != nullptr || std::strstr(desc, "HTP") != nullptr)) {
        return true;
    }
    return false;
}

static bool omni_t2w_dev_is_vulkan(ggml_backend_dev_t dev) {
    return dev && omni_t2w_starts_with_ci(ggml_backend_dev_name(dev), "vulkan");
}

static bool omni_t2w_dev_is_cuda(ggml_backend_dev_t dev) {
    return dev && omni_t2w_starts_with_ci(ggml_backend_dev_name(dev), "cuda");
}

static bool omni_t2w_dev_is_metal(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    const char * name = ggml_backend_dev_name(dev);
    return omni_t2w_starts_with_ci(name, "metal") || omni_t2w_starts_with_ci(name, "mtl");
}

static bool omni_t2w_env_is_disabled(const char * val) {
    if (!val || val[0] == '\0') {
        return false;
    }
    const std::string lower = omni_t2w_to_lower(val);
    return lower == "0" || lower == "false" || lower == "off" || lower == "no";
}

static bool omni_t2w_env_is_enabled(const char * val) {
    if (!val || val[0] == '\0') {
        return false;
    }
    const std::string lower = omni_t2w_to_lower(val);
    return lower == "1" || lower == "true" || lower == "on" || lower == "yes";
}

static bool omni_t2w_backend_is_vulkan(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    return omni_t2w_dev_is_vulkan(ggml_backend_get_device(backend));
}

static bool omni_t2w_backend_is_cuda(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    return omni_t2w_dev_is_cuda(ggml_backend_get_device(backend));
}

static int64_t omni_t2w_fm_att_cache_max_t() {
    const char * env = std::getenv("TOKEN2WAV_FM_MAX_T_CACHE");
    if (env && env[0] != '\0') {
        errno = 0;
        char * end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (errno == 0 && end != env && v > 0) {
            while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
                ++end;
            }
            if (*end == '\0') {
                return static_cast<int64_t>(v);
            }
        }
    }
    return 600;
}

static bool omni_t2w_backend_supports_flash_attn(ggml_backend_t backend, int head_dim) {
    const char * env = std::getenv("OMNI_T2W_FLASH_ATTN");
    if (omni_t2w_env_is_disabled(env)) {
        return false;
    }
    if (!backend || head_dim <= 0 || (head_dim % 8) != 0) {
        return false;
    }
    // On CPU, F32-KV flash_attn_ext is slightly slower than GEMM softmax on short
    // DiT chunks; default to device backends unless explicitly opted in via env.
    if (ggml_backend_is_cpu(backend) && !omni_t2w_env_is_enabled(env)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return false;
    }
    ggml_init_params p{};
    p.mem_size   = 16 * ggml_tensor_overhead() + 4096;
    p.mem_buffer = nullptr;
    p.no_alloc   = true;
    ggml_context * ctx = ggml_init(p);
    if (!ctx) {
        return false;
    }
    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 4, 2, 2);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 16, 2, 2);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 16, 2, 2);
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
    const bool ok = ggml_backend_dev_supports_op(dev, fa);
    ggml_free(ctx);
    return ok;
}

bool omni::flow::token2wav_backend_supports_flash_attn(ggml_backend_t backend, int head_dim) {
    return omni_t2w_backend_supports_flash_attn(backend, head_dim);
}

void omni::flow::token2wav_load_backends() {
    static std::once_flag once;
    std::call_once(once, []() {
        ggml_backend_load_all();
    });
}

static int omni_t2w_default_threads() {
#if defined(__ANDROID__)
    int threads = 4;
#else
    int threads = 8;
#endif
    if (const char * env = std::getenv("TOKEN2WAV_THREADS")) {
        if (env[0] != '\0') {
            try {
                const int parsed = std::stoi(env);
                if (parsed > 0 && parsed <= 256) {
                    threads = parsed;
                }
            } catch (...) {
            }
        }
    }
    return threads;
}

// Compute tight metadata context size for ggml_init(no_alloc = true) with generous headroom.
static size_t omni_t2w_ctx_mem_size(size_t max_tensors,
                                    size_t n_graphs_primary,
                                    size_t graph_nodes_primary,
                                    size_t graph_nodes_alloc = 0) {
    size_t bytes = max_tensors * ggml_tensor_overhead();
    if (n_graphs_primary > 0 && graph_nodes_primary > 0) {
        bytes += n_graphs_primary * ggml_graph_overhead_custom(graph_nodes_primary, false);
    }
    if (graph_nodes_alloc > 0) {
        bytes += ggml_graph_overhead_custom(graph_nodes_alloc, false);
    }
    bytes += 4ull * 1024ull * 1024ull;
    return bytes;
}

// Safe backend selector for token2wav modules:
// - Supports "cpu", "vulkan", "cuda", "metal", "gpu", "auto" (with optional ":N" index).
// - ALWAYS skips Hexagon HTP devices ("HTP*") so token2wav never hijacks HTP0 from the LLM.
// - When allow_vulkan == false (vocoder), cleanly falls back to CPU on Vulkan-only devices
//   because ggml-vulkan does not implement GGML_OP_PAD_REFLECT_1D.
static ggml_backend_t omni_t2w_init_backend(const std::string & device,
                                            bool                allow_vulkan,
                                            std::string &       backend_name_out,
                                            const char *        tag) {
    omni::flow::token2wav_load_backends();

    const std::string dev_lower = omni_t2w_to_lower(device);
    std::string       kind      = dev_lower;
    int               dev_idx   = 0;
    const size_t      colon_pos = dev_lower.find(':');
    if (colon_pos != std::string::npos) {
        kind = dev_lower.substr(0, colon_pos);
        if (colon_pos + 1 < dev_lower.size()) {
            try {
                dev_idx = std::stoi(dev_lower.substr(colon_pos + 1));
                if (dev_idx < 0) {
                    dev_idx = 0;
                }
            } catch (...) {
                dev_idx = 0;
            }
        }
    }

    auto init_cpu = [&]() -> ggml_backend_t {
        return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    };

    auto pick_by_predicate = [&](auto pred, int want_idx) -> ggml_backend_t {
        const size_t n_dev   = ggml_backend_dev_count();
        int          matched = 0;
        ggml_backend_dev_t first_match = nullptr;
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (!d || omni_t2w_dev_is_htp(d)) {
                continue;
            }
            if (!pred(d)) {
                continue;
            }
            if (!first_match) {
                first_match = d;
            }
            if (matched == want_idx) {
                ggml_backend_t b = ggml_backend_dev_init(d, nullptr);
                if (b) {
                    return b;
                }
            }
            ++matched;
        }
        if (first_match && want_idx > 0) {
            return ggml_backend_dev_init(first_match, nullptr);
        }
        return nullptr;
    };

    ggml_backend_t backend = nullptr;

    if (kind == "cpu") {
        backend = init_cpu();
    } else if (kind == "cuda") {
#ifdef GGML_USE_CUDA
        backend = ggml_backend_cuda_init(dev_idx);
#endif
        if (!backend) {
            backend = pick_by_predicate([](ggml_backend_dev_t d) { return omni_t2w_dev_is_cuda(d); }, dev_idx);
        }
        if (!backend) {
            backend = init_cpu();
        }
    } else if (kind == "metal" || kind == "mtl") {
        backend = pick_by_predicate([](ggml_backend_dev_t d) { return omni_t2w_dev_is_metal(d); }, dev_idx);
        if (!backend) {
            backend = init_cpu();
        }
    } else if (kind == "vulkan" || kind == "vk") {
        if (!allow_vulkan) {
            std::fprintf(stderr, "%s: Vulkan backend lacks GGML_OP_PAD_REFLECT_1D for vocoder; falling back to CPU\n",
                         tag ? tag : "token2wav");
            backend = init_cpu();
        } else {
            backend = pick_by_predicate([](ggml_backend_dev_t d) { return omni_t2w_dev_is_vulkan(d); }, dev_idx);
            if (!backend) {
                backend = init_cpu();
            }
        }
    } else if (kind == "gpu" || kind == "auto" || kind.empty()) {
#ifdef GGML_USE_CUDA
        backend = ggml_backend_cuda_init(dev_idx);
#endif
        if (!backend) {
            backend = pick_by_predicate(
                [allow_vulkan](ggml_backend_dev_t d) {
                    if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                        return false;
                    }
                    if (!allow_vulkan && omni_t2w_dev_is_vulkan(d)) {
                        return false;
                    }
                    return true;
                },
                dev_idx);
        }
        if (!backend) {
            backend = pick_by_predicate(
                [allow_vulkan](ggml_backend_dev_t d) {
                    if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                        return false;
                    }
                    if (!allow_vulkan && omni_t2w_dev_is_vulkan(d)) {
                        return false;
                    }
                    return true;
                },
                dev_idx);
        }
        if (!backend) {
            backend = init_cpu();
        }
    } else {
        if (omni_t2w_starts_with_ci(device.c_str(), "htp") || omni_t2w_starts_with_ci(device.c_str(), "hexagon")) {
            std::fprintf(stderr, "%s: refusing HTP device '%s' for token2wav; falling back to CPU\n",
                         tag ? tag : "token2wav", device.c_str());
            backend = init_cpu();
        } else if (!allow_vulkan && omni_t2w_starts_with_ci(device.c_str(), "vulkan")) {
            std::fprintf(stderr, "%s: Vulkan device '%s' unsupported for vocoder; falling back to CPU\n",
                         tag ? tag : "token2wav", device.c_str());
            backend = init_cpu();
        } else {
            ggml_backend_dev_t d = ggml_backend_dev_by_name(device.c_str());
            if (d && !omni_t2w_dev_is_htp(d) && (allow_vulkan || !omni_t2w_dev_is_vulkan(d))) {
                backend = ggml_backend_dev_init(d, nullptr);
            }
            if (!backend) {
                backend = init_cpu();
            }
        }
    }

    if (backend) {
        backend_name_out = ggml_backend_name(backend);
        omni_try_enable_cuda_batched_add(backend);
    } else {
        backend_name_out.clear();
    }
    std::fprintf(stderr, "%s: init_backend device=%s -> backend=%s\n", tag ? tag : "token2wav", device.c_str(),
                 backend ? backend_name_out.c_str() : "null");
    return backend;
}

#if ENABLE_STDERR_LOG
#ifndef LOG_ERROR
#define LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#endif
#ifndef LOG_INFO
#define LOG_INFO(...) std::fprintf(stderr, __VA_ARGS__)
#endif
#else
#ifndef LOG_ERROR
#define LOG_ERROR(...) \
    do {               \
    } while (0)
#endif
#ifndef LOG_INFO
#define LOG_INFO(...) \
    do {              \
    } while (0)
#endif
#endif

namespace omni {
namespace flow {
namespace {
// 用于根据token ids生成嵌入特征(CTB)
ggml_tensor * flow_build_token_embedding_ctb(ggml_context * ctx,
                                        ggml_tensor *  token_embedding_weight,
                                        ggml_tensor *  token_ids_tb_i32,
                                        int32_t        input_size) {
    if (ctx == nullptr || token_embedding_weight == nullptr || token_ids_tb_i32 == nullptr) {
        return nullptr;
    }
    const int64_t T = token_ids_tb_i32->ne[0];
    const int64_t B = token_ids_tb_i32->ne[1];
    ggml_tensor * ids_1d = ggml_reshape_1d(ctx, token_ids_tb_i32, T * B);
    ggml_tensor * emb_2d = ggml_get_rows(ctx, token_embedding_weight, ids_1d);
    ggml_tensor * emb_3d = ggml_reshape_3d(ctx, emb_2d, input_size, T, B);
    return ggml_cont(ctx, emb_3d);
}
}  // namespace
// 用于对spk向量做L2归一化(CB)
ggml_tensor * flow_build_l2_normalize_cb(ggml_context * ctx, ggml_tensor * x_cb, float eps) {
    if (ctx == nullptr || x_cb == nullptr) {
        return nullptr;
    }
    ggml_tensor * sq       = ggml_sqr(ctx, x_cb);
    ggml_tensor * sum_1b   = ggml_sum_rows(ctx, sq);
    // Avoid an uninitialized 1-element leaf under no_alloc=true graphs (whose
    // gallocr slot would otherwise be reused as scratch and corrupt spk norm).
    ggml_tensor * denom_1b = ggml_sqrt(ctx, ggml_scale_bias(ctx, sum_1b, 1.0f, eps));
    ggml_tensor * denom_cb = ggml_repeat(ctx, denom_1b, x_cb);
    ggml_tensor * y        = ggml_div(ctx, x_cb, denom_cb);
    return ggml_cont(ctx, y);
}
namespace {
// 用于给CB矩阵加bias
ggml_tensor * flow_build_add_bias_2d(ggml_context * ctx, ggml_tensor * y_cb, ggml_tensor * bias_c) {
    if (ctx == nullptr || y_cb == nullptr) {
        return nullptr;
    }
    if (bias_c == nullptr) {
        return y_cb;
    }
    ggml_tensor * bias_2d  = ggml_reshape_2d(ctx, bias_c, bias_c->ne[0], 1);
    ggml_tensor * tmpl     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, y_cb->ne[0], y_cb->ne[1]);
    ggml_tensor * bias_rep = ggml_repeat(ctx, bias_2d, tmpl);
    return ggml_add(ctx, y_cb, bias_rep);
}
ggml_tensor * flow_build_linear_ctb(ggml_context * ctx, ggml_tensor * x_ctb, ggml_tensor * w_in_out, ggml_tensor * b_out) {
    // 用于线性投影(CTB)
    ggml_tensor * y = flow_matching::build_linear(ctx, x_ctb, w_in_out, b_out);
    return y ? ggml_cont(ctx, y) : nullptr;
}
ggml_tensor * flow_build_linear_cb(ggml_context * ctx, ggml_tensor * x_cb, ggml_tensor * w_in_out, ggml_tensor * b_out) {
    // 用于线性投影(CB)
    ggml_tensor * y = flow_matching::build_linear(ctx, x_cb, w_in_out, b_out);
    return y ? ggml_cont(ctx, y) : nullptr;
}
}  // namespace
flowCausalMaskedDiffWithXvec::flowCausalMaskedDiffWithXvec(
    int32_t                                                            input_size,
    int32_t                                                            output_size,
    int32_t                                                            spk_embed_dim,
    int32_t                                                            vocab_size,
    std::shared_ptr<upsample_encoder_v2::ueUpsampleConformerEncoderV2> encoder,
    std::shared_ptr<flow_matching::fmCausalConditionalCFM>             decoder) :
    input_size_(input_size),
    output_size_(output_size),
    spk_embed_dim_(spk_embed_dim),
    vocab_size_(vocab_size),
    encoder_(std::move(encoder)),
    decoder_(std::move(decoder)) {}
void flowCausalMaskedDiffWithXvec::set_parameters(ggml_tensor * token_embedding_weight,
                                                  ggml_tensor * spk_affine_weight,
                                                  ggml_tensor * spk_affine_bias,
                                                  ggml_tensor * encoder_proj_weight,
                                                  ggml_tensor * encoder_proj_bias) {
    token_embedding_weight_ = token_embedding_weight;
    spk_affine_weight_      = spk_affine_weight;
    spk_affine_bias_        = spk_affine_bias;
    encoder_proj_weight_    = encoder_proj_weight;
    encoder_proj_bias_      = encoder_proj_bias;
}
flowSetupCacheOut flowCausalMaskedDiffWithXvec::build_setup_cache_graph(
    ggml_context *              ctx,
    ggml_tensor *               token_ids_tb_i32,
    ggml_tensor *               mel_ctb_f32,
    ggml_tensor *               spk_cb_f32,
    int                         n_timesteps,
    float                       temperature,
    flow_matching::fmCFMCache * estimator_cache_out) const {
    flowSetupCacheOut out{};
    if (ctx == nullptr || token_ids_tb_i32 == nullptr || mel_ctb_f32 == nullptr || spk_cb_f32 == nullptr) {
        return out;
    }
    if (!encoder_ || !decoder_) {
        return out;
    }
    // setup_cache: 先跑encoder得到mu，再用decoder生成feat和缓存
    ggml_tensor * xs_ctb = flow_build_token_embedding_ctb(ctx, token_embedding_weight_, token_ids_tb_i32, input_size_);
    ggml_tensor * spk_norm_cb = flow_build_l2_normalize_cb(ctx, spk_cb_f32, 1e-12f);
    ggml_tensor * spk_proj_cb = flow_build_linear_cb(ctx, spk_norm_cb, spk_affine_weight_, spk_affine_bias_);
    auto enc_out = encoder_->forward_chunk(ctx, xs_ctb, false, nullptr, nullptr);
    ggml_tensor * mu_ctb = flow_build_linear_ctb(ctx, enc_out.ys_ctb, encoder_proj_weight_, encoder_proj_bias_);
    out.mu_ctb = mu_ctb;
    flow_matching::fmCFMCache   tmp_cache;
    flow_matching::fmCFMCache * cache_out_ptr = estimator_cache_out ? estimator_cache_out : &tmp_cache;
    if (cache_out_ptr) {
        cache_out_ptr->clear();
    }
    ggml_tensor * feat_ctb = decoder_->build_forward_chunk_graph(ctx, mu_ctb, spk_proj_cb, mel_ctb_f32, n_timesteps,
                                                                 temperature, nullptr, cache_out_ptr);
    out.feat_ctb            = ggml_cont(ctx, feat_ctb);
    out.conformer_cnn_cache = enc_out.new_cnn_cache_ctb;
    out.conformer_att_cache = enc_out.new_att_cache;
    out.estimator_cache     = cache_out_ptr;
    return out;
}
flowEncoderOnlyOut flowCausalMaskedDiffWithXvec::build_inference_chunk_encoder_only_graph(
    ggml_context * ctx,
    ggml_tensor *  token_ids_tb_i32,
    ggml_tensor *  spk_cb_f32,
    bool           last_chunk,
    ggml_tensor *  conformer_cnn_cache_in,
    ggml_tensor *  conformer_att_cache_in) const {
    flowEncoderOnlyOut out{};
    if (ctx == nullptr || token_ids_tb_i32 == nullptr || spk_cb_f32 == nullptr) {
        return out;
    }
    if (!encoder_) {
        return out;
    }
    // ANE 路径：仅 encoder + projector + spk affine，跳过 decoder/CFG/ODE。
    // 与 build_inference_chunk_graph 前 4 步语义完全一致。
    ggml_tensor * xs_ctb       = flow_build_token_embedding_ctb(ctx, token_embedding_weight_, token_ids_tb_i32, input_size_);
    ggml_tensor * spk_norm_cb  = flow_build_l2_normalize_cb(ctx, spk_cb_f32, 1e-12f);
    ggml_tensor * spk_proj_cb  = flow_build_linear_cb(ctx, spk_norm_cb, spk_affine_weight_, spk_affine_bias_);
    auto enc_out               = encoder_->forward_chunk(ctx, xs_ctb, last_chunk, conformer_cnn_cache_in, conformer_att_cache_in);
    ggml_tensor * mu_ctb       = flow_build_linear_ctb(ctx, enc_out.ys_ctb, encoder_proj_weight_, encoder_proj_bias_);
    out.mu_ctb              = ggml_cont(ctx, mu_ctb);
    out.spk_proj_cb         = ggml_cont(ctx, spk_proj_cb);
    out.conformer_cnn_cache = enc_out.new_cnn_cache_ctb;
    out.conformer_att_cache = enc_out.new_att_cache;
    return out;
}
flowInferenceChunkOut flowCausalMaskedDiffWithXvec::build_inference_chunk_graph(
    ggml_context *                                           ctx,
    ggml_tensor *                                            token_ids_tb_i32,
    ggml_tensor *                                            spk_cb_f32,
    bool                                                     last_chunk,
    ggml_tensor *                                            conformer_cnn_cache_in,
    ggml_tensor *                                            conformer_att_cache_in,
    const flow_matching::fmCFMCache *                        estimator_cache_in,
    int                                                      n_timesteps,
    float                                                    temperature,
    flow_matching::fmCFMCache *                              estimator_cache_out,
    bool                                                     reuse_trimmed_att_cache,
    const std::vector<flow_matching::fmPrecomputedStepAda> * precomputed_ada,
    bool                                                     use_flash_attn) const {
    flowInferenceChunkOut out{};
    if (ctx == nullptr || token_ids_tb_i32 == nullptr || spk_cb_f32 == nullptr) {
        return out;
    }
    if (!encoder_ || !decoder_) {
        return out;
    }
    // inference_chunk: 复用conformer/CFM缓存进行流式推理
    ggml_tensor * xs_ctb = flow_build_token_embedding_ctb(ctx, token_embedding_weight_, token_ids_tb_i32, input_size_);
    ggml_tensor * spk_norm_cb = flow_build_l2_normalize_cb(ctx, spk_cb_f32, 1e-12f);
    ggml_tensor * spk_proj_cb = flow_build_linear_cb(ctx, spk_norm_cb, spk_affine_weight_, spk_affine_bias_);
    auto enc_out = encoder_->forward_chunk(ctx, xs_ctb, last_chunk, conformer_cnn_cache_in, conformer_att_cache_in);
    ggml_tensor * mu_ctb = flow_build_linear_ctb(ctx, enc_out.ys_ctb, encoder_proj_weight_, encoder_proj_bias_);
    ggml_tensor * cond_ctb = ggml_scale(ctx, mu_ctb, 0.0f);
    flow_matching::fmCFMCache   tmp_cache;
    flow_matching::fmCFMCache * cache_out_ptr = estimator_cache_out ? estimator_cache_out : &tmp_cache;
    if (cache_out_ptr) {
        cache_out_ptr->clear();
    }
    ggml_tensor * feat_ctb = decoder_->build_forward_chunk_graph(ctx, mu_ctb, spk_proj_cb, cond_ctb, n_timesteps,
                                                                 temperature, estimator_cache_in, cache_out_ptr,
                                                                 reuse_trimmed_att_cache, precomputed_ada,
                                                                 use_flash_attn);
    out.feat_ctb            = ggml_cont(ctx, feat_ctb);
    out.conformer_cnn_cache = enc_out.new_cnn_cache_ctb;
    out.conformer_att_cache = enc_out.new_att_cache;
    out.estimator_cache     = cache_out_ptr;
    return out;
}
}  // namespace flow
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
// 读取 attention 缓存的最大长度配置
int64_t fm_attn_cache_max_t_default() {
    return omni_t2w_fm_att_cache_max_t();
}
// 从时间维尾部截取一段 view
ggml_tensor * fm_attn_tail_view_time_dim(ggml_context * ctx, ggml_tensor * x_dhtb, int64_t t_keep) {
    if (!x_dhtb) {
        return nullptr;
    }
    const int64_t D = x_dhtb->ne[0];
    const int64_t H = x_dhtb->ne[1];
    const int64_t T = x_dhtb->ne[2];
    const int64_t B = x_dhtb->ne[3];
    if (t_keep <= 0 || t_keep >= T) {
        return x_dhtb;
    }
    const int64_t drop = T - t_keep;
    const size_t  off  = (size_t) drop * x_dhtb->nb[2];
    return ggml_view_4d(ctx, x_dhtb, D, H, t_keep, B, x_dhtb->nb[1], x_dhtb->nb[2], x_dhtb->nb[3], off);
}
// 把通道维 reshape 成 head 维度
ggml_tensor * fm_attn_reshape_heads_4d(ggml_context * ctx, ggml_tensor * x, int head_dim, int num_heads, int64_t T, int64_t B) {
    if (!x) {
        return nullptr;
    }
    return ggml_reshape_4d(ctx, x, head_dim, num_heads, T, B);
}
ggml_tensor * fm_attn_flatten_heads_qk(ggml_context * ctx,
                               ggml_tensor *  heads,
                               int            head_dim,
                               int64_t        T,
                               int64_t        B,
                               int            num_heads) {
    if (!heads) {
        return nullptr;
    }
    ggml_tensor * permuted   = ggml_permute(ctx, heads, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, head_dim, T, (int64_t) num_heads * B);
}
ggml_tensor * fm_attn_flatten_heads_v(ggml_context * ctx,
                              ggml_tensor *  heads,
                              int            head_dim,
                              int64_t        T,
                              int64_t        B,
                              int            num_heads) {
    if (!heads) {
        return nullptr;
    }
    ggml_tensor * flat_qk    = fm_attn_flatten_heads_qk(ctx, heads, head_dim, T, B, num_heads);
    ggml_tensor * permuted   = ggml_permute(ctx, flat_qk, 1, 0, 2, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, T, head_dim, (int64_t) num_heads * B);
}
ggml_tensor * fm_attn_merge_heads_to_channels(ggml_context * ctx,
                                      ggml_tensor *  heads_flat,
                                      int            head_dim,
                                      int            num_heads,
                                      int64_t        T,
                                      int64_t        B) {
    if (!heads_flat) {
        return nullptr;
    }
    ggml_tensor * view4d     = ggml_reshape_4d(ctx, heads_flat, head_dim, T, num_heads, B);
    ggml_tensor * permuted   = ggml_permute(ctx, view4d, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, (int64_t) head_dim * num_heads, T, B);
}
ggml_tensor * fm_attn_apply_qk_norm(ggml_context * ctx,
                            ggml_tensor *  heads,
                            float          eps,
                            ggml_tensor *  weight,
                            ggml_tensor *  bias) {
    if (!heads) {
        return nullptr;
    }
    if (!weight || !bias) {
        return heads;
    }
    return build_layer_norm(ctx, heads, weight, bias, eps);
}
ggml_tensor * fm_attn_prepare_attn_mask(ggml_context * ctx,
                                ggml_tensor *  mask,
                                int64_t        T_k,
                                int64_t        T_q,
                                int64_t        B,
                                int            num_heads) {
    if (!mask) {
        return nullptr;
    }
    ggml_tensor * mask_4d = ggml_reshape_4d(ctx, mask, T_k, T_q, 1, B);
    ggml_tensor * tmpl_4d = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T_k, T_q, num_heads, B);
    ggml_tensor * mask_hb = ggml_repeat(ctx, mask_4d, tmpl_4d);
    ggml_tensor * mask_hb_cont = ggml_cont(ctx, mask_hb);
    ggml_tensor * mask_bh      = ggml_reshape_3d(ctx, mask_hb_cont, T_k, T_q, B * num_heads);
    return mask_bh;
}
// 从缓存里裁出最近的片段
ggml_tensor * fm_attn_slice_att_cache(ggml_context * ctx, ggml_tensor * cache, int head_dim, bool value_slice) {
    if (!cache) {
        return nullptr;
    }
    const int64_t t_cache   = cache->ne[1];
    const int64_t num_heads = cache->ne[2];
    const int64_t B         = cache->ne[3];
    const size_t offset = value_slice ? (size_t) head_dim * cache->nb[0] : 0;
    return ggml_view_4d(ctx, cache, head_dim, t_cache, num_heads, B, cache->nb[1], cache->nb[2], cache->nb[3], offset);
}
ggml_tensor * fm_attn_permute_cache_to_heads(ggml_context * ctx, ggml_tensor * cache_slice) {
    if (!cache_slice) {
        return nullptr;
    }
    return ggml_permute(ctx, cache_slice, 0, 2, 1, 3);
}
ggml_tensor * fm_attn_build_new_att_cache(ggml_context * ctx, ggml_tensor * k_heads, ggml_tensor * v_heads) {
    if (!k_heads || !v_heads) {
        return nullptr;
    }
    // 1.C: 旧实现对 k_perm / v_perm 各做一次 ggml_cont（纯拷贝），再 concat，
    //      最后还套一个 ggml_cont —— 对同一份 KV 字节拷贝 3 次。
    //      ggml_compute_forward_concat_f32 本身就用 nb[] 步幅读取 src，
    //      非连续输入没有问题；ggml_concat 产出的 dst 是新分配 tensor，天然连续。
    //      因此全部 3 次 cont 都是纯浪费，直接去掉。
    ggml_tensor * k_perm = ggml_permute(ctx, k_heads, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_heads, 0, 2, 1, 3);
    return ggml_concat(ctx, k_perm, v_perm, 0);
}
ggml_tensor * fm_attn_mul_mat_checked(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * label) {
    const bool ok = (a && b) && (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) && (b->ne[3] % a->ne[3] == 0);
    if (!ok) {
        LOG_ERROR(
                     "[fmAttention] mul_mat mismatch (%s): "
                     "a.ne=(%lld,%lld,%lld,%lld) b.ne=(%lld,%lld,%lld,%lld)\n",
                     label, (a ? a->ne[0] : -1LL), (a ? a->ne[1] : -1LL), (a ? a->ne[2] : -1LL), (a ? a->ne[3] : -1LL),
                     (b ? b->ne[0] : -1LL), (b ? b->ne[1] : -1LL), (b ? b->ne[2] : -1LL), (b ? b->ne[3] : -1LL));
    }
    return ggml_mul_mat(ctx, a, b);
}
inline float fm_attn_attn_scale(int head_dim) {
    return 1.0f / std::sqrt((float) head_dim);
}
}  // namespace
fmAttention::fmAttention(int   dim,
                         int   num_heads,
                         int   head_dim,
                         bool  qkv_bias,
                         bool  qk_norm,
                         float attn_drop,
                         float proj_drop,
                         float norm_eps) :
    dim_(dim),
    num_heads_(num_heads),
    head_dim_(head_dim),
    qkv_bias_(qkv_bias),
    qk_norm_(qk_norm),
    attn_drop_(attn_drop),
    proj_drop_(proj_drop),
    norm_eps_(norm_eps) {}
void fmAttention::set_parameters(ggml_tensor * to_q_weight,
                                 ggml_tensor * to_q_bias,
                                 ggml_tensor * to_k_weight,
                                 ggml_tensor * to_k_bias,
                                 ggml_tensor * to_v_weight,
                                 ggml_tensor * to_v_bias,
                                 ggml_tensor * q_norm_weight,
                                 ggml_tensor * q_norm_bias,
                                 ggml_tensor * k_norm_weight,
                                 ggml_tensor * k_norm_bias,
                                 ggml_tensor * proj_weight,
                                 ggml_tensor * proj_bias,
                                 ggml_tensor * to_qkv_weight,
                                 ggml_tensor * to_qkv_bias) {
    to_q_weight_ = to_q_weight;
    to_q_bias_   = to_q_bias;
    to_k_weight_ = to_k_weight;
    to_k_bias_   = to_k_bias;
    to_v_weight_ = to_v_weight;
    to_v_bias_   = to_v_bias;
    q_norm_weight_ = q_norm_weight;
    q_norm_bias_   = q_norm_bias;
    k_norm_weight_ = k_norm_weight;
    k_norm_bias_   = k_norm_bias;
    proj_weight_ = proj_weight;
    proj_bias_   = proj_bias;
    to_qkv_weight_ = to_qkv_weight;
    to_qkv_bias_   = to_qkv_bias;
}
// 构建注意力计算图并维护缓存
ggml_tensor * fmAttention::build_forward_graph(ggml_context * ctx, ggml_tensor * x, ggml_tensor * attn_mask) const {
    if (!ctx || !x) {
        return nullptr;
    }
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    const int H = num_heads_;
    const int D = head_dim_;
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    if (to_qkv_weight_ != nullptr) {
        // Phase 2.3 fused QKV: one mul_mat + add replaces three linear projections.
        // qkv is contiguous, shape [3*C, T, B]; slice each Q/K/V into [head_dim,
        // num_heads, T, B] via ggml_view_4d, matching reshape_heads_4d's layout.
        ggml_tensor * qkv = ggml_mul_mat(ctx, to_qkv_weight_, x);
        if (to_qkv_bias_ != nullptr) {
            qkv = ggml_add(ctx, qkv, to_qkv_bias_);
        }
        ggml_set_name(qkv, "fm_att_qkv_fused");
        const size_t es       = sizeof(float);
        const size_t nb1_head = (size_t) D * es;
        const size_t nb2_row  = qkv->nb[1];
        const size_t nb3_plane = qkv->nb[2];
        q_heads = ggml_view_4d(ctx, qkv, D, H, T, B, nb1_head, nb2_row, nb3_plane, 0 * (size_t) C * es);
        k_heads = ggml_view_4d(ctx, qkv, D, H, T, B, nb1_head, nb2_row, nb3_plane, 1 * (size_t) C * es);
        v_heads = ggml_view_4d(ctx, qkv, D, H, T, B, nb1_head, nb2_row, nb3_plane, 2 * (size_t) C * es);
        ggml_set_name(q_heads, "fm_att_q_heads_fused");
        ggml_set_name(k_heads, "fm_att_k_heads_fused");
        ggml_set_name(v_heads, "fm_att_v_heads_fused");
    } else {
        ggml_tensor * q = build_linear(ctx, x, to_q_weight_, to_q_bias_);
        ggml_tensor * k = build_linear(ctx, x, to_k_weight_, to_k_bias_);
        ggml_tensor * v = build_linear(ctx, x, to_v_weight_, to_v_bias_);
        q_heads = fm_attn_reshape_heads_4d(ctx, q, D, H, T, B);
        ggml_set_name(q_heads, "fm_att_q_heads");
        k_heads = fm_attn_reshape_heads_4d(ctx, k, D, H, T, B);
        ggml_set_name(k_heads, "fm_att_k_heads");
        v_heads = fm_attn_reshape_heads_4d(ctx, v, D, H, T, B);
    }
    if (qk_norm_) {
        q_heads = fm_attn_apply_qk_norm(ctx, q_heads, norm_eps_, q_norm_weight_, q_norm_bias_);
        k_heads = fm_attn_apply_qk_norm(ctx, k_heads, norm_eps_, k_norm_weight_, k_norm_bias_);
    }
    ggml_tensor * q_flat = fm_attn_flatten_heads_qk(ctx, q_heads, D, T, B, H);
    ggml_tensor * k_flat = fm_attn_flatten_heads_qk(ctx, k_heads, D, T, B, H);
    ggml_tensor * v_flat = fm_attn_flatten_heads_v(ctx, v_heads, D, T, B, H);
    ggml_tensor * mask_bh = fm_attn_prepare_attn_mask(ctx, attn_mask, T, T, B, H);
    ggml_tensor * scores = fm_attn_mul_mat_checked(ctx, k_flat, q_flat, "forward/kq");
    scores               = ggml_scale(ctx, scores, fm_attn_attn_scale(D));
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask_bh, 1.0f, 0.0f);
    ggml_tensor * context = fm_attn_mul_mat_checked(ctx, v_flat, probs, "forward/context");
    ggml_set_name(context, "fm_att_context");
    ggml_tensor * merged = fm_attn_merge_heads_to_channels(ctx, context, D, H, T, B);
    ggml_tensor * y      = build_linear(ctx, merged, proj_weight_, proj_bias_);
    return y;
}
ggml_tensor * fmAttention::build_forward_chunk_graph(ggml_context * ctx,
                                                     ggml_tensor *  x,
                                                     ggml_tensor *  att_cache,
                                                     ggml_tensor *  attn_mask,
                                                     ggml_tensor ** new_att_cache,
                                                     bool           use_flash_attn) const {
    if (!ctx || !x) {
        if (new_att_cache) {
            *new_att_cache = nullptr;
        }
        return nullptr;
    }
    const int64_t C  = x->ne[0];
    const int64_t dt = x->ne[1];
    const int64_t B  = x->ne[2];
    const int H = num_heads_;
    const int D = head_dim_;
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    if (to_qkv_weight_ != nullptr) {
        // Phase 2.3 fused QKV (chunk/streaming path); see build_forward_graph.
        ggml_tensor * qkv = ggml_mul_mat(ctx, to_qkv_weight_, x);
        if (to_qkv_bias_ != nullptr) {
            qkv = ggml_add(ctx, qkv, to_qkv_bias_);
        }
        ggml_set_name(qkv, "fm_att_qkv_fused_chunk");
        const size_t es        = sizeof(float);
        const size_t nb1_head  = (size_t) D * es;
        const size_t nb2_row   = qkv->nb[1];
        const size_t nb3_plane = qkv->nb[2];
        q_heads = ggml_view_4d(ctx, qkv, D, H, dt, B, nb1_head, nb2_row, nb3_plane, 0 * (size_t) C * es);
        k_heads = ggml_view_4d(ctx, qkv, D, H, dt, B, nb1_head, nb2_row, nb3_plane, 1 * (size_t) C * es);
        v_heads = ggml_view_4d(ctx, qkv, D, H, dt, B, nb1_head, nb2_row, nb3_plane, 2 * (size_t) C * es);
        ggml_set_name(q_heads, "fm_att_q_heads_fused_chunk");
        ggml_set_name(k_heads, "fm_att_k_heads_fused_chunk");
        ggml_set_name(v_heads, "fm_att_v_heads_fused_chunk");
    } else {
        ggml_tensor * q = build_linear(ctx, x, to_q_weight_, to_q_bias_);
        ggml_tensor * k = build_linear(ctx, x, to_k_weight_, to_k_bias_);
        ggml_tensor * v = build_linear(ctx, x, to_v_weight_, to_v_bias_);
        q_heads = fm_attn_reshape_heads_4d(ctx, q, D, H, dt, B);
        k_heads = fm_attn_reshape_heads_4d(ctx, k, D, H, dt, B);
        v_heads = fm_attn_reshape_heads_4d(ctx, v, D, H, dt, B);
    }
    if (qk_norm_) {
        q_heads = fm_attn_apply_qk_norm(ctx, q_heads, norm_eps_, q_norm_weight_, q_norm_bias_);
        k_heads = fm_attn_apply_qk_norm(ctx, k_heads, norm_eps_, k_norm_weight_, k_norm_bias_);
    }
    const int64_t max_t_cache = fm_attn_cache_max_t_default();
    const int64_t t_cache = att_cache ? att_cache->ne[1] : 0;
    if (use_flash_attn && attn_mask == nullptr && (D % 8) == 0) {
        // FlashAttention fast path (F32 KV): avoids flattening Q/K/V, transposing V,
        // materializing the T_eff x dt score matrix, and post-attention head merge.
        ggml_tensor * q_fa = ggml_permute(ctx, q_heads, 0, 2, 1, 3);  // [D, dt, H, B]
        ggml_tensor * k_fa = ggml_permute(ctx, k_heads, 0, 2, 1, 3);  // [D, dt, H, B]
        ggml_tensor * v_fa = ggml_permute(ctx, v_heads, 0, 2, 1, 3);  // [D, dt, H, B]
        ggml_tensor * k_total = k_fa;
        ggml_tensor * v_total = v_fa;
        if (att_cache != nullptr) {
            ggml_tensor * k_cache_slice = fm_attn_slice_att_cache(ctx, att_cache, D, false);  // [D, t_cache, H, B]
            ggml_tensor * v_cache_slice = fm_attn_slice_att_cache(ctx, att_cache, D, true);   // [D, t_cache, H, B]
            if (t_cache == max_t_cache && !new_att_cache) {
                k_total = k_cache_slice;
                v_total = v_cache_slice;
            } else {
                k_total = ggml_concat(ctx, k_fa, k_cache_slice, 1);  // [D, dt + t_cache, H, B]
                v_total = ggml_concat(ctx, v_fa, v_cache_slice, 1);  // [D, dt + t_cache, H, B]
            }
        }
        const int64_t T_total = k_total->ne[1];
        if (max_t_cache > 0 && T_total > max_t_cache) {
            const int64_t drop = T_total - max_t_cache;
            k_total = ggml_view_4d(ctx, k_total, D, max_t_cache, H, B,
                                   k_total->nb[1], k_total->nb[2], k_total->nb[3],
                                   static_cast<size_t>(drop) * k_total->nb[1]);
            v_total = ggml_view_4d(ctx, v_total, D, max_t_cache, H, B,
                                   v_total->nb[1], v_total->nb[2], v_total->nb[3],
                                   static_cast<size_t>(drop) * v_total->nb[1]);
        }
        // Vulkan flash_attn_ext enforces storage-buffer offset alignment
        // (Vulkan spec guarantees minStorageBufferOffsetAlignment <= 256 B).
        // Materialize only views whose offset is not 256-byte aligned (zero-cost
        // no-op for production D=64 shapes where every slice is 256 B aligned).
        auto ensure_fa_aligned = [ctx](ggml_tensor * t) -> ggml_tensor * {
            if (t && t->view_src != nullptr && (t->view_offs % 256) != 0) {
                return ggml_cont(ctx, t);
            }
            return t;
        };
        ggml_tensor * q_fa_in = ensure_fa_aligned(q_fa);
        ggml_tensor * k_fa_in = ensure_fa_aligned(k_total);
        ggml_tensor * v_fa_in = ensure_fa_aligned(v_total);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q_fa_in, k_fa_in, v_fa_in, nullptr,
                                               fm_attn_attn_scale(D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
        // fa output layout is [D, H, dt, B] contiguous -> zero-copy reshape to [D*H, dt, B].
        ggml_tensor * merged = ggml_reshape_3d(ctx, fa, static_cast<int64_t>(D) * H, dt, B);
        ggml_tensor * y      = build_linear(ctx, merged, proj_weight_, proj_bias_);
        if (new_att_cache) {
            *new_att_cache = ggml_concat(ctx, k_fa_in, v_fa_in, 0);
        }
        return y;
    }
    ggml_tensor * k_total = k_heads;
    ggml_tensor * v_total = v_heads;
    if (att_cache != nullptr) {
        ggml_tensor * k_cache_slice = fm_attn_slice_att_cache(ctx, att_cache, D, false);
        ggml_tensor * v_cache_slice = fm_attn_slice_att_cache(ctx, att_cache, D, true);
        ggml_tensor * k_cache_heads = fm_attn_permute_cache_to_heads(ctx, k_cache_slice);
        ggml_tensor * v_cache_heads = fm_attn_permute_cache_to_heads(ctx, v_cache_slice);
        if (t_cache == max_t_cache && !new_att_cache) {
            k_total = k_cache_heads;
            v_total = v_cache_heads;
        } else {
            k_total = ggml_concat(ctx, k_heads, k_cache_heads, 2);
            v_total = ggml_concat(ctx, v_heads, v_cache_heads, 2);
        }
    }
    const int64_t T_total = k_total->ne[2];
    if (max_t_cache > 0 && T_total > max_t_cache) {
        k_total = fm_attn_tail_view_time_dim(ctx, k_total, max_t_cache);
        v_total = fm_attn_tail_view_time_dim(ctx, v_total, max_t_cache);
    }
    ggml_tensor * q_flat = fm_attn_flatten_heads_qk(ctx, q_heads, D, dt, B, H);
    const int64_t T_eff  = k_total->ne[2];
    ggml_tensor * k_flat = fm_attn_flatten_heads_qk(ctx, k_total, D, T_eff, B, H);
    ggml_tensor * v_flat = fm_attn_flatten_heads_v(ctx, v_total, D, T_eff, B, H);
    ggml_tensor * mask_bh = nullptr;
    if (attn_mask != nullptr) {
        mask_bh = fm_attn_prepare_attn_mask(ctx, attn_mask, T_eff, dt, B, H);
    }
    ggml_tensor * scores = fm_attn_mul_mat_checked(ctx, k_flat, q_flat, "chunk/kq");
    scores               = ggml_scale(ctx, scores, fm_attn_attn_scale(D));
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask_bh, 1.0f, 0.0f);
    ggml_tensor * context = fm_attn_mul_mat_checked(ctx, v_flat, probs, "chunk/context");
    ggml_tensor * merged = fm_attn_merge_heads_to_channels(ctx, context, D, H, dt, B);
    ggml_tensor * y      = build_linear(ctx, merged, proj_weight_, proj_bias_);
    if (new_att_cache) {
        *new_att_cache = fm_attn_build_new_att_cache(ctx, k_total, v_total);
    }
    return y;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
constexpr float kPi = 3.14159265358979323846f;
ggml_tensor * fm_cfm_view_att_cache_packed(ggml_context * ctx,
                                    ggml_tensor *  att_cache_packed,
                                    int64_t        head_dim,
                                    int64_t        num_heads,
                                    int64_t        t_cache,
                                    int64_t        B,
                                    int            step,
                                    int            depth,
                                    int            block_idx) {
    if (att_cache_packed == nullptr) {
        return nullptr;
    }
    const int64_t D2 = 2 * head_dim;
    const int64_t slot        = static_cast<int64_t>(step) * depth + block_idx;
    const int64_t head_offset = slot * num_heads;
    const size_t offset_bytes = static_cast<size_t>(head_offset) * att_cache_packed->nb[2];
    return ggml_view_4d(ctx, att_cache_packed, D2, t_cache, num_heads, B, att_cache_packed->nb[1],
                        att_cache_packed->nb[2], att_cache_packed->nb[3], offset_bytes);
}
ggml_tensor * fm_cfm_view_cnn_cache_packed(ggml_context * ctx,
                                    ggml_tensor *  cnn_cache_packed,
                                    int64_t        C_cache,
                                    int64_t        pad,
                                    int64_t        B,
                                    int            step,
                                    int            depth,
                                    int            block_idx) {
    if (cnn_cache_packed == nullptr) {
        return nullptr;
    }
    const int64_t slot = static_cast<int64_t>(step) * depth + block_idx;
    const size_t offset_bytes = static_cast<size_t>(slot) * cnn_cache_packed->nb[2];
    return ggml_view_3d(ctx, cnn_cache_packed, C_cache, pad, B, cnn_cache_packed->nb[1], cnn_cache_packed->nb[3],
                        offset_bytes);
}
ggml_tensor * fm_cfm_cnn_slot_to_4d(ggml_context * ctx,
                                           ggml_tensor *  cache3d,
                                           int64_t        C_cache,
                                           int64_t        pad,
                                           int64_t        B) {
    ggml_tensor * cont = ggml_cont(ctx, cache3d);
    return ggml_reshape_4d(ctx, cont, C_cache, pad, 1, B);
}
}  // namespace
fmCausalConditionalCFM::fmCausalConditionalCFM(std::shared_ptr<fmDiT> estimator, float inference_cfg_rate) :
    estimator_(std::move(estimator)),
    inference_cfg_rate_(inference_cfg_rate) {
    if (estimator_) {
        out_channels_ = estimator_->out_channels();
    }
}
int fmCausalConditionalCFM::out_channels() const {
    return out_channels_;
}
// 重置流式推理状态
void fmCausalConditionalCFM::reset_stream_state() const {
    chunk_call_id_ = 0;
}
// 生成噪声张量（使用真随机数）
ggml_tensor * fmCausalConditionalCFM::deterministic_noise(ggml_context * ctx,
                                                          int64_t        C,
                                                          int64_t        T,
                                                          int64_t        B,
                                                          float          temperature,
                                                          int64_t        offset_ct) {
    if (ctx == nullptr || C <= 0 || T <= 0 || B <= 0) {
        return nullptr;
    }
    ggml_tensor * noise = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, B);
    if (!ggml_get_no_alloc(ctx)) {
        float *       data  = static_cast<float *>(noise->data);
        const int64_t total = C * T * B;
        // 🔧 使用真随机数替代周期性伪噪声，避免音频伪影
        static std::mt19937 gen(42);  // 固定种子保证可复现
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int64_t i = 0; i < total; ++i) {
            data[i] = temperature * dist(gen);
        }
    }
    return noise;
}
// 生成填充常数时间步的张量
ggml_tensor * fmCausalConditionalCFM::build_timestep_tensor(ggml_context * ctx, int64_t B_total, float t_value) {
    if (ctx == nullptr || B_total <= 0) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, B_total);
    if (!ggml_get_no_alloc(ctx)) {
        float * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < B_total; ++i) {
            data[i] = t_value;
        }
    }
    return t;
}
// 生成推理用的时间步序列
void fmCausalConditionalCFM::build_cosine_t_span(int n_timesteps, std::vector<float> & t_span_out) {
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    t_span_out.resize(static_cast<std::size_t>(steps + 1));
    for (int i = 0; i <= steps; ++i) {
        const float u                           = static_cast<float>(i) / static_cast<float>(steps);
        t_span_out[static_cast<std::size_t>(i)] = 1.0f - std::cos(u * 0.5f * kPi);
    }
}
// 构建 CFM 推理计算图
ggml_tensor * fmCausalConditionalCFM::build_forward_graph(ggml_context * ctx,
                                                          ggml_tensor *  mu,
                                                          ggml_tensor *  mask,
                                                          ggml_tensor *  spks,
                                                          ggml_tensor *  cond,
                                                          int            n_timesteps,
                                                          float          temperature) const {
    if (ctx == nullptr || estimator_ == nullptr || mu == nullptr) {
        return nullptr;
    }
    const int64_t C = mu->ne[0];
    const int64_t T = mu->ne[1];
    const int64_t B = mu->ne[2];
    ggml_tensor * x = deterministic_noise(ctx, C, T, B, temperature, 0);
    ggml_set_name(x, "fm_cfm_noise_forward");
    ggml_tensor * zeros_mu = ggml_scale(ctx, mu, 0.0f);
    ggml_tensor * mu_in    = ggml_concat(ctx, mu, zeros_mu, 2);
    ggml_set_name(mu_in, "fm_cfm_mu_in_forward");
    ggml_tensor * spks_in = nullptr;
    if (spks != nullptr) {
        const int n_dims = ggml_n_dims(spks);
        if (n_dims == 2) {
            const int64_t B_spk = spks->ne[1];
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 1);
        } else if (n_dims == 3) {
            const int64_t one   = spks->ne[1];
            const int64_t B_spk = spks->ne[2];
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 2);
        } else if (n_dims == 1) {
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in = ggml_concat(ctx, spks, zeros_spk, 1);
        }
    }
    ggml_tensor * cond_in = nullptr;
    if (cond != nullptr) {
        ggml_tensor * zeros_cond = ggml_scale(ctx, cond, 0.0f);
        cond_in                  = ggml_concat(ctx, cond, zeros_cond, 2);
        ggml_set_name(cond_in, "fm_cfm_cond_in_forward");
    }
    ggml_tensor * mask_in = nullptr;
    if (mask != nullptr) {
        mask_in = ggml_concat(ctx, mask, mask, 2);
    }
    std::vector<float> t_span;
    build_cosine_t_span(n_timesteps, t_span);
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    float t_scalar = t_span[0];
    float dt       = t_span.size() > 1 ? (t_span[1] - t_span[0]) : 1.0f;
    const int64_t B_total = 2 * B;
    for (int step_idx = 1; step_idx <= steps; ++step_idx) {
        ggml_tensor * x_in = ggml_concat(ctx, x, x, 2);
        ggml_tensor * t_in = build_timestep_tensor(ctx, B_total, t_scalar);
        {
            char name_buf[64];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_forward_step%d", step_idx - 1);
            ggml_set_name(t_in, name_buf);
        }
        ggml_tensor * dphi_all = estimator_->build_forward_graph(ctx, x_in, mask_in, mu_in, t_in, spks_in, cond_in);
        ggml_tensor * dphi_main = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], 0);
        const size_t  offset_cfg = static_cast<size_t>(B) * dphi_all->nb[2];
        ggml_tensor * dphi_cfg   = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], offset_cfg);
        const float   cfg       = inference_cfg_rate_;
        ggml_tensor * term_main = ggml_scale(ctx, dphi_main, 1.0f + cfg);
        ggml_tensor * term_cfg  = ggml_scale(ctx, dphi_cfg, cfg);
        ggml_tensor * dphi      = ggml_sub(ctx, term_main, term_cfg);
        ggml_tensor * dphi_scaled = ggml_scale(ctx, dphi, dt);
        x                         = ggml_add(ctx, x, dphi_scaled);
        t_scalar += dt;
        if (step_idx < steps) {
            const float t_target = t_span[static_cast<std::size_t>(step_idx)];
            dt                   = t_span[static_cast<std::size_t>(step_idx + 1)] - t_target;
        }
    }
    return x;
}
ggml_tensor * fmCausalConditionalCFM::tree_concat_tensors(ggml_context *             ctx,
                                                          std::vector<ggml_tensor *> parts,
                                                          int                        dim) {
    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        next.reserve((parts.size() + 1) / 2);
        for (std::size_t i = 0; i < parts.size(); i += 2) {
            if (i + 1 < parts.size()) {
                next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], dim));
            } else {
                next.push_back(parts[i]);
            }
        }
        parts.swap(next);
    }
    return parts.empty() ? nullptr : parts.front();
}
ggml_tensor * fmCausalConditionalCFM::build_chunk_cond_cat(ggml_context * ctx,
                                                           ggml_tensor *  mu,
                                                           ggml_tensor *  spks,
                                                           ggml_tensor *  cond) const {
    if (ctx == nullptr || estimator_ == nullptr || mu == nullptr) {
        return nullptr;
    }
    const int64_t T       = mu->ne[1];
    const int64_t B       = mu->ne[2];
    const int64_t B_total = 2 * B;
    ggml_tensor * zeros_mu = ggml_scale(ctx, mu, 0.0f);
    ggml_tensor * mu_in    = ggml_concat(ctx, mu, zeros_mu, 2);
    ggml_tensor * spks_in  = nullptr;
    if (spks != nullptr) {
        const int n_dims = ggml_n_dims(spks);
        ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
        if (n_dims == 3) {
            spks_in = ggml_concat(ctx, spks, zeros_spk, 2);
        } else {
            spks_in = ggml_concat(ctx, spks, zeros_spk, 1);
        }
    }
    ggml_tensor * cond_in = nullptr;
    if (cond != nullptr) {
        ggml_tensor * zeros_cond = ggml_scale(ctx, cond, 0.0f);
        cond_in                  = ggml_concat(ctx, cond, zeros_cond, 2);
    }
    return estimator_->build_cond_cat(ctx, mu_in, spks_in, cond_in, T, B_total);
}
ggml_tensor * fmCausalConditionalCFM::build_ode_step_graph(ggml_context *               ctx,
                                                           ggml_tensor *                x_in_b1,
                                                           ggml_tensor *                cond_cat,
                                                           ggml_tensor *                t_in,
                                                           int                          step,
                                                           float                        dt,
                                                           const fmCFMCache *           cache_in,
                                                           bool                         keep_att_cache,
                                                           const fmPrecomputedStepAda * precomputed_ada,
                                                           bool                         use_flash_attn,
                                                           ggml_tensor **               step_cnn_out,
                                                           ggml_tensor **               step_att_out) const {
    if (step_cnn_out) {
        *step_cnn_out = nullptr;
    }
    if (step_att_out) {
        *step_att_out = nullptr;
    }
    if (ctx == nullptr || estimator_ == nullptr || x_in_b1 == nullptr || cond_cat == nullptr) {
        return nullptr;
    }
    const int64_t C       = x_in_b1->ne[0];
    const int64_t T       = x_in_b1->ne[1];
    const int64_t B       = x_in_b1->ne[2];
    const int64_t B_total = 2 * B;
    const int     depth   = estimator_->depth();
    const int     H       = estimator_->num_heads();
    const int     D       = estimator_->head_dim();
    ggml_tensor * att_cache_packed = (cache_in != nullptr ? cache_in->att_cache : nullptr);
    ggml_tensor * cnn_cache_packed = (cache_in != nullptr ? cache_in->cnn_cache : nullptr);
    const int64_t last_att_len     = att_cache_packed != nullptr ? att_cache_packed->ne[1] : 0;

    std::vector<ggml_tensor *> prev_cnn_cache(static_cast<std::size_t>(depth), nullptr);
    std::vector<ggml_tensor *> prev_att_cache(static_cast<std::size_t>(depth), nullptr);
    if (att_cache_packed != nullptr) {
        for (int bi = 0; bi < depth; ++bi) {
            prev_att_cache[static_cast<std::size_t>(bi)] =
                fm_cfm_view_att_cache_packed(ctx, att_cache_packed, D, H, last_att_len, B_total, step, depth, bi);
        }
    }
    if (cnn_cache_packed != nullptr) {
        const int64_t C_cache = cnn_cache_packed->ne[0];
        const int64_t pad     = cnn_cache_packed->ne[1];
        for (int bi = 0; bi < depth; ++bi) {
            prev_cnn_cache[static_cast<std::size_t>(bi)] =
                fm_cfm_view_cnn_cache_packed(ctx, cnn_cache_packed, C_cache, pad, B_total, step, depth, bi);
        }
    }
    ggml_tensor * x_in = ggml_concat(ctx, x_in_b1, x_in_b1, 2);
    std::vector<ggml_tensor *> new_cnn_vec;
    std::vector<ggml_tensor *> new_att_vec;
    const bool build_att = (step_att_out != nullptr) && !keep_att_cache;
    ggml_tensor * dphi_all = estimator_->build_forward_chunk_graph_pre(
        ctx, x_in, cond_cat, t_in, prev_cnn_cache, prev_att_cache, new_cnn_vec, new_att_vec,
        build_att, precomputed_ada, use_flash_attn);
    if (dphi_all == nullptr) {
        return nullptr;
    }
    ggml_tensor * dphi_main  = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], 0);
    const size_t  offset_cfg = static_cast<size_t>(B) * dphi_all->nb[2];
    ggml_tensor * dphi_cfg   = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], offset_cfg);
    const float   cfg        = inference_cfg_rate_;
    ggml_tensor * term_main  = ggml_scale(ctx, dphi_main, 1.0f + cfg);
    ggml_tensor * term_cfg   = ggml_scale(ctx, dphi_cfg, cfg);
    ggml_tensor * dphi       = ggml_sub(ctx, term_main, term_cfg);
    ggml_tensor * x_next     = ggml_add(ctx, x_in_b1, ggml_scale(ctx, dphi, dt));
    if (step_cnn_out != nullptr && !new_cnn_vec.empty()) {
        const int64_t              C_cache = new_cnn_vec[0]->ne[0];
        const int64_t              pad     = new_cnn_vec[0]->ne[1];
        std::vector<ggml_tensor *> cnn_parts;
        cnn_parts.reserve(new_cnn_vec.size());
        for (auto * cc : new_cnn_vec) {
            cnn_parts.push_back(fm_cfm_cnn_slot_to_4d(ctx, cc, C_cache, pad, B_total));
        }
        *step_cnn_out = tree_concat_tensors(ctx, std::move(cnn_parts), 2);
    }
    if (build_att && !new_att_vec.empty()) {
        *step_att_out = tree_concat_tensors(ctx, std::move(new_att_vec), 2);
    }
    return ggml_cont(ctx, x_next);
}
ggml_tensor * fmCausalConditionalCFM::build_forward_chunk_graph(
    ggml_context *                            ctx,
    ggml_tensor *                             mu,
    ggml_tensor *                             spks,
    ggml_tensor *                             cond,
    int                                       n_timesteps,
    float                                     temperature,
    const fmCFMCache *                        cache_in,
    fmCFMCache *                              cache_out,
    bool                                      reuse_trimmed_att_cache,
    const std::vector<fmPrecomputedStepAda> * precomputed_ada,
    bool                                      use_flash_attn) const {
    if (ctx == nullptr || estimator_ == nullptr || mu == nullptr) {
        if (cache_out) {
            cache_out->clear();
        }
        return nullptr;
    }
    const int64_t C = mu->ne[0];
    const int64_t T = mu->ne[1];
    const int64_t B = mu->ne[2];
    const int depth = estimator_->depth();
    const int H     = estimator_->num_heads();
    const int D     = estimator_->head_dim();
    const int64_t B_total = 2 * B;
    ggml_tensor * att_cache_packed = (cache_in != nullptr ? cache_in->att_cache : nullptr);
    ggml_tensor * cnn_cache_packed = (cache_in != nullptr ? cache_in->cnn_cache : nullptr);
    int64_t last_att_len = 0;
    if (att_cache_packed != nullptr) {
        last_att_len = att_cache_packed->ne[1];
    }
    const int64_t att_cap = fm_attn_cache_max_t_default();
    const bool keep_att_cache = reuse_trimmed_att_cache && last_att_len > 0 &&
        (att_cap == last_att_len || att_cap - last_att_len >= T);
    const int64_t offset_ct = last_att_len * C * B;
    ggml_tensor * x = deterministic_noise(ctx, C, T, B, temperature, offset_ct);
    const int call_id = chunk_call_id_++;
    {
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_noise_chunk%d", call_id);
        ggml_set_name(x, name_buf);
    }
    ggml_tensor * zeros_mu = ggml_scale(ctx, mu, 0.0f);
    ggml_tensor * mu_in    = ggml_concat(ctx, mu, zeros_mu, 2);
    if (cnn_cache_packed == nullptr && att_cache_packed == nullptr) {
        ggml_set_name(mu_in, "fm_cfm_mu_in_chunk0");
    }
    ggml_tensor * spks_in = nullptr;
    if (spks != nullptr) {
        const int n_dims = ggml_n_dims(spks);
        ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
        if (n_dims == 3) {
            spks_in = ggml_concat(ctx, spks, zeros_spk, 2);
        } else {
            spks_in = ggml_concat(ctx, spks, zeros_spk, 1);
        }
    }
    ggml_tensor * cond_in = nullptr;
    if (cond != nullptr) {
        ggml_tensor * zeros_cond = ggml_scale(ctx, cond, 0.0f);
        cond_in                  = ggml_concat(ctx, cond, zeros_cond, 2);
    }
    std::vector<float> t_span;
    build_cosine_t_span(n_timesteps, t_span);
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    float t_scalar = t_span[0];
    float dt       = t_span.size() > 1 ? (t_span[1] - t_span[0]) : 1.0f;
    if (cache_out != nullptr) {
        cache_out->clear();
    }
    ggml_tensor * cond_cat = estimator_->build_cond_cat(ctx, mu_in, spks_in, cond_in, T, B_total);
    if (cond_cat == nullptr) {
        return nullptr;
    }
    ggml_set_name(cond_cat, "fm_cfm_cond_cat_shared");
    std::vector<ggml_tensor *> all_step_att_packs;
    std::vector<ggml_tensor *> all_step_cnn_packs;
    all_step_att_packs.reserve(static_cast<std::size_t>(steps));
    all_step_cnn_packs.reserve(static_cast<std::size_t>(steps));
    for (int step_idx = 1; step_idx <= steps; ++step_idx) {
        const int step = step_idx - 1;
        const fmPrecomputedStepAda * step_ada =
            (precomputed_ada && static_cast<int>(precomputed_ada->size()) == steps &&
             (*precomputed_ada)[static_cast<std::size_t>(step)].valid(depth))
                ? &(*precomputed_ada)[static_cast<std::size_t>(step)]
                : nullptr;
        ggml_tensor * t_in = nullptr;
        if (!step_ada) {
            t_in = build_timestep_tensor(ctx, B_total, t_scalar);
            char name_buf[80];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_chunk%d_step%d", call_id, step);
            ggml_set_name(t_in, name_buf);
        }
        ggml_tensor * step_cnn = nullptr;
        ggml_tensor * step_att = nullptr;
        x = build_ode_step_graph(ctx, x, cond_cat, t_in, step, dt, cache_in, keep_att_cache, step_ada,
                                 use_flash_attn, cache_out ? &step_cnn : nullptr,
                                 (cache_out && !keep_att_cache) ? &step_att : nullptr);
        if (x == nullptr) {
            if (cache_out) {
                cache_out->clear();
            }
            return nullptr;
        }
        if (cache_out != nullptr) {
            if (!keep_att_cache) {
                all_step_att_packs.push_back(step_att);
            }
            all_step_cnn_packs.push_back(step_cnn);
        }
        t_scalar += dt;
        if (step_idx < steps) {
            const float t_target = t_span[static_cast<std::size_t>(step_idx)];
            dt                   = t_span[static_cast<std::size_t>(step_idx + 1)] - t_target;
        }
    }
    if (cache_out != nullptr) {
        ggml_tensor * new_att_cache_packed = keep_att_cache ? att_cache_packed : tree_concat_tensors(ctx, std::move(all_step_att_packs), 2);
        ggml_tensor * new_cnn_cache_packed = tree_concat_tensors(ctx, std::move(all_step_cnn_packs), 2);
        cache_out->n_time    = steps;
        cache_out->depth     = depth;
        cache_out->num_heads = H;
        cache_out->head_dim  = D;
        cache_out->cnn_cache = new_cnn_cache_packed;
        cache_out->att_cache = new_att_cache_packed;
    }
    return x;
}


fmCausalConv1d::fmCausalConv1d(int in_channels, int out_channels, int kernel_size) :
    in_channels_(in_channels),
    out_channels_(out_channels),
    kernel_size_(kernel_size) {}
// 绑定卷积层参数
void fmCausalConv1d::set_parameters(ggml_tensor * weight, ggml_tensor * bias) {
    weight_ = weight;
    bias_   = bias;
}
// 构建整段卷积计算图
ggml_tensor * fmCausalConv1d::build_forward_graph(ggml_context * ctx, ggml_tensor * x) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    const int64_t T     = x->ne[1];
    const int64_t B     = x->ne[2];
    const int64_t K     = weight_->ne[0];
    const int64_t Cin_w = weight_->ne[1];
    const int64_t Cout  = weight_->ne[2];
    ggml_tensor * x_tcb = ggml_permute(ctx, x, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    const int     pad_left = static_cast<int>(K - 1);
    ggml_tensor * x_pad    = ggml_pad_ext(ctx, x_tcb, pad_left, 0, 0, 0, 0, 0, 0, 0);
    ggml_tensor * col = ggml_im2col(ctx, weight_, x_pad, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * col_2d = ggml_reshape_2d(ctx, col, K * Cin_w, T * B);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, weight_, K * Cin_w, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, w_2d, col_2d);
    ggml_tensor * y = ggml_reshape_3d(ctx, mm, Cout, T, B);
    if (bias_ != nullptr) {
        ggml_tensor * bias_broadcast = ggml_reshape_3d(ctx, bias_, Cout, 1, 1);
        y                            = ggml_add(ctx, y, bias_broadcast);
    }
    return y;
}
// 构建分块卷积并更新缓存
ggml_tensor * fmCausalConv1d::build_forward_chunk_graph(ggml_context * ctx,
                                                        ggml_tensor *  x,
                                                        ggml_tensor *  cnn_cache,
                                                        ggml_tensor ** new_cache) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    const int64_t Cin   = x->ne[0];
    const int64_t dt    = x->ne[1];
    const int64_t B     = x->ne[2];
    const int64_t K     = weight_->ne[0];
    const int64_t Cin_w = weight_->ne[1];
    const int64_t Cout  = weight_->ne[2];
    const int64_t pad   = kernel_size_ - 1;
    ggml_tensor * cache_in = cnn_cache;
    if (cache_in == nullptr) {
        ggml_tensor * zero_x = ggml_scale(ctx, x, 0.0f);
        ggml_tensor * zero_x_pad = zero_x;
        if (dt < pad) {
            const int rp1 = (int) (pad - dt);
            zero_x_pad    = ggml_pad_ext(ctx, zero_x, 0, 0, 0, rp1, 0, 0, 0, 0);
        }
        cache_in = ggml_view_3d(ctx, zero_x_pad, Cin, pad, B, zero_x_pad->nb[1], zero_x_pad->nb[2], 0);
    } else {
    }
    ggml_tensor * cache_tcb = ggml_cont(ctx, ggml_permute(ctx, cache_in, 1, 0, 2, 3));
    ggml_tensor * x_tcb = ggml_permute(ctx, x, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    ggml_tensor * x_cat_tcb = ggml_concat(ctx, cache_tcb, x_tcb, 0);
    ggml_tensor * col = ggml_im2col(ctx, weight_, x_cat_tcb, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * col_2d = ggml_reshape_2d(ctx, col, K * Cin_w, dt * B);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, weight_, K * Cin_w, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, w_2d, col_2d);
    ggml_tensor * y = ggml_reshape_3d(ctx, mm, Cout, dt, B);
    if (bias_ != nullptr) {
        ggml_tensor * bias_broadcast = ggml_reshape_3d(ctx, bias_, Cout, 1, 1);
        y                            = ggml_add(ctx, y, bias_broadcast);
    }
    if (new_cache != nullptr) {
        if (dt >= pad) {
            const size_t  offset    = x->nb[1] * static_cast<size_t>(dt - pad);
            ggml_tensor * tail_view = ggml_view_3d(ctx, x, Cin, pad, B, x->nb[1], x->nb[2], offset);
            *new_cache              = ggml_cont(ctx, tail_view);
        } else {
            ggml_tensor * cache_cont = ggml_is_contiguous(cache_in) ? cache_in : ggml_cont(ctx, cache_in);
            ggml_tensor * x_cont     = x;
            if (x_cont->op != GGML_OP_RESHAPE && x_cont->op != GGML_OP_NONE) {
                x_cont = ggml_cont(ctx, x_cont);
            }
            ggml_tensor * x_cat_ctb = ggml_concat(ctx, cache_cont, x_cont, 1);
            const size_t  nb1       = x_cat_ctb->nb[1];
            const size_t  nb2       = x_cat_ctb->nb[2];
            const size_t  offset    = nb1 * static_cast<size_t>(dt);
            ggml_tensor * tail_view = ggml_view_3d(ctx, x_cat_ctb, Cin, pad, B, nb1, nb2, offset);
            *new_cache              = ggml_cont(ctx, tail_view);
        }
    }
    return y;
}
fmCausalConvBlock::fmCausalConvBlock(int in_channels, int out_channels, int kernel_size) :
    in_channels_(in_channels),
    out_channels_(out_channels),
    kernel_size_(kernel_size),
    transpose_ctb_btc_(0, 2),
    transpose_btc_ctb_(0, 2) {}
fmCausalConvBlock::~fmCausalConvBlock() {
    delete conv1_;
    delete conv2_;
}
// 绑定卷积块参数
void fmCausalConvBlock::set_parameters(ggml_tensor * conv1_weight,
                                       ggml_tensor * conv1_bias,
                                       ggml_tensor * conv2_weight,
                                       ggml_tensor * conv2_bias,
                                       ggml_tensor * ln_weight,
                                       ggml_tensor * ln_bias) {
    if (conv1_ == nullptr) {
        conv1_ = new fmCausalConv1d(in_channels_, out_channels_, kernel_size_);
    }
    if (conv2_ == nullptr) {
        conv2_ = new fmCausalConv1d(out_channels_, out_channels_, kernel_size_);
    }
    conv1_->set_parameters(conv1_weight, conv1_bias);
    conv2_->set_parameters(conv2_weight, conv2_bias);
    ln_weight_ = ln_weight;
    ln_bias_   = ln_bias;
}
// 构建卷积块计算图
ggml_tensor * fmCausalConvBlock::build_forward_graph(ggml_context * ctx, ggml_tensor * x, ggml_tensor * mask) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * cur = x;
    auto apply_mask_with_transpose = [&](ggml_tensor * tensor) -> ggml_tensor * {
        ggml_tensor * tensor_btc = transpose_ctb_btc_.build_forward_graph(ctx, tensor);
        ggml_tensor * mask_btc   = transpose_ctb_btc_.build_forward_graph(ctx, mask);
        ggml_tensor * masked_btc = ggml_mul(ctx, tensor_btc, mask_btc);
        return transpose_btc_ctb_.build_forward_graph(ctx, masked_btc);
    };
    if (mask != nullptr) {
        cur = apply_mask_with_transpose(cur);
    }
    cur = conv1_->build_forward_graph(ctx, cur);
    constexpr float kLnEps = 1e-5f;
    cur                    = build_layer_norm(ctx, cur, ln_weight_, ln_bias_, kLnEps);
    cur                    = build_mish(ctx, cur);
    cur = conv2_->build_forward_graph(ctx, cur);
    if (mask != nullptr) {
        cur = apply_mask_with_transpose(cur);
    }
    return cur;
}
// 构建分块卷积块并更新缓存
ggml_tensor * fmCausalConvBlock::build_forward_chunk_graph(ggml_context * ctx,
                                                           ggml_tensor *  x,
                                                           ggml_tensor *  cnn_cache,
                                                           ggml_tensor ** new_cnn_cache) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    const int64_t Cin  = in_channels_;
    const int64_t Cout = out_channels_;
    const int64_t dt   = x->ne[1];
    const int64_t B    = x->ne[2];
    const int64_t pad  = kernel_size_ - 1;
    (void) dt;
    ggml_tensor * cache1 = nullptr;
    ggml_tensor * cache2 = nullptr;
    if (cnn_cache != nullptr) {
        const size_t nb0 = cnn_cache->nb[0];
        const size_t nb1 = cnn_cache->nb[1];
        const size_t nb2 = cnn_cache->nb[2];
        cache1 = ggml_view_3d(ctx, cnn_cache, Cin, pad, B, nb1, nb2, 0);
        const size_t offset2 = nb0 * static_cast<size_t>(Cin);
        cache2               = ggml_view_3d(ctx, cnn_cache, Cout, pad, B, nb1, nb2, offset2);
    } else {
        cache1 = nullptr;
        cache2 = nullptr;
    }
    ggml_tensor * new_cache1 = nullptr;
    ggml_tensor * cur        = conv1_->build_forward_chunk_graph(ctx, x, cache1, &new_cache1);
    constexpr float kLnEps = 1e-5f;
    cur                    = build_layer_norm(ctx, cur, ln_weight_, ln_bias_, kLnEps);
    cur                    = build_mish(ctx, cur);
    ggml_tensor * new_cache2 = nullptr;
    cur                      = conv2_->build_forward_chunk_graph(ctx, cur, cache2, &new_cache2);
    if (new_cnn_cache != nullptr) {
        ggml_tensor * merged_cache = ggml_concat(ctx, new_cache1, new_cache2, 0);
        *new_cnn_cache             = merged_cache;
    }
    return cur;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
static thread_local fmDebugContext g_fm_debug_ctx;
void fm_debug_set_context(int call_id, int step, int block) {
    g_fm_debug_ctx.call_id = call_id;
    g_fm_debug_ctx.step    = step;
    g_fm_debug_ctx.block   = block;
}
void fm_debug_clear_context() {
    g_fm_debug_ctx.call_id = -1;
    g_fm_debug_ctx.step    = -1;
    g_fm_debug_ctx.block   = -1;
}
fmDebugContext fm_debug_get_context() {
    return g_fm_debug_ctx;
}
// 构建线性层计算
ggml_tensor * build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias) {
    if (weight == nullptr) {
        return x;
    }
    ggml_tensor * y = ggml_mul_mat(ctx, weight, x);
    if (bias != nullptr) {
        y = ggml_add(ctx, y, bias);
    }
    return y;
}
// 构建 layer norm 计算
ggml_tensor * build_layer_norm(ggml_context * ctx,
                               ggml_tensor *  x,
                               ggml_tensor *  weight,
                               ggml_tensor *  bias,
                               float          eps) {
    if (x == nullptr) {
        return nullptr;
    }
    // ggml-vulkan's GGML_OP_NORM kernel assumes contiguous input (ignores nb[2]/nb[3]);
    // materialize non-contiguous views (e.g. fused-QKV Q/K slices) before normalizing.
    ggml_tensor * in  = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
    ggml_tensor * cur = ggml_norm(ctx, in, eps);
    if (weight != nullptr) {
        cur = ggml_mul(ctx, cur, weight);
    }
    if (bias != nullptr) {
        cur = ggml_add(ctx, cur, bias);
    }
    return cur;
}
ggml_tensor * build_mish(ggml_context * ctx, ggml_tensor * x) {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * zeros          = ggml_sub(ctx, x, x);
    ggml_tensor * ones           = ggml_exp(ctx, zeros);
    ggml_tensor * exp_x          = ggml_exp(ctx, x);
    ggml_tensor * exp_x_plus_one = ggml_add(ctx, exp_x, ones);
    ggml_tensor * softplus_x     = ggml_log(ctx, exp_x_plus_one);
    ggml_tensor * tanh_softplus  = ggml_tanh(ctx, softplus_x);
    ggml_tensor * y              = ggml_mul(ctx, x, tanh_softplus);
    return y;
}
ggml_tensor * build_modulate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * cur = x;
    if (scale != nullptr) {
        ggml_tensor * scaled = ggml_mul(ctx, x, scale);
        cur                  = ggml_add(ctx, cur, scaled);
    }
    if (shift != nullptr) {
        cur = ggml_add(ctx, cur, shift);
    }
    return cur;
}
ggml_tensor * build_silu(ggml_context * ctx, ggml_tensor * x) {
    if (x == nullptr) {
        return nullptr;
    }
    return ggml_silu(ctx, x);
}
ggml_tensor * build_gelu(ggml_context * ctx, ggml_tensor * x) {
    if (x == nullptr) {
        return nullptr;
    }
    return ggml_gelu(ctx, x);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
// 把 spks 扩展到时间维
ggml_tensor * fm_dit_broadcast_spks_over_time(ggml_context * ctx, ggml_tensor * spks, int64_t T, int64_t B) {
    if (ctx == nullptr || spks == nullptr) {
        return nullptr;
    }
    const int     n_dims  = ggml_n_dims(spks);
    ggml_tensor * spks_3d = nullptr;
    if (n_dims == 2) {
        spks_3d = ggml_reshape_3d(ctx, spks, spks->ne[0], 1, spks->ne[1]);
    } else if (n_dims == 3) {
        if (spks->ne[1] == 1 || spks->ne[1] == T) {
            spks_3d = spks;
        } else {
        }
    } else {
    }
    if (spks_3d->ne[1] == T) {
        return spks_3d;
    }
    const int64_t C_spk = spks_3d->ne[0];
    ggml_tensor * tmpl  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C_spk, T, B);
    return ggml_repeat(ctx, spks_3d, tmpl);
}
}  // namespace
fmDiT::fmDiT(int   in_channels,
             int   out_channels,
             float mlp_ratio,
             int   depth,
             int   num_heads,
             int   head_dim,
             int   hidden_size) :
    in_channels_(in_channels),
    out_channels_(out_channels),
    mlp_ratio_(mlp_ratio),
    depth_(depth),
    num_heads_(num_heads),
    head_dim_(head_dim),
    hidden_size_(hidden_size) {
    t_embedder_ = new fmTimestepEmbedder(hidden_size_, 256);
    blocks_.reserve(static_cast<std::size_t>(depth_));
    for (int i = 0; i < depth_; ++i) {
        blocks_.push_back(new fmDiTBlock(hidden_size_, num_heads_, head_dim_, mlp_ratio_));
    }
    final_layer_ = new fmFinalLayer(hidden_size_, out_channels_);
}
fmDiT::~fmDiT() {
    delete t_embedder_;
    t_embedder_ = nullptr;
    for (fmDiTBlock * blk : blocks_) {
        delete blk;
    }
    blocks_.clear();
    delete final_layer_;
    final_layer_ = nullptr;
}
// 绑定 DiT 输入投影参数
void fmDiT::set_parameters(ggml_tensor * in_proj_weight, ggml_tensor * in_proj_bias) {
    in_proj_weight_ = in_proj_weight;
    in_proj_bias_   = in_proj_bias;
}
// 构建 DiT blocks 的计算图
ggml_tensor * fmDiT::build_blocks_forward_graph(ggml_context * ctx,
                                                ggml_tensor *  x,
                                                ggml_tensor *  t_embed,
                                                ggml_tensor *  attn_mask) const {
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    ggml_tensor * x_hidden = build_linear(ctx, x, in_proj_weight_, in_proj_bias_);
    ggml_set_name(x_hidden, "fm_dit_x_after_in_proj");
    for (fmDiTBlock * blk : blocks_) {
        x_hidden = blk->build_forward_graph(ctx, x_hidden, t_embed, attn_mask);
    }
    ggml_set_name(x_hidden, "fm_dit_x_after_blocks");
    ggml_tensor * y = final_layer_->build_forward_graph(ctx, x_hidden, t_embed);
    ggml_set_name(y, "fm_dit_y");
    return y;
}
// 构建 DiT 前向计算图
ggml_tensor * fmDiT::build_forward_graph(ggml_context * ctx,
                                         ggml_tensor *  x,
                                         ggml_tensor *  mask,
                                         ggml_tensor *  mu,
                                         ggml_tensor *  t,
                                         ggml_tensor *  spks,
                                         ggml_tensor *  cond) const {
    if (ctx == nullptr || x == nullptr || mu == nullptr || t == nullptr) {
        return nullptr;
    }
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    ggml_tensor * t_embed = t_embedder_->build_forward_graph(ctx, t);
    ggml_tensor * t_embed_3d = ggml_reshape_3d(ctx, t_embed, hidden_size_, 1, t_embed->ne[1]);
    ggml_set_name(t_embed_3d, "fm_dit_t_embed");
    ggml_tensor * x_cat = ggml_concat(ctx, x, mu, 0);
    ggml_set_name(x_cat, "fm_dit_x_cat");
    if (spks != nullptr) {
        ggml_tensor * spks_bt = fm_dit_broadcast_spks_over_time(ctx, spks, T, t_embed->ne[1]);
        x_cat                 = ggml_concat(ctx, x_cat, spks_bt, 0);
    }
    if (cond != nullptr) {
        x_cat = ggml_concat(ctx, x_cat, cond, 0);
    }
    return build_blocks_forward_graph(ctx, x_cat, t_embed_3d, mask);
}
ggml_tensor * fmDiT::build_blocks_forward_chunk_graph(ggml_context *                     ctx,
                                                      ggml_tensor *                      x,
                                                      ggml_tensor *                      t_embed,
                                                      ggml_tensor *                      mask,
                                                      const std::vector<ggml_tensor *> & prev_cnn_cache,
                                                      const std::vector<ggml_tensor *> & prev_att_cache,
                                                      std::vector<ggml_tensor *> &       new_cnn_cache,
                                                      std::vector<ggml_tensor *> &       new_att_cache,
                                                      bool                               build_att_cache,
                                                      const fmPrecomputedStepAda *       precomputed_ada,
                                                      bool                               use_flash_attn) const {
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) T;
    (void) B;
    new_cnn_cache.clear();
    new_att_cache.clear();
    new_cnn_cache.reserve(blocks_.size());
    new_att_cache.reserve(blocks_.size());
    const bool use_ada = precomputed_ada != nullptr && precomputed_ada->valid(depth_);
    ggml_tensor * x_hidden = build_linear(ctx, x, in_proj_weight_, in_proj_bias_);
    for (std::size_t i = 0; i < blocks_.size(); ++i) {
        fmDiTBlock *  blk      = blocks_[i];
        ggml_tensor * prev_cnn = nullptr;
        ggml_tensor * prev_att = nullptr;
        if (i < prev_cnn_cache.size()) {
            prev_cnn = prev_cnn_cache[i];
        }
        if (i < prev_att_cache.size()) {
            prev_att = prev_att_cache[i];
        }
        ggml_tensor * this_new_cnn = nullptr;
        ggml_tensor * this_new_att = nullptr;
        ggml_tensor * blk_ada      = use_ada ? precomputed_ada->blocks[i] : nullptr;
        x_hidden = blk->build_forward_chunk_graph(ctx, x_hidden, t_embed, prev_cnn, prev_att, mask, &this_new_cnn,
                                                  build_att_cache ? &this_new_att : nullptr, blk_ada, use_flash_attn);
        new_cnn_cache.push_back(this_new_cnn);
        if (build_att_cache) {
            new_att_cache.push_back(this_new_att);
        }
    }
    ggml_tensor * final_ada = use_ada ? precomputed_ada->final_ada : nullptr;
    ggml_tensor * y = final_layer_->build_forward_graph(ctx, x_hidden, t_embed, final_ada);
    return y;
}
// 构建 DiT 分块前向并更新缓存
ggml_tensor * fmDiT::build_forward_chunk_graph(ggml_context *                     ctx,
                                               ggml_tensor *                      x,
                                               ggml_tensor *                      mu,
                                               ggml_tensor *                      t,
                                               ggml_tensor *                      spks,
                                               ggml_tensor *                      cond,
                                               const std::vector<ggml_tensor *> & prev_cnn_cache,
                                               const std::vector<ggml_tensor *> & prev_att_cache,
                                               std::vector<ggml_tensor *> &       new_cnn_cache,
                                               std::vector<ggml_tensor *> &       new_att_cache) const {
    if (ctx == nullptr || x == nullptr || mu == nullptr || t == nullptr) {
        new_cnn_cache.clear();
        new_att_cache.clear();
        return nullptr;
    }
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    ggml_tensor * t_embed = t_embedder_->build_forward_graph(ctx, t);
    ggml_tensor * t_embed_3d = ggml_reshape_3d(ctx, t_embed, hidden_size_, 1, t_embed->ne[1]);
    ggml_tensor * x_cat = ggml_concat(ctx, x, mu, 0);
    if (spks != nullptr) {
        ggml_tensor * spks_bt = fm_dit_broadcast_spks_over_time(ctx, spks, T, t_embed->ne[1]);
        x_cat                 = ggml_concat(ctx, x_cat, spks_bt, 0);
    }
    if (cond != nullptr) {
        x_cat = ggml_concat(ctx, x_cat, cond, 0);
    }
    ggml_tensor * mask = nullptr;
    return build_blocks_forward_chunk_graph(ctx, x_cat, t_embed_3d, mask, prev_cnn_cache, prev_att_cache, new_cnn_cache,
                                            new_att_cache);
}
// Opt #1: 在 ODE N 步循环外预先构建 [mu ⊕ spks_bt ⊕ cond]。
// 等价于 build_forward_chunk_graph 内部 L1457-1464 的 concat 链，区别是：
// - 只依赖 caller 传入的 mu/spks/cond（ODE 外 tensor），不需要 x/t
// - 返回的 cond_cat 节点是"对 graph 的一个引用"；caller 可把它传给 5 次不同 step 的
//   build_forward_chunk_graph_pre，ggml 在 graph 执行时只对该节点计算一次
// concat 顺序严格保持原样：((mu, spks_bt), cond)；保证与原代码 bit-exact
ggml_tensor * fmDiT::build_cond_cat(ggml_context * ctx,
                                     ggml_tensor *  mu,
                                     ggml_tensor *  spks,
                                     ggml_tensor *  cond,
                                     int64_t        T,
                                     int64_t        B_total) const {
    if (ctx == nullptr || mu == nullptr) {
        return nullptr;
    }
    ggml_tensor * cat = mu;
    if (spks != nullptr) {
        ggml_tensor * spks_bt = fm_dit_broadcast_spks_over_time(ctx, spks, T, B_total);
        cat                   = ggml_concat(ctx, cat, spks_bt, 0);
    }
    if (cond != nullptr) {
        cat = ggml_concat(ctx, cat, cond, 0);
    }
    return cat;
}
// Opt #1: 使用预构建 cond_cat 的 chunk 前向。每步只做一次 concat(x, cond_cat, 0)。
// 等价于 build_forward_chunk_graph 在 caller 已显式算出 cond_cat = [mu ⊕ spks_bt ⊕ cond] 的场景。
ggml_tensor * fmDiT::build_forward_chunk_graph_pre(ggml_context *                     ctx,
                                                   ggml_tensor *                      x,
                                                   ggml_tensor *                      cond_cat,
                                                   ggml_tensor *                      t,
                                                   const std::vector<ggml_tensor *> & prev_cnn_cache,
                                                   const std::vector<ggml_tensor *> & prev_att_cache,
                                                   std::vector<ggml_tensor *> &       new_cnn_cache,
                                                   std::vector<ggml_tensor *> &       new_att_cache,
                                                   bool                               build_att_cache,
                                                   const fmPrecomputedStepAda *       precomputed_ada,
                                                   bool                               use_flash_attn) const {
    const bool use_ada = precomputed_ada != nullptr && precomputed_ada->valid(depth_);
    if (ctx == nullptr || x == nullptr || cond_cat == nullptr || (!use_ada && t == nullptr)) {
        new_cnn_cache.clear();
        new_att_cache.clear();
        return nullptr;
    }
    ggml_tensor * t_embed_3d = nullptr;
    if (!use_ada) {
        ggml_tensor * t_embed = t_embedder_->build_forward_graph(ctx, t);
        t_embed_3d            = ggml_reshape_3d(ctx, t_embed, hidden_size_, 1, t_embed->ne[1]);
    }
    ggml_tensor * x_cat = ggml_concat(ctx, x, cond_cat, 0);
    ggml_tensor * mask  = nullptr;
    return build_blocks_forward_chunk_graph(ctx, x_cat, t_embed_3d, mask, prev_cnn_cache, prev_att_cache, new_cnn_cache,
                                            new_att_cache, build_att_cache, use_ada ? precomputed_ada : nullptr,
                                            use_flash_attn);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
constexpr float kLnEps = 1e-6f;
// 从张量里取出一个标量 view
static ggml_tensor * fm_dit_blk_view_scalar_3d(ggml_context * ctx, ggml_tensor * t3d, int64_t i0, int64_t i1, int64_t i2) {
    if (ctx == nullptr || t3d == nullptr) {
        return nullptr;
    }
    const size_t offset = static_cast<size_t>(i0) * t3d->nb[0] + static_cast<size_t>(i1) * t3d->nb[1] +
                          static_cast<size_t>(i2) * t3d->nb[2];
    return ggml_view_1d(ctx, t3d, 1, offset);
}
// 把输入沿通道切成九段
void fm_dit_blk_split_into_9_chunks(ggml_context * ctx, ggml_tensor * input, int chunk_size, ggml_tensor ** out_chunks) {
    const int64_t ne1 = input->ne[1];
    const int64_t ne2 = input->ne[2];
    for (int i = 0; i < 9; ++i) {
        const size_t offset = static_cast<size_t>(i * chunk_size) * input->nb[0];
        out_chunks[i]       = ggml_view_3d(ctx, input, chunk_size, ne1, ne2, input->nb[1], input->nb[2], offset);
    }
}
}  // namespace
fmDiTBlock::fmDiTBlock(int hidden_size, int num_heads, int head_dim, float mlp_ratio) :
    hidden_size_(hidden_size),
    num_heads_(num_heads),
    head_dim_(head_dim),
    mlp_ratio_(mlp_ratio) {
    attn_ = new fmAttention(hidden_size, num_heads, head_dim, true, true, 0.0f, 0.0f, 1e-5f);
    conv_ = new fmCausalConvBlock(hidden_size, hidden_size, 3);
    int mlp_hidden = static_cast<int>(hidden_size * mlp_ratio);
    mlp_           = new fmMLP(hidden_size, mlp_hidden, hidden_size, "gelu", nullptr, true, 0.0f);
}
fmDiTBlock::~fmDiTBlock() {
    delete attn_;
    delete conv_;
    delete mlp_;
}
// 绑定 block 的归一化和调制参数
void fmDiTBlock::set_parameters(ggml_tensor * norm1_weight,
                                ggml_tensor * norm1_bias,
                                ggml_tensor * norm2_weight,
                                ggml_tensor * norm2_bias,
                                ggml_tensor * norm3_weight,
                                ggml_tensor * norm3_bias,
                                ggml_tensor * ada_weight,
                                ggml_tensor * ada_bias) {
    norm1_weight_ = norm1_weight;
    norm1_bias_   = norm1_bias;
    norm2_weight_ = norm2_weight;
    norm2_bias_   = norm2_bias;
    norm3_weight_ = norm3_weight;
    norm3_bias_   = norm3_bias;
    ada_weight_   = ada_weight;
    ada_bias_     = ada_bias;
}
void fmDiTBlock::set_attention_parameters(ggml_tensor * to_q_weight,
                                          ggml_tensor * to_q_bias,
                                          ggml_tensor * to_k_weight,
                                          ggml_tensor * to_k_bias,
                                          ggml_tensor * to_v_weight,
                                          ggml_tensor * to_v_bias,
                                          ggml_tensor * q_norm_weight,
                                          ggml_tensor * q_norm_bias,
                                          ggml_tensor * k_norm_weight,
                                          ggml_tensor * k_norm_bias,
                                          ggml_tensor * proj_weight,
                                          ggml_tensor * proj_bias,
                                          ggml_tensor * to_qkv_weight,
                                          ggml_tensor * to_qkv_bias) {
    if (attn_ != nullptr) {
        attn_->set_parameters(to_q_weight, to_q_bias, to_k_weight, to_k_bias, to_v_weight, to_v_bias, q_norm_weight,
                              q_norm_bias, k_norm_weight, k_norm_bias, proj_weight, proj_bias, to_qkv_weight,
                              to_qkv_bias);
    }
}
void fmDiTBlock::set_conv_parameters(ggml_tensor * conv1_weight,
                                     ggml_tensor * conv1_bias,
                                     ggml_tensor * conv2_weight,
                                     ggml_tensor * conv2_bias,
                                     ggml_tensor * ln_weight,
                                     ggml_tensor * ln_bias) {
    if (conv_ != nullptr) {
        conv_->set_parameters(conv1_weight, conv1_bias, conv2_weight, conv2_bias, ln_weight, ln_bias);
    }
}
void fmDiTBlock::set_mlp_parameters(ggml_tensor * fc1_weight,
                                    ggml_tensor * fc1_bias,
                                    ggml_tensor * fc2_weight,
                                    ggml_tensor * fc2_bias) {
    if (mlp_ != nullptr) {
        mlp_->set_parameters(fc1_weight, fc1_bias, fc2_weight, fc2_bias);
    }
}
ggml_tensor * fmDiTBlock::build_ada_graph(ggml_context * ctx, ggml_tensor * c) const {
    if (ctx == nullptr || c == nullptr) {
        return nullptr;
    }
    ggml_tensor * c_silu = build_silu(ctx, c);
    return build_linear(ctx, c_silu, ada_weight_, ada_bias_);
}
// 构建 DiT block 的前向计算图
ggml_tensor * fmDiTBlock::build_forward_graph(ggml_context * ctx,
                                              ggml_tensor *  x,
                                              ggml_tensor *  c,
                                              ggml_tensor *  attn_mask) const {
    if (x == nullptr || c == nullptr) {
        return nullptr;
    }
    ggml_tensor * ada_out = build_ada_graph(ctx, c);
    ggml_tensor * chunks[9];
    fm_dit_blk_split_into_9_chunks(ctx, ada_out, hidden_size_, chunks);
    ggml_tensor * shift_msa  = chunks[0];
    ggml_tensor * scale_msa  = chunks[1];
    ggml_tensor * gate_msa   = chunks[2];
    ggml_tensor * shift_mlp  = chunks[3];
    ggml_tensor * scale_mlp  = chunks[4];
    ggml_tensor * gate_mlp   = chunks[5];
    ggml_tensor * shift_conv = chunks[6];
    ggml_tensor * scale_conv = chunks[7];
    ggml_tensor * gate_conv  = chunks[8];
    ggml_tensor * x_norm1 = build_layer_norm(ctx, x, norm1_weight_, norm1_bias_, kLnEps);
    ggml_tensor * x_mod1  = build_modulate(ctx, x_norm1, shift_msa, scale_msa);
    ggml_tensor * x_attn  = attn_->build_forward_graph(ctx, x_mod1, attn_mask);
    ggml_tensor * x_attn_gated = ggml_mul(ctx, x_attn, gate_msa);
    x                          = ggml_add(ctx, x, x_attn_gated);
    ggml_tensor * x_norm3      = build_layer_norm(ctx, x, norm3_weight_, norm3_bias_, kLnEps);
    ggml_tensor * x_mod3       = build_modulate(ctx, x_norm3, shift_conv, scale_conv);
    ggml_tensor * x_conv       = conv_->build_forward_graph(ctx, x_mod3, nullptr);
    ggml_tensor * x_conv_gated = ggml_mul(ctx, x_conv, gate_conv);
    x                          = ggml_add(ctx, x, x_conv_gated);
    ggml_tensor * x_norm2     = build_layer_norm(ctx, x, norm2_weight_, norm2_bias_, kLnEps);
    ggml_tensor * x_mod2      = build_modulate(ctx, x_norm2, shift_mlp, scale_mlp);
    ggml_tensor * x_mlp       = mlp_->build_forward_graph(ctx, x_mod2);
    ggml_tensor * x_mlp_gated = ggml_mul(ctx, x_mlp, gate_mlp);
    x                         = ggml_add(ctx, x, x_mlp_gated);
    return x;
}
// 构建 DiT block 分块前向并更新缓存
ggml_tensor * fmDiTBlock::build_forward_chunk_graph(ggml_context * ctx,
                                                    ggml_tensor *  x,
                                                    ggml_tensor *  c,
                                                    ggml_tensor *  cnn_cache,
                                                    ggml_tensor *  att_cache,
                                                    ggml_tensor *  mask,
                                                    ggml_tensor ** new_cnn_cache,
                                                    ggml_tensor ** new_att_cache,
                                                    ggml_tensor *  precomputed_ada,
                                                    bool           use_flash_attn) const {
    if (x == nullptr || (c == nullptr && precomputed_ada == nullptr)) {
        return nullptr;
    }
    ggml_tensor * ada_out = precomputed_ada != nullptr ? precomputed_ada : build_ada_graph(ctx, c);
    ggml_tensor * chunks[9];
    fm_dit_blk_split_into_9_chunks(ctx, ada_out, hidden_size_, chunks);
    ggml_tensor * shift_msa  = chunks[0];
    ggml_tensor * scale_msa  = chunks[1];
    ggml_tensor * gate_msa   = chunks[2];
    ggml_tensor * shift_mlp  = chunks[3];
    ggml_tensor * scale_mlp  = chunks[4];
    ggml_tensor * gate_mlp   = chunks[5];
    ggml_tensor * shift_conv = chunks[6];
    ggml_tensor * scale_conv = chunks[7];
    ggml_tensor * gate_conv  = chunks[8];
    ggml_tensor * x_norm1 = build_layer_norm(ctx, x, norm1_weight_, norm1_bias_, kLnEps);
    ggml_tensor * x_mod1  = build_modulate(ctx, x_norm1, shift_msa, scale_msa);
    ggml_tensor * local_new_att_cache = nullptr;
    ggml_tensor * x_attn = attn_->build_forward_chunk_graph(
        ctx, x_mod1, att_cache, mask, new_att_cache ? &local_new_att_cache : nullptr, use_flash_attn);
    ggml_tensor * x_attn_gated = ggml_mul(ctx, x_attn, gate_msa);
    x                          = ggml_add(ctx, x, x_attn_gated);
    ggml_tensor * x_norm3             = build_layer_norm(ctx, x, norm3_weight_, norm3_bias_, kLnEps);
    ggml_tensor * x_mod3              = build_modulate(ctx, x_norm3, shift_conv, scale_conv);
    ggml_tensor * local_new_cnn_cache = nullptr;
    ggml_tensor * x_conv              = conv_->build_forward_chunk_graph(ctx, x_mod3, cnn_cache, &local_new_cnn_cache);
    ggml_tensor * x_conv_gated        = ggml_mul(ctx, x_conv, gate_conv);
    x                                 = ggml_add(ctx, x, x_conv_gated);
    ggml_tensor * x_norm2     = build_layer_norm(ctx, x, norm2_weight_, norm2_bias_, kLnEps);
    ggml_tensor * x_mod2      = build_modulate(ctx, x_norm2, shift_mlp, scale_mlp);
    ggml_tensor * x_mlp       = mlp_->build_forward_graph(ctx, x_mod2);
    ggml_tensor * x_mlp_gated = ggml_mul(ctx, x_mlp, gate_mlp);
    x                         = ggml_add(ctx, x, x_mlp_gated);
    if (new_cnn_cache != nullptr) {
        *new_cnn_cache = local_new_cnn_cache;
    }
    if (new_att_cache != nullptr) {
        *new_att_cache = local_new_att_cache;
    }
    return x;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 初始化 final layer 的尺寸信息
fmFinalLayer::fmFinalLayer(int hidden_size, int out_channels) :
    hidden_size_(hidden_size),
    out_channels_(out_channels) {}
// 绑定 final layer 的参数
void fmFinalLayer::set_parameters(ggml_tensor * ada_weight,
                                  ggml_tensor * ada_bias,
                                  ggml_tensor * ln_weight,
                                  ggml_tensor * ln_bias,
                                  ggml_tensor * linear_weight,
                                  ggml_tensor * linear_bias) {
    ada_weight_    = ada_weight;
    ada_bias_      = ada_bias;
    ln_weight_     = ln_weight;
    ln_bias_       = ln_bias;
    linear_weight_ = linear_weight;
    linear_bias_   = linear_bias;
}
ggml_tensor * fmFinalLayer::build_ada_graph(ggml_context * ctx, ggml_tensor * c) const {
    if (ctx == nullptr || c == nullptr) {
        return nullptr;
    }
    ggml_tensor * c_silu = build_silu(ctx, c);
    return build_linear(ctx, c_silu, ada_weight_, ada_bias_);
}
// 构建 final layer 的计算图
ggml_tensor * fmFinalLayer::build_forward_graph(ggml_context * ctx,
                                                ggml_tensor *  x,
                                                ggml_tensor *  c,
                                                ggml_tensor *  precomputed_ada) const {
    if (ctx == nullptr || x == nullptr || (c == nullptr && precomputed_ada == nullptr)) {
        return nullptr;
    }
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) T;
    ggml_tensor * ada_out = precomputed_ada != nullptr ? precomputed_ada : build_ada_graph(ctx, c);
    const int64_t half = C;
    const size_t  nb0  = ada_out->nb[0];
    const size_t  nb1  = ada_out->nb[1];
    const size_t  nb2  = ada_out->nb[2];
    ggml_tensor * shift = ggml_view_3d(ctx, ada_out, half, 1, B, nb1, nb2, 0);
    ggml_tensor * scale = ggml_view_3d(ctx, ada_out, half, 1, B, nb1, nb2, half * nb0);
    constexpr float kLnEps = 1e-6f;
    ggml_tensor *   x_norm = build_layer_norm(ctx, x, ln_weight_, ln_bias_, kLnEps);
    ggml_tensor * x_mod = build_modulate(ctx, x_norm, shift, scale);
    ggml_tensor * y = build_linear(ctx, x_mod, linear_weight_, linear_bias_);
    return y;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
static void free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
static void free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
static void free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
}  // namespace
fmFlowMatchingModelLoaderGGUF::fmFlowMatchingModelLoaderGGUF() = default;
fmFlowMatchingModelLoaderGGUF::~fmFlowMatchingModelLoaderGGUF() {
    reset();
}
// 释放旧资源并重置状态
void fmFlowMatchingModelLoaderGGUF::reset() {
    tensors_.clear();
    fused_qkv_.clear();
    free_backend_buffer(buf_fused_);
    buf_fused_ = nullptr;
    free_ggml_context(ctx_fused_);
    ctx_fused_ = nullptr;
    free_backend_buffer(buf_weights_);
    buf_weights_ = nullptr;
    free_ggml_context(ctx_data_);
    ctx_data_ = nullptr;
    free_ggml_context(ctx_meta_);
    ctx_meta_ = nullptr;
    free_gguf_context(ctx_gguf_);
    ctx_gguf_ = nullptr;
    backend_ = nullptr;
    path_.clear();
}
// 从 gguf 加载权重到后端
bool fmFlowMatchingModelLoaderGGUF::load_from_file(const std::string & gguf_path, ggml_backend_t backend) {
    reset();
    if (!backend) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: backend is null\n");
        return false;
    }
    backend_ = backend;
    path_    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf_ = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta_ = meta;
    if (!ctx_meta_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: gguf meta ctx is null: %s\n", gguf_path.c_str());
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf_);
    if (n_tensors <= 0) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf_) + gguf_get_tensor_offset(ctx_gguf_, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = static_cast<size_t>(n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data_              = ggml_init(data_params);
    if (!ctx_data_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: failed to init ctx_data\n");
        return false;
    }
    tensors_.reserve(static_cast<size_t>(n_tensors));
    std::vector<ggml_tensor *> to_load;
    to_load.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta_, name);
        if (!meta_tensor) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: missing meta tensor: %s\n", name);
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data_, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors_.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    buf_weights_                    = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data_, buft);
    if (!buf_weights_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: failed to open file stream: %s\n", gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    for (ggml_tensor * t : to_load) {
        if (!t || !t->name) {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        if (!fin) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), static_cast<std::streamsize>(nbytes));
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes));
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
        if (!fin) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: read failed for tensor: %s\n", t->name);
            return false;
        }
    }
    if (!ggml_backend_synchronize_status(backend_)) {
        LOG_ERROR("fmFlowMatchingModelLoaderGGUF: backend transfer failed while loading %s\n", gguf_path.c_str());
        reset();
        return false;
    }
    return true;
}
// Phase 2.3: build fused QKV weight/bias for all `depth` DiT blocks.
// Supports any row-major 2D weight type (F32, F16, Q8_0, etc.) as long as
// to_{q,k,v}.weight share identical ggml_type and contiguous [dim, dim] layout
// with dim divisible by ggml_blck_size(w_type). Transactional: on any failure,
// frees all local allocations and leaves fused_qkv_ empty.
bool fmFlowMatchingModelLoaderGGUF::build_fused_qkv(int depth, int dim) {
    if (depth <= 0 || dim <= 0) {
        LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: bad depth=%d dim=%d\n", depth, dim);
        return false;
    }
    if (!backend_) {
        LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: backend is null\n");
        return false;
    }
    if (!fused_qkv_.empty()) {
        return static_cast<int>(fused_qkv_.size()) == depth &&
               fused_qkv_[0].weight != nullptr &&
               fused_qkv_[0].weight->ne[0] == static_cast<int64_t>(dim);
    }
    const int64_t D  = static_cast<int64_t>(dim);
    const int64_t D3 = 3 * D;

    struct block_src {
        ggml_tensor * q_w = nullptr;
        ggml_tensor * k_w = nullptr;
        ggml_tensor * v_w = nullptr;
        ggml_tensor * q_b = nullptr;
        ggml_tensor * k_b = nullptr;
        ggml_tensor * v_b = nullptr;
        ggml_type     w_type = GGML_TYPE_F32;
        size_t        seg_w_bytes = 0;
    };
    std::vector<block_src> srcs(static_cast<size_t>(depth));

    for (int i = 0; i < depth; ++i) {
        const std::string prefix = "estimator.blocks." + std::to_string(i) + ".attn.";
        auto & s = srcs[static_cast<size_t>(i)];
        s.q_w = get_tensor(prefix + "to_q.weight");
        s.k_w = get_tensor(prefix + "to_k.weight");
        s.v_w = get_tensor(prefix + "to_v.weight");
        s.q_b = get_tensor(prefix + "to_q.bias");
        s.k_b = get_tensor(prefix + "to_k.bias");
        s.v_b = get_tensor(prefix + "to_v.bias");
        if (!s.q_w || !s.k_w || !s.v_w || !s.q_b || !s.k_b || !s.v_b) {
            LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: missing src tensor at block %d\n", i);
            return false;
        }
        const ggml_type wt = s.q_w->type;
        const int64_t   bs = ggml_blck_size(wt);
        if (bs <= 0 || (D % bs) != 0) {
            LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: unsupported weight type %d for dim=%lld at block %d\n",
                      static_cast<int>(wt), static_cast<long long>(D), i);
            return false;
        }
        auto w_ok = [D, wt](const ggml_tensor * t) {
            return t && t->type == wt && ggml_is_contiguous(t) &&
                   t->ne[0] == D && t->ne[1] == D && t->ne[2] == 1 && t->ne[3] == 1;
        };
        auto b_ok = [D](const ggml_tensor * t) {
            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                   t->ne[0] == D && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
        };
        if (!w_ok(s.q_w) || !w_ok(s.k_w) || !w_ok(s.v_w) ||
            !b_ok(s.q_b) || !b_ok(s.k_b) || !b_ok(s.v_b)) {
            LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: shape/type mismatch at block %d\n", i);
            return false;
        }
        const size_t seg_bytes = ggml_nbytes(s.q_w);
        const size_t expected  = ggml_row_size(wt, D) * static_cast<size_t>(D);
        if (seg_bytes == 0 || seg_bytes != expected ||
            ggml_nbytes(s.k_w) != seg_bytes || ggml_nbytes(s.v_w) != seg_bytes) {
            LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: weight byte size mismatch at block %d\n", i);
            return false;
        }
        s.w_type      = wt;
        s.seg_w_bytes = seg_bytes;
    }

    ggml_init_params fused_params{};
    fused_params.mem_size   = static_cast<size_t>(2 * depth + 1) * ggml_tensor_overhead();
    fused_params.mem_buffer = nullptr;
    fused_params.no_alloc   = true;
    ggml_context * local_ctx = ggml_init(fused_params);
    if (!local_ctx) {
        LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: ggml_init(ctx_fused) failed\n");
        return false;
    }
    std::vector<fmFusedQKV> local_fused(static_cast<size_t>(depth));
    for (int i = 0; i < depth; ++i) {
        const auto & s = srcs[static_cast<size_t>(i)];
        ggml_tensor * w = ggml_new_tensor_2d(local_ctx, s.w_type, D, D3);
        ggml_tensor * b = ggml_new_tensor_1d(local_ctx, GGML_TYPE_F32, D3);
        if (!w || !b || ggml_nbytes(w) != 3 * s.seg_w_bytes) {
            LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: ggml_new_tensor_{1d,2d} failed at block %d\n", i);
            free_ggml_context(local_ctx);
            return false;
        }
        const std::string tag_w = "fm.fused_qkv.w." + std::to_string(i);
        const std::string tag_b = "fm.fused_qkv.b." + std::to_string(i);
        ggml_set_name(w, tag_w.c_str());
        ggml_set_name(b, tag_b.c_str());
        local_fused[static_cast<size_t>(i)] = fmFusedQKV{ w, b };
    }
    ggml_backend_buffer_type_t buft      = ggml_backend_get_default_buffer_type(backend_);
    ggml_backend_buffer_t      local_buf = ggml_backend_alloc_ctx_tensors_from_buft(local_ctx, buft);
    if (!local_buf) {
        LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: alloc_ctx_tensors_from_buft failed\n");
        free_ggml_context(local_ctx);
        return false;
    }
    ggml_backend_buffer_set_usage(local_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> host_w;
    std::vector<float>   host_b(static_cast<size_t>(D3));
    const size_t         seg_b_bytes = static_cast<size_t>(D) * sizeof(float);
    for (int i = 0; i < depth; ++i) {
        const auto & s = srcs[static_cast<size_t>(i)];
        host_w.resize(3 * s.seg_w_bytes);
        ggml_backend_tensor_get(s.q_w, host_w.data() + 0 * s.seg_w_bytes, 0, s.seg_w_bytes);
        ggml_backend_tensor_get(s.k_w, host_w.data() + 1 * s.seg_w_bytes, 0, s.seg_w_bytes);
        ggml_backend_tensor_get(s.v_w, host_w.data() + 2 * s.seg_w_bytes, 0, s.seg_w_bytes);
        ggml_backend_tensor_get(s.q_b, host_b.data() + 0 * D, 0, seg_b_bytes);
        ggml_backend_tensor_get(s.k_b, host_b.data() + 1 * D, 0, seg_b_bytes);
        ggml_backend_tensor_get(s.v_b, host_b.data() + 2 * D, 0, seg_b_bytes);
        ggml_tensor * w = local_fused[static_cast<size_t>(i)].weight;
        ggml_tensor * b = local_fused[static_cast<size_t>(i)].bias;
        ggml_backend_tensor_set(w, host_w.data(), 0, host_w.size());
        ggml_backend_tensor_set(b, host_b.data(), 0, 3 * seg_b_bytes);
    }
    if (!ggml_backend_synchronize_status(backend_)) {
        LOG_ERROR("fmFlowMatchingModelLoaderGGUF::build_fused_qkv: backend transfer failed\n");
        free_backend_buffer(local_buf);
        free_ggml_context(local_ctx);
        return false;
    }
    ctx_fused_ = local_ctx;
    buf_fused_ = local_buf;
    fused_qkv_ = std::move(local_fused);
    return true;
}
// 按名称获取张量
ggml_tensor * fmFlowMatchingModelLoaderGGUF::get_tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 生成基于长度的 pad mask
ggml_tensor * fmFlowMatchingMaskUtils::make_pad_mask(ggml_context *           ctx,
                                                     const std::vector<int> & lengths,
                                                     int                      max_len) {
    if (ctx == nullptr || lengths.empty()) {
        return nullptr;
    }
    const int batch_size       = static_cast<int>(lengths.size());
    int       inferred_max_len = 0;
    // 推断有效的 max len
    if (max_len > 0) {
        inferred_max_len = max_len;
    } else {
        for (int len : lengths) {
            if (len > inferred_max_len) {
                inferred_max_len = len;
            }
        }
    }
    if (inferred_max_len <= 0) {
        return nullptr;
    }
    ggml_tensor * lengths_vec = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, batch_size);
    ggml_set_name(lengths_vec, "pad_mask_lengths");
    ggml_tensor * range_vec = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inferred_max_len);
    ggml_set_name(range_vec, "pad_mask_range");
    ggml_tensor * lengths_2d = ggml_reshape_2d(ctx, lengths_vec, 1, batch_size);
    ggml_tensor * range_2d   = ggml_reshape_2d(ctx, range_vec, inferred_max_len, 1);
    ggml_tensor * tmpl       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inferred_max_len, batch_size);
    ggml_tensor * lengths_bt = ggml_repeat(ctx, lengths_2d, tmpl);
    ggml_tensor * range_bt   = ggml_repeat(ctx, range_2d, tmpl);
    ggml_tensor * diff   = ggml_sub(ctx, range_bt, lengths_bt);
    ggml_tensor * mask_f = ggml_step(ctx, diff);
    return mask_f;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 初始化 MLP 的尺寸参数
fmMLP::fmMLP(int          in_features,
             int          hidden_features,
             int          out_features,
             const char * act_layer,
             const char * norm_layer,
             bool         bias,
             float        drop) :
    in_features_(in_features),
    hidden_features_(hidden_features > 0 ? hidden_features : in_features),
    out_features_(out_features > 0 ? out_features : in_features),
    act_layer_(act_layer),
    norm_layer_(norm_layer),
    bias_(bias),
    drop_(drop) {}
// 绑定 MLP 的权重参数
void fmMLP::set_parameters(ggml_tensor * fc1_weight,
                           ggml_tensor * fc1_bias,
                           ggml_tensor * fc2_weight,
                           ggml_tensor * fc2_bias) {
    fc1_weight_ = fc1_weight;
    fc1_bias_   = fc1_bias;
    fc2_weight_ = fc2_weight;
    fc2_bias_   = fc2_bias;
}
// 构建 MLP 前向计算图
ggml_tensor * fmMLP::build_forward_graph(ggml_context * ctx, ggml_tensor * x) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * h = build_linear(ctx, x, fc1_weight_, fc1_bias_);
    h = ggml_gelu(ctx, h);
    ggml_tensor * out = build_linear(ctx, h, fc2_weight_, fc2_bias_);
    return out;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
// 判断 backend 是否为设备后端
bool fm_loader_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
void backend_tensor_set(ggml_backend_t backend,
                                      ggml_tensor *  tensor,
                                      const void *   data,
                                      size_t         size_bytes) {
    if (!backend || !tensor || !data) {
        return;
    }
    if (fm_loader_backend_is_device(backend)) {
        ggml_backend_tensor_set_async(backend, tensor, data, 0, size_bytes);
    } else {
        ggml_backend_tensor_set(tensor, data, 0, size_bytes);
    }
}
// Phase 2.3: env gate for fused QKV. Default ON (returns true when unset or
// non-"0"), opt-out with OMNI_T2W_FUSED_QKV=0.  Evaluated once per process.
bool fm_fused_qkv_enabled() {
    static const bool enabled = [] {
        const char * s = std::getenv("OMNI_T2W_FUSED_QKV");
        return (s == nullptr) || (s[0] != '0');
    }();
    return enabled;
}
// 把 gguf 权重绑定到 DiT 模型
void fm_loader_bind_all_weights(fmFlowMatchingModelLoaderGGUF & loader, fmDiT & dit) {
    fmTimestepEmbedder * te = dit.timestep_embedder();
    te->set_parameters(
        loader.get_tensor("estimator.t_embedder.mlp.0.weight"), loader.get_tensor("estimator.t_embedder.mlp.0.bias"),
        loader.get_tensor("estimator.t_embedder.mlp.2.weight"), loader.get_tensor("estimator.t_embedder.mlp.2.bias"));
    dit.set_parameters(loader.get_tensor("estimator.in_proj.weight"), loader.get_tensor("estimator.in_proj.bias"));
    auto & blocks = dit.blocks();
    const int depth = (int) blocks.size();
    // Phase 2.3: optionally pre-build fused QKV weights once per loader.
    const bool fused_enabled = fm_fused_qkv_enabled() && depth > 0 && dit.hidden_size() > 0 &&
                               loader.build_fused_qkv(depth, dit.hidden_size());
    const auto & fused_qkv = loader.fused_qkv();
    for (int i = 0; i < depth; ++i) {
        fmDiTBlock * blk = blocks[(size_t) i];
        blk->set_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.weight"),
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.bias"));
        ggml_tensor * qkv_w = nullptr;
        ggml_tensor * qkv_b = nullptr;
        if (fused_enabled && (size_t) i < fused_qkv.size()) {
            qkv_w = fused_qkv[(size_t) i].weight;
            qkv_b = fused_qkv[(size_t) i].bias;
        }
        blk->set_attention_parameters(
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.proj.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.proj.bias"), qkv_w, qkv_b);
        blk->set_conv_parameters(loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.1.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.1.bias"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.6.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.6.bias"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.bias"));
        blk->set_mlp_parameters(loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc1.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc1.bias"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc2.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc2.bias"));
    }
    fmFinalLayer * fl = dit.final_layer();
    fl->set_parameters(loader.get_tensor("estimator.final_layer.adaLN_modulation.1.weight"),
                       loader.get_tensor("estimator.final_layer.adaLN_modulation.1.bias"), nullptr, nullptr,
                       loader.get_tensor("estimator.final_layer.linear.weight"),
                       loader.get_tensor("estimator.final_layer.linear.bias"));
}
}  // namespace
fmFlowMatchingGGUFModelLoader::fmFlowMatchingGGUFModelLoader() = default;
fmFlowMatchingGGUFModelLoader::~fmFlowMatchingGGUFModelLoader() {
    reset();
}
void fmFlowMatchingGGUFModelLoader::reset() {
    weights_.reset();
    estimator_.reset();
    cfm_.reset();
    if (galloc_) {
        ggml_gallocr_free(galloc_);
        galloc_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    gguf_path_.clear();
    chunk_call_id_ = 0;
}
bool fmFlowMatchingGGUFModelLoader::init_backend(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_t2w_init_backend(device, /*allow_vulkan=*/true, backend_name_, "fmFlowMatchingGGUFModelLoader");
    if (!backend_) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: failed to init backend\n");
        return false;
    }
    return true;
}
void fmFlowMatchingGGUFModelLoader::set_num_threads(int n_threads) {
    num_threads_ = n_threads > 0 ? n_threads : 1;
}
void fmFlowMatchingGGUFModelLoader::reset_stream() {
    chunk_call_id_ = 0;
    if (cfm_) {
        cfm_->reset_stream_state();
    }
}
// 把权重张量绑定到模型结构
bool fmFlowMatchingGGUFModelLoader::bind_parameters() {
    if (!weights_ || !estimator_) {
        return false;
    }
    fm_loader_bind_all_weights(*weights_, *estimator_);
    return true;
}
// 从 gguf 加载并初始化模型
bool fmFlowMatchingGGUFModelLoader::load_from_gguf(const std::string & gguf_path, const std::string & device) {
    reset();
    gguf_path_ = gguf_path;
    if (!init_backend(device)) {
        return false;
    }
    weights_ = std::make_unique<fmFlowMatchingModelLoaderGGUF>();
    if (!weights_->load_from_file(gguf_path, backend_)) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: gguf weight load failed: %s\n", gguf_path.c_str());
        reset();
        return false;
    }
    estimator_ =
        std::make_shared<fmDiT>(in_channels_, out_channels_, mlp_ratio_, depth_, num_heads_, head_dim_, hidden_size_);
    cfm_ = std::make_shared<fmCausalConditionalCFM>(estimator_, inference_cfg_rate_);
    if (!bind_parameters()) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: parameter binding failed\n");
        reset();
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    galloc_                         = ggml_gallocr_new(buft);
    if (!galloc_) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: failed to create ggml_gallocr\n");
        reset();
        return false;
    }
    reset_stream();
    return true;
}
void fmFlowMatchingGGUFModelLoader::build_cosine_t_span(int n_timesteps, std::vector<float> & t_span_out) {
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    t_span_out.resize((size_t) steps + 1);
    constexpr float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= steps; ++i) {
        const float u          = (float) i / (float) steps;
        t_span_out[(size_t) i] = 1.0f - std::cos(u * 0.5f * kPi);
    }
}
void fmFlowMatchingGGUFModelLoader::fill_noise_ctb(std::vector<float> & noise_ctb,
                                                   int64_t              C,
                                                   int64_t              T,
                                                   int64_t              B,
                                                   float                temperature,
                                                   int64_t              offset_ct) {
    noise_ctb.resize((size_t) C * (size_t) T * (size_t) B);
    const int64_t total = C * T * B;
    // 🔧 使用真随机数替代周期性伪噪声，避免音频伪影
    static std::mt19937 gen(42);  // 固定种子保证可复现
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < total; ++i) {
        noise_ctb[(size_t) i] = temperature * dist(gen);
    }
}
void fmFlowMatchingGGUFModelLoader::fill_timestep_1d(std::vector<float> & t_host, int64_t B_total, float t_value) {
    t_host.resize((size_t) B_total);
    for (int64_t i = 0; i < B_total; ++i) {
        t_host[(size_t) i] = t_value;
    }
}
void fmFlowMatchingGGUFModelLoader::bct_to_ctb(const float *        bct,
                                               int64_t              B,
                                               int64_t              C,
                                               int64_t              T,
                                               std::vector<float> & ctb_out) {
    ctb_out.resize((size_t) B * (size_t) C * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx_bct = (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T + (size_t) t;
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                ctb_out[idx_ctb]     = bct[idx_bct];
            }
        }
    }
}
void fmFlowMatchingGGUFModelLoader::bc_to_cb(const float * bc, int64_t B, int64_t C, std::vector<float> & cb_out) {
    cb_out.resize((size_t) B * (size_t) C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            const size_t idx_bc = (size_t) b * (size_t) C + (size_t) c;
            const size_t idx_cb = (size_t) c + (size_t) C * (size_t) b;
            cb_out[idx_cb]      = bc[idx_bc];
        }
    }
}
void fmFlowMatchingGGUFModelLoader::ctb_to_bct(const std::vector<float> & ctb,
                                               int64_t                    C,
                                               int64_t                    T,
                                               int64_t                    B,
                                               std::vector<float> &       bct_out) {
    bct_out.resize((size_t) B * (size_t) C * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                const size_t idx_bct = (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T + (size_t) t;
                bct_out[idx_bct]     = ctb[idx_ctb];
            }
        }
    }
}
bool fmFlowMatchingGGUFModelLoader::read_tensor_3d_ctb_f32(ggml_backend_t       backend,
                                                           ggml_tensor *        t,
                                                           std::vector<float> & out_ctb) {
    if (!backend || !t) {
        return false;
    }
    const int64_t ne0    = t->ne[0];
    const int64_t ne1    = t->ne[1];
    const int64_t ne2    = t->ne[2];
    const size_t  nb0    = t->nb[0];
    const size_t  nb1    = t->nb[1];
    const size_t  nb2    = t->nb[2];
    const size_t  nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    out_ctb.resize((size_t) ne0 * (size_t) ne1 * (size_t) ne2);
    for (int64_t b = 0; b < ne2; ++b) {
        for (int64_t tt = 0; tt < ne1; ++tt) {
            for (int64_t c = 0; c < ne0; ++c) {
                const size_t  off = (size_t) c * nb0 + (size_t) tt * nb1 + (size_t) b * nb2;
                const float * p   = reinterpret_cast<const float *>(raw.data() + off);
                out_ctb[(size_t) c + (size_t) ne0 * ((size_t) tt + (size_t) ne1 * (size_t) b)] = *p;
            }
        }
    }
    return true;
}
bool fmFlowMatchingGGUFModelLoader::read_tensor_4d_corder_f32(ggml_backend_t       backend,
                                                              ggml_tensor *        t4,
                                                              std::vector<float> & out_corder) {
    if (!backend || !t4) {
        return false;
    }
    const int64_t ne0    = t4->ne[0];
    const int64_t ne1    = t4->ne[1];
    const int64_t ne2    = t4->ne[2];
    const int64_t ne3    = t4->ne[3];
    const size_t  nb0    = t4->nb[0];
    const size_t  nb1    = t4->nb[1];
    const size_t  nb2    = t4->nb[2];
    const size_t  nb3    = t4->nb[3];
    const size_t  nbytes = ggml_nbytes(t4);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t4, raw.data(), 0, nbytes);
    out_corder.resize((size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3);
    size_t idx = 0;
    for (int64_t i0 = 0; i0 < ne0; ++i0) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i3 = 0; i3 < ne3; ++i3) {
                    const size_t  off = (size_t) i0 * nb0 + (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3;
                    const float * p   = reinterpret_cast<const float *>(raw.data() + off);
                    out_corder[idx++] = *p;
                }
            }
        }
    }
    return true;
}
bool fmFlowMatchingGGUFModelLoader::forward(const float *        mu_bct,
                                            const float *        spks_bc,
                                            const float *        cond_bct,
                                            int64_t              B,
                                            int64_t              C,
                                            int64_t              T,
                                            int                  n_timesteps,
                                            float                temperature,
                                            std::vector<float> & y_bct_out) const {
    if (!backend_ || !cfm_) {
        return false;
    }
    if (!mu_bct || B <= 0 || C <= 0 || T <= 0) {
        return false;
    }
    const int64_t C_out = out_channels_;
    if (C != C_out) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader.forward: expected C=%lld, got %lld\n", (long long) C_out,
                     (long long) C);
        return false;
    }
    const size_t max_nodes = std::max<size_t>(32768, (size_t) std::max(n_timesteps, 1) * 4096ull);
    ggml_init_params params{};
    params.mem_size       = omni_t2w_ctx_mem_size(max_nodes, 1, max_nodes);
    params.mem_buffer     = nullptr;
    params.no_alloc       = true;
    ggml_context * ctx    = ggml_init(params);
    if (!ctx) {
        return false;
    }
    const bool use_device_reorder = fm_loader_backend_is_device(backend_);
    ggml_tensor * mu_upload_bct   = nullptr;
    ggml_tensor * cond_upload_bct = nullptr;
    ggml_tensor * mu_t            = nullptr;
    ggml_tensor * cond_t          = nullptr;
    mu_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, C, B);
    mu_t          = ggml_cont(ctx, ggml_permute(ctx, mu_upload_bct, 1, 0, 2, 3));
    if (cond_bct) {
        cond_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, C, B);
        cond_t          = ggml_cont(ctx, ggml_permute(ctx, cond_upload_bct, 1, 0, 2, 3));
    }
    ggml_tensor * spks_t = spks_bc ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, B) : nullptr;
    ggml_tensor * y = cfm_->build_forward_graph(ctx, mu_t, nullptr, spks_t, cond_t, n_timesteps, temperature);
    if (!y) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * y_bct = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(gf, y_bct);
    if (!galloc_) {
        ggml_free(ctx);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, mu_upload_bct, mu_bct,
                                     (size_t) B * (size_t) C * (size_t) T * sizeof(float));
    if (cond_upload_bct) {
        backend_tensor_set(backend_, cond_upload_bct, cond_bct,
                                         (size_t) B * (size_t) C * (size_t) T * sizeof(float));
    }
    if (spks_t) {
        backend_tensor_set(backend_, spks_t, spks_bc, (size_t) B * (size_t) C * sizeof(float));
    }
    {
        if (ggml_tensor * t_noise = ggml_get_tensor(ctx, "fm_cfm_noise_forward")) {
            std::vector<float> noise_ctb;
            fill_noise_ctb(noise_ctb, t_noise->ne[0], t_noise->ne[1], t_noise->ne[2], temperature, 0);
            backend_tensor_set(backend_, t_noise, noise_ctb.data(), noise_ctb.size() * sizeof(float));
        }
        std::vector<float> t_span;
        build_cosine_t_span(n_timesteps, t_span);
        const int64_t B_total = 2 * B;
        for (int step = 0; step < n_timesteps; ++step) {
            char name_buf[64];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_forward_step%d", step);
            if (ggml_tensor * tt = ggml_get_tensor(ctx, name_buf)) {
                std::vector<float> t_host;
                fill_timestep_1d(t_host, B_total, t_span[(size_t) step]);
                backend_tensor_set(backend_, tt, t_host.data(), t_host.size() * sizeof(float));
            }
        }
    }
    const ggml_status st      = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (use_device_reorder) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(y_bct);
        y_bct_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(y_bct, y_bct_out.data(), 0, nbytes);
    }
    ggml_free(ctx);
    return true;
}
bool fmFlowMatchingGGUFModelLoader::forward_chunk(const float *        mu_bct,
                                                  const float *        spks_bc,
                                                  const float *        cond_bct,
                                                  int64_t              B,
                                                  int64_t              C,
                                                  int64_t              T_chunk,
                                                  int                  n_timesteps,
                                                  float                temperature,
                                                  fmCFMCacheHost *     cache_in_out,
                                                  std::vector<float> & y_bct_out) {
    if (!backend_ || !cfm_) {
        return false;
    }
    if (!mu_bct || B <= 0 || C <= 0 || T_chunk <= 0) {
        return false;
    }
    const int64_t C_out = out_channels_;
    if (C != C_out) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader.forward_chunk: expected C=%lld, got %lld\n",
                     (long long) C_out, (long long) C);
        return false;
    }
    const int call_id = chunk_call_id_;
    chunk_call_id_++;
    const size_t max_nodes = std::max<size_t>(32768, (size_t) std::max(n_timesteps, 1) * 4096ull);
    ggml_init_params params{};
    params.mem_size       = omni_t2w_ctx_mem_size(max_nodes, 1, max_nodes);
    params.mem_buffer     = nullptr;
    params.no_alloc       = true;
    ggml_context * ctx    = ggml_init(params);
    if (!ctx) {
        return false;
    }
    const bool use_device_reorder = fm_loader_backend_is_device(backend_);
    ggml_tensor * mu_upload_bct   = nullptr;
    ggml_tensor * cond_upload_bct = nullptr;
    ggml_tensor * mu_t            = nullptr;
    ggml_tensor * cond_t          = nullptr;
    mu_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_chunk, C, B);
    mu_t          = ggml_cont(ctx, ggml_permute(ctx, mu_upload_bct, 1, 0, 2, 3));
    if (cond_bct) {
        cond_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_chunk, C, B);
        cond_t          = ggml_cont(ctx, ggml_permute(ctx, cond_upload_bct, 1, 0, 2, 3));
    }
    ggml_tensor * spks_t = spks_bc ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, B) : nullptr;
    fmCFMCache cache_in;
    cache_in.clear();
    ggml_tensor * cnn_in_t     = nullptr;
    ggml_tensor * att_in_t     = nullptr;
    ggml_tensor * cnn_upload_c = nullptr;
    ggml_tensor * att_upload_c = nullptr;
    int64_t    last_att_len = 0;
    if (cache_in_out && cache_in_out->has_cache()) {
        if (cache_in_out->n_time != n_timesteps) {
            LOG_ERROR( "forward_chunk: cache n_time mismatch (cache=%d, req=%d)\n", cache_in_out->n_time,
                         n_timesteps);
            ggml_free(ctx);
            return false;
        }
        cnn_upload_c       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cache_in_out->cnn_ne[3], cache_in_out->cnn_ne[2],
                                                cache_in_out->cnn_ne[1], cache_in_out->cnn_ne[0]);
        att_upload_c       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cache_in_out->att_ne[3], cache_in_out->att_ne[2],
                                                cache_in_out->att_ne[1], cache_in_out->att_ne[0]);
        cnn_in_t           = ggml_cont(ctx, ggml_permute(ctx, cnn_upload_c, 3, 2, 1, 0));
        att_in_t           = ggml_cont(ctx, ggml_permute(ctx, att_upload_c, 3, 2, 1, 0));
        cache_in.cnn_cache = cnn_in_t;
        cache_in.att_cache = att_in_t;
        cache_in.n_time    = cache_in_out->n_time;
        cache_in.depth     = cache_in_out->depth;
        cache_in.num_heads = cache_in_out->num_heads;
        cache_in.head_dim  = cache_in_out->head_dim;
        last_att_len       = cache_in_out->att_t_cache();
    }
    fmCFMCache cache_out;
    cache_out.clear();
    ggml_tensor * y = cfm_->build_forward_chunk_graph(ctx, mu_t, spks_t, cond_t, n_timesteps, temperature,
                                                      (cnn_in_t && att_in_t) ? &cache_in : nullptr, &cache_out);
    if (!y || !cache_out.cnn_cache || !cache_out.att_cache) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * y_bct     = nullptr;
    ggml_tensor * cnn_out_c = nullptr;
    ggml_tensor * att_out_c = nullptr;
    y_bct     = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));
    cnn_out_c = ggml_cont(ctx, ggml_permute(ctx, cache_out.cnn_cache, 3, 2, 1, 0));
    att_out_c = ggml_cont(ctx, ggml_permute(ctx, cache_out.att_cache, 3, 2, 1, 0));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(gf, y_bct);
    ggml_build_forward_expand(gf, cnn_out_c);
    ggml_build_forward_expand(gf, att_out_c);
    if (!galloc_) {
        ggml_free(ctx);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, mu_upload_bct, mu_bct,
                                     (size_t) B * (size_t) C * (size_t) T_chunk * sizeof(float));
    if (cond_upload_bct) {
        backend_tensor_set(backend_, cond_upload_bct, cond_bct,
                                         (size_t) B * (size_t) C * (size_t) T_chunk * sizeof(float));
    }
    if (spks_t) {
        backend_tensor_set(backend_, spks_t, spks_bc, (size_t) B * (size_t) C * sizeof(float));
    }
    if (cnn_in_t && att_in_t && cache_in_out) {
        backend_tensor_set(backend_, cnn_upload_c, cache_in_out->cnn.data(),
                                         cache_in_out->cnn.size() * sizeof(float));
        backend_tensor_set(backend_, att_upload_c, cache_in_out->att.data(),
                                         cache_in_out->att.size() * sizeof(float));
    }
    {
        const int64_t offset_ct = last_att_len * C * B;
        char          noise_name[64];
        std::snprintf(noise_name, sizeof(noise_name), "fm_cfm_noise_chunk%d", call_id);
        if (ggml_tensor * t_noise = ggml_get_tensor(ctx, noise_name)) {
            std::vector<float> noise_ctb;
            fill_noise_ctb(noise_ctb, t_noise->ne[0], t_noise->ne[1], t_noise->ne[2], temperature, offset_ct);
            backend_tensor_set(backend_, t_noise, noise_ctb.data(), noise_ctb.size() * sizeof(float));
        }
        std::vector<float> t_span;
        build_cosine_t_span(n_timesteps, t_span);
        const int64_t B_total = 2 * B;
        for (int step = 0; step < n_timesteps; ++step) {
            char name_buf[80];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_chunk%d_step%d", call_id, step);
            if (ggml_tensor * tt = ggml_get_tensor(ctx, name_buf)) {
                std::vector<float> t_host;
                fill_timestep_1d(t_host, B_total, t_span[(size_t) step]);
                backend_tensor_set(backend_, tt, t_host.data(), t_host.size() * sizeof(float));
            }
        }
    }
    const ggml_status st      = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (use_device_reorder) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(y_bct);
        y_bct_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(y_bct, y_bct_out.data(), 0, nbytes);
    }
    if (cache_in_out) {
        cache_in_out->n_time    = n_timesteps;
        cache_in_out->depth     = depth_;
        cache_in_out->num_heads = num_heads_;
        cache_in_out->head_dim  = head_dim_;
        cache_in_out->cnn_ne = { cache_out.cnn_cache->ne[0], cache_out.cnn_cache->ne[1], cache_out.cnn_cache->ne[2],
                                 cache_out.cnn_cache->ne[3] };
        cache_in_out->att_ne = { cache_out.att_cache->ne[0], cache_out.att_cache->ne[1], cache_out.att_cache->ne[2],
                                 cache_out.att_cache->ne[3] };
        const size_t cnn_bytes     = ggml_nbytes(cnn_out_c);
        cache_in_out->cnn.resize(cnn_bytes / sizeof(float));
        ggml_backend_tensor_get(cnn_out_c, cache_in_out->cnn.data(), 0, cnn_bytes);
        const size_t att_bytes     = ggml_nbytes(att_out_c);
        cache_in_out->att.resize(att_bytes / sizeof(float));
        ggml_backend_tensor_get(att_out_c, cache_in_out->att.data(), 0, att_bytes);
    }
    ggml_free(ctx);
    return true;
}
}  // namespace flow_matching
}  // namespace omni
// 这一层主要做接口封装
// 保持实现细节集中在 common
namespace omni {
namespace flow_matching {
// 构建调制算子计算
ggml_tensor * fmModulateUtils::build_modulate(ggml_context * ctx,
                                              ggml_tensor *  x,
                                              ggml_tensor *  shift,
                                              ggml_tensor *  scale) {
    return build_modulate(ctx, x, shift, scale);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 初始化 timestep embedder 的尺寸参数
fmTimestepEmbedder::fmTimestepEmbedder(int hidden_size, int frequency_embedding_size) :
    hidden_size_(hidden_size),
    frequency_embedding_size_(frequency_embedding_size) {}
// 绑定 timestep embedder 的参数
void fmTimestepEmbedder::set_parameters(ggml_tensor * mlp1_weight,
                                        ggml_tensor * mlp1_bias,
                                        ggml_tensor * mlp2_weight,
                                        ggml_tensor * mlp2_bias) {
    mlp1_weight_ = mlp1_weight;
    mlp1_bias_   = mlp1_bias;
    mlp2_weight_ = mlp2_weight;
    mlp2_bias_   = mlp2_bias;
}
// 构建时间步嵌入计算图
ggml_tensor * fmTimestepEmbedder::build_forward_graph(ggml_context * ctx, ggml_tensor * t) const {
    if (ctx == nullptr || t == nullptr) {
        return nullptr;
    }
    const int     max_period = 10000;
    ggml_tensor * t_scaled   = ggml_scale(ctx, t, scale_);
    ggml_tensor * emb        = ggml_timestep_embedding(ctx, t_scaled, frequency_embedding_size_, max_period);
    ggml_tensor * h = build_linear(ctx, emb, mlp1_weight_, mlp1_bias_);
    h               = ggml_silu(ctx, h);
    ggml_tensor * out = build_linear(ctx, h, mlp2_weight_, mlp2_bias_);
    return out;
}
}  // namespace flow_matching
}  // namespace omni
// 这一层主要做接口封装
namespace omni {
namespace flow_matching {
// 初始化转置模块的维度参数
fmTransposeModule::fmTransposeModule(int dim0, int dim1) : dim0_(dim0), dim1_(dim1) {}
// 构建转置计算图
ggml_tensor * fmTransposeModule::build_forward_graph(ggml_context * ctx, ggml_tensor * x) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    if (dim0_ < 0 || dim0_ >= GGML_MAX_DIMS || dim1_ < 0 || dim1_ >= GGML_MAX_DIMS || dim0_ == dim1_) {
        return x;
    }
    int perm[GGML_MAX_DIMS] = { 0, 1, 2, 3 };
    std::swap(perm[dim0_], perm[dim1_]);
    return ggml_permute(ctx, x, perm[0], perm[1], perm[2], perm[3]);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
ueBaseSubsampling::ueBaseSubsampling() {
    right_context    = 0;
    subsampling_rate = 1;
}
// 生成位置编码
ggml_tensor * ueBaseSubsampling::position_encoding(ggml_context * ctx, int32_t offset, int32_t size) const {
    if (!ctx || !pos_enc_) {
        return nullptr;
    }
    return pos_enc_->position_encoding(ctx, offset, size);
}
// 生成位置编码
ggml_tensor * ueBaseSubsampling::position_encoding(ggml_context * ctx, std::nullptr_t, int32_t size) const {
    return position_encoding(ctx, 0, size);
}
ggml_tensor * ueBaseSubsampling::position_encoding(ggml_context * ctx, ggml_tensor *, int32_t size) const {
    return position_encoding(ctx, 0, size);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// 常用算子封装
namespace omni {
namespace upsample_encoder_v2 {
// 构建线性层计算
ggml_tensor * ue_build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    if (!ctx || !x || !w) {
        return nullptr;
    }
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}
// 构建 layer norm 计算
ggml_tensor * ue_build_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    if (!ctx || !x) {
        return nullptr;
    }
    ggml_tensor * y = ggml_norm(ctx, x, eps);
    if (w) {
        y = ggml_mul(ctx, y, w);
    }
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// conformer 编码层实现
namespace omni {
namespace upsample_encoder_v2 {
ueConformerEncoderLayer::ueConformerEncoderLayer(int32_t                                            size,
                                                 std::shared_ptr<ueRelPositionMultiHeadedAttention> self_attn,
                                                 std::shared_ptr<uePositionwiseFeedForward>         feed_forward,
                                                 float                                              dropout_rate,
                                                 bool                                               normalize_before) :
    size_(size),
    dropout_rate_(dropout_rate),
    normalize_before_(normalize_before),
    self_attn_(std::move(self_attn)),
    feed_forward_(std::move(feed_forward)) {}
// 绑定归一化参数
void ueConformerEncoderLayer::set_parameters(ggml_tensor * norm_ff_weight,
                                             ggml_tensor * norm_ff_bias,
                                             ggml_tensor * norm_mha_weight,
                                             ggml_tensor * norm_mha_bias) {
    norm_ff_weight_  = norm_ff_weight;
    norm_ff_bias_    = norm_ff_bias;
    norm_mha_weight_ = norm_mha_weight;
    norm_mha_bias_   = norm_mha_bias;
}
// 构建编码层前向计算图
ggml_tensor * ueConformerEncoderLayer::build_forward_graph(ggml_context * ctx,
                                                           ggml_tensor *  x_ctb,
                                                           ggml_tensor *  mask,
                                                           ggml_tensor *  pos_emb,
                                                           ggml_tensor *  mask_pad,
                                                           ggml_tensor *  att_cache,
                                                           ggml_tensor *  cnn_cache,
                                                           ggml_tensor ** new_att_cache_out,
                                                           ggml_tensor ** new_cnn_cache_out) const {
    (void) dropout_rate_;
    (void) mask_pad;
    (void) cnn_cache;
    if (new_att_cache_out) {
        *new_att_cache_out = nullptr;
    }
    if (new_cnn_cache_out) {
        *new_cnn_cache_out = nullptr;
    }
    if (!ctx || !x_ctb || !self_attn_ || !feed_forward_) {
        return nullptr;
    }
    ggml_tensor * x = x_ctb;
    ggml_tensor * x_mha_in = x;
    if (normalize_before_) {
        x_mha_in = ue_build_layer_norm(ctx, x, norm_mha_weight_, norm_mha_bias_, 1e-12f);
    }
    ggml_tensor * att_out_cache = nullptr;
    ggml_tensor * x_att =
        self_attn_->build_forward_graph(ctx, x_mha_in, x_mha_in, x_mha_in, mask, pos_emb, att_cache, &att_out_cache);
    if (x_att) {
        x = ggml_add(ctx, x, x_att);
    }
    if (!normalize_before_) {
        x = ue_build_layer_norm(ctx, x, norm_mha_weight_, norm_mha_bias_, 1e-12f);
    }
    ggml_tensor * x_ff_in = x;
    if (normalize_before_) {
        x_ff_in = ue_build_layer_norm(ctx, x, norm_ff_weight_, norm_ff_bias_, 1e-12f);
    }
    ggml_tensor * x_ff = feed_forward_->build_forward_graph(ctx, x_ff_in);
    if (x_ff) {
        x = ggml_add(ctx, x, x_ff);
    }
    if (!normalize_before_) {
        x = ue_build_layer_norm(ctx, x, norm_ff_weight_, norm_ff_bias_, 1e-12f);
    }
    if (new_att_cache_out) {
        *new_att_cache_out = att_out_cache;
    }
    if (new_cnn_cache_out) {
        *new_cnn_cache_out = ggml_new_tensor_3d(ctx, x_ctb->type, 0, 0, 0);
    }
    return x;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
ueEspnetRelPositionalEncoding::ueEspnetRelPositionalEncoding(int32_t d_model, float dropout_rate, int32_t max_len) :
    d_model_(d_model),
    dropout_rate_(dropout_rate),
    max_len_(max_len) {}
// 扩展位置编码缓存
void ueEspnetRelPositionalEncoding::extend_pe(ggml_tensor * x) {
    if (!x) {
        return;
    }
    extend_pe((int32_t) x->ne[1]);
}
void ueEspnetRelPositionalEncoding::extend_pe(int32_t size) {
    if (size <= 0) {
        return;
    }
    const int32_t need = std::max(size, max_len_);
    if (max_len_ >= need && !pe_1td_.empty()) {
        return;
    }
    max_len_        = need;
    const int64_t L = 2LL * max_len_ - 1;
    pe_1td_.assign((size_t) (L * d_model_), 0.0f);
    const float   log_10000 = std::log(10000.0f);
    const int32_t half      = (d_model_ + 1) / 2;
    std::vector<float> div_term((size_t) half, 0.0f);
    for (int32_t k = 0; k < half; ++k) {
        const int32_t dim    = 2 * k;
        div_term[(size_t) k] = std::exp(-(log_10000 / (float) d_model_) * (float) dim);
    }
    for (int64_t t_out = 0; t_out < L; ++t_out) {
        int32_t pos = 0;
        bool    neg = false;
        if (t_out < max_len_) {
            pos = (int32_t) (max_len_ - 1 - t_out);
            neg = false;
        } else {
            pos = (int32_t) (t_out - max_len_ + 1);
            neg = true;
        }
        for (int32_t k = 0; k < half; ++k) {
            const float   angle = (float) pos * div_term[(size_t) k];
            const int32_t d0    = 2 * k;
            const int32_t d1    = d0 + 1;
            const float   s     = std::sin(angle);
            const float   c     = std::cos(angle);
            pe_1td_[(size_t) d0 + (size_t) d_model_ * (size_t) t_out] = neg ? -s : s;
            if (d1 < d_model_) {
                pe_1td_[(size_t) d1 + (size_t) d_model_ * (size_t) t_out] = c;
            }
        }
    }
}
// 生成位置编码
ggml_tensor * ueEspnetRelPositionalEncoding::position_encoding(ggml_context * ctx, int32_t offset, int32_t size) const {
    (void) offset;
    return build_position_encoding_placeholder(ctx, size, "ue_pos_emb");
}
// 生成位置编码
ggml_tensor * ueEspnetRelPositionalEncoding::position_encoding(ggml_context * ctx, std::nullptr_t, int32_t size) const {
    return position_encoding(ctx, 0, size);
    // 生成位置编码
}
ggml_tensor * ueEspnetRelPositionalEncoding::position_encoding(ggml_context * ctx, ggml_tensor *, int32_t size) const {
    return position_encoding(ctx, 0, size);
}
// 生成位置编码数据
void ueEspnetRelPositionalEncoding::position_encoding_host(int32_t size, std::vector<float> & out_1td) const {
    out_1td.clear();
    if (size <= 0) {
        return;
    }
    const_cast<ueEspnetRelPositionalEncoding *>(this)->extend_pe(size);
    const int64_t L      = 2LL * max_len_ - 1;
    const int64_t center = L / 2;
    const int64_t start  = center - size + 1;
    const int64_t end    = center + size;
    const int64_t len    = end - start;
    out_1td.resize((size_t) (len * d_model_), 0.0f);
    for (int64_t t = 0; t < len; ++t) {
        const int64_t src_t = start + t;
        const float * src   = pe_1td_.data() + (size_t) d_model_ * (size_t) src_t;
        float *       dst   = out_1td.data() + (size_t) d_model_ * (size_t) t;
        std::copy(src, src + d_model_, dst);
    }
}
ggml_tensor * ueEspnetRelPositionalEncoding::build_position_encoding_placeholder(ggml_context * ctx,
                                                                                 int32_t        size,
                                                                                 const char *   name) const {
    if (!ctx || size <= 0) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_model_, 2LL * size - 1, 1);
    if (name) {
        ggml_set_name(t, name);
    }
    ggml_set_input(t);
    return t;
}
ggml_tensor * ueEspnetRelPositionalEncoding::build_forward_graph(ggml_context * ctx,
                                                                 ggml_tensor *  x_ctb,
                                                                 int32_t        offset,
                                                                 ggml_tensor ** pos_emb_placeholder_out) const {
    (void) dropout_rate_;
    (void) offset;
    if (!ctx || !x_ctb) {
        if (pos_emb_placeholder_out) {
            *pos_emb_placeholder_out = nullptr;
        }
        return nullptr;
    }
    const int64_t T   = x_ctb->ne[1];
    ggml_tensor * pos = build_position_encoding_placeholder(ctx, (int32_t) T, "ue_pos_emb");
    if (pos_emb_placeholder_out) {
        *pos_emb_placeholder_out = pos;
    }
    const float   scale    = std::sqrt((float) d_model_);
    ggml_tensor * x_scaled = ggml_scale(ctx, x_ctb, scale);
    return x_scaled;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
// 生成 pad mask
// 生成 pad mask
ggml_tensor * ueMaskUtils::make_pad_mask(ggml_context * ctx, ggml_tensor * lengths_b, int64_t max_len) {
    const int64_t B = lengths_b->ne[0];
    ggml_tensor * seq_range_t = ggml_arange(ctx, 0.0f, (float) max_len, 1.0f);
    ggml_tensor * seq_range_tb = ggml_repeat_4d(ctx, seq_range_t, max_len, B, 1, 1);
    ggml_tensor * lengths_f32_b =
        (lengths_b->type == GGML_TYPE_F32) ? lengths_b : ggml_cast(ctx, lengths_b, GGML_TYPE_F32);
    ggml_tensor * lengths_1b = ggml_reshape_2d(ctx, lengths_f32_b, 1, B);
    ggml_tensor * lengths_tb = ggml_repeat_4d(ctx, lengths_1b, max_len, B, 1, 1);
    ggml_tensor * len_minus_i_tb = ggml_sub(ctx, lengths_tb, seq_range_tb);
    ggml_tensor * valid_f32_tb   = ggml_step(ctx, len_minus_i_tb);
    ggml_tensor * one_f32    = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * neg_valid  = ggml_neg(ctx, valid_f32_tb);
    ggml_tensor * one_rep    = ggml_repeat(ctx, one_f32, neg_valid);
    ggml_tensor * pad_f32_tb = ggml_add(ctx, neg_valid, one_rep);
    ggml_tensor * mask_i32_tb = ggml_cast(ctx, pad_f32_tb, GGML_TYPE_I32);
    return ggml_reshape_2d(ctx, mask_i32_tb, max_len, B);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 判断 backend 是否在设备侧
bool ue_loader_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
void backend_tensor_set(ggml_backend_t backend,
                                      ggml_tensor *  tensor,
                                      const void *   data,
                                      size_t         size_bytes) {
    if (!backend || !tensor || !data || size_bytes == 0) {
        return;
    }
    if (ue_loader_backend_is_device(backend)) {
        ggml_backend_tensor_set_async(backend, tensor, data, 0, size_bytes);
    } else {
        ggml_backend_tensor_set(tensor, data, 0, size_bytes);
    }
}
// 绑定 gguf 权重
void ue_loader_bind_all_weights(const ueUpsampleEncoderModelLoaderGGUF & loader, ueUpsampleConformerEncoderV2 & m) {
    {
        std::shared_ptr<ueLinearNoSubsampling> e = m.embed();
        e->set_parameters(loader.get_tensor("embed.out.0.weight"), loader.get_tensor("embed.out.0.bias"),
                          loader.get_tensor("embed.out.1.weight"), loader.get_tensor("embed.out.1.bias"));
    }
    {
        std::shared_ptr<uePreLookaheadLayer> pl = m.pre_lookahead_layer();
        pl->set_parameters(
            loader.get_tensor("pre_lookahead_layer.conv1.weight"), loader.get_tensor("pre_lookahead_layer.conv1.bias"),
            loader.get_tensor("pre_lookahead_layer.conv2.weight"), loader.get_tensor("pre_lookahead_layer.conv2.bias"));
    }
    {
        auto & layers = m.encoders();
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> &         layer = layers[(size_t) i];
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att   = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn   = layer->feed_forward();
            layer->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    {
        std::shared_ptr<ueUpsample1D> up = m.up_layer();
        up->set_parameters(loader.get_tensor("up_layer.conv.weight"), loader.get_tensor("up_layer.conv.bias"));
    }
    {
        std::shared_ptr<ueLinearNoSubsampling> ue = m.up_embed();
        ue->set_parameters(loader.get_tensor("up_embed.out.0.weight"), loader.get_tensor("up_embed.out.0.bias"),
                           loader.get_tensor("up_embed.out.1.weight"), loader.get_tensor("up_embed.out.1.bias"));
    }
    {
        auto & layers = m.up_encoders();
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> &         layer = layers[(size_t) i];
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att   = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn   = layer->feed_forward();
            layer->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    m.set_after_norm_parameters(loader.get_tensor("after_norm.weight"), loader.get_tensor("after_norm.bias"));
}
}  // namespace
ueUpsampleEncoderGGUFModelRunner::ueUpsampleEncoderGGUFModelRunner() = default;
ueUpsampleEncoderGGUFModelRunner::~ueUpsampleEncoderGGUFModelRunner() {
    reset();
}
// 重置并释放旧资源
void ueUpsampleEncoderGGUFModelRunner::reset() {
    weights_.reset();
    model_.reset();
    if (galloc_) {
        ggml_gallocr_free(galloc_);
        galloc_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    gguf_path_.clear();
    chunk_call_id_ = 0;
}
// 初始化后端
bool ueUpsampleEncoderGGUFModelRunner::init_backend(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_t2w_init_backend(device, /*allow_vulkan=*/true, backend_name_, "ueUpsampleEncoderGGUFModelRunner");
    if (!backend_) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: failed to init backend\n");
        return false;
    }
    return true;
}
// 绑定参数
void ueUpsampleEncoderGGUFModelRunner::set_num_threads(int n_threads) {
    num_threads_ = n_threads > 0 ? n_threads : 1;
}
// 重置流式状态
void ueUpsampleEncoderGGUFModelRunner::reset_stream() {
    chunk_call_id_ = 0;
}
// 绑定权重到模型结构
bool ueUpsampleEncoderGGUFModelRunner::bind_parameters() {
    if (!weights_ || !model_) {
        return false;
    }
    ue_loader_bind_all_weights(*weights_, *model_);
    return true;
}
// 从 gguf 加载权重
bool ueUpsampleEncoderGGUFModelRunner::load_from_gguf(const std::string & gguf_path, const std::string & device) {
    reset();
    gguf_path_ = gguf_path;
    if (!init_backend(device)) {
        return false;
    }
    weights_                        = std::make_unique<ueUpsampleEncoderModelLoaderGGUF>();
    if (!weights_->load_from_file(gguf_path, backend_)) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: gguf weight load failed: %s\n", gguf_path.c_str());
        reset();
        return false;
    }
    int32_t pre_lookahead_len = 3;
    if (ggml_tensor * pl_w = weights_->get_tensor("pre_lookahead_layer.conv1.weight")) {
        const int64_t K = pl_w->ne[0];
        if (K >= 1) {
            pre_lookahead_len = (int32_t) (K - 1);
        }
    }
    pre_lookahead_len_ = pre_lookahead_len;
    output_size_ = 512;
    up_stride_   = 2;
    model_ = std::make_shared<ueUpsampleConformerEncoderV2>(512, 512, pre_lookahead_len, 6, 4, 2, 2.0f, 8, true, 2048,
                                                            0.0f, 0.0f, 0.0f, true);
    if (!bind_parameters()) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: parameter binding failed\n");
        reset();
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    galloc_                         = ggml_gallocr_new(buft);
    if (!galloc_) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: failed to create ggml_gallocr\n");
        reset();
        return false;
    }
    reset_stream();
    return true;
}
bool ueUpsampleEncoderGGUFModelRunner::forward(const float *          xs_btc,
                                               const int32_t *        xs_lens_b,
                                               int64_t                B,
                                               int64_t                T,
                                               int64_t                C,
                                               std::vector<float> &   ys_btc_out,
                                               std::vector<uint8_t> * masks_out) const {
    ys_btc_out.clear();
    if (masks_out) {
        masks_out->clear();
    }
    if (!backend_ || !model_ || !galloc_) {
        return false;
    }
    if (!xs_btc || !xs_lens_b || B <= 0 || T <= 0 || C <= 0) {
        return false;
    }
    if (C != model_->output_size()) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner.forward: expected C=%d, got %lld\n",
                     model_->output_size(), (long long) C);
        return false;
    }
    const size_t max_nodes = 16384;
    ggml_init_params params{};
    params.mem_size    = omni_t2w_ctx_mem_size(max_nodes, 1, max_nodes);
    params.mem_buffer  = nullptr;
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * xs_ctb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, B);
    ggml_tensor * lens_b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    ueUpsampleConformerEncoderV2::ueForwardOut out = model_->forward(ctx, xs_ctb, lens_b);
    if (!out.ys_ctb) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * mask_tb = nullptr;
    if (masks_out && out.masks) {
        mask_tb = ggml_cont(ctx, out.masks);
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(gf, out.ys_ctb);
    if (mask_tb) {
        ggml_build_forward_expand(gf, mask_tb);
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, xs_ctb, xs_btc, (size_t) B * (size_t) T * (size_t) C * sizeof(float));
    backend_tensor_set(backend_, lens_b, xs_lens_b, (size_t) B * sizeof(int32_t));
    {
        if (std::shared_ptr<ueLinearNoSubsampling> e = model_->embed()) {
            if (std::shared_ptr<ueEspnetRelPositionalEncoding> pe = e->pos_enc()) {
                if (ggml_tensor * pos0 = ggml_get_tensor(ctx, "ue_uce_pos0")) {
                    const int32_t      size0 = (int32_t) ((pos0->ne[1] + 1) / 2);
                    std::vector<float> host;
                    pe->position_encoding_host(size0, host);
                    backend_tensor_set(backend_, pos0, host.data(), host.size() * sizeof(float));
                }
            }
        }
        if (std::shared_ptr<ueLinearNoSubsampling> ue = model_->up_embed()) {
            if (std::shared_ptr<ueEspnetRelPositionalEncoding> pe = ue->pos_enc()) {
                if (ggml_tensor * pos1 = ggml_get_tensor(ctx, "ue_uce_pos1")) {
                    const int32_t      size1 = (int32_t) ((pos1->ne[1] + 1) / 2);
                    std::vector<float> host;
                    pe->position_encoding_host(size1, host);
                    backend_tensor_set(backend_, pos1, host.data(), host.size() * sizeof(float));
                }
            }
        }
    }
    const ggml_status st = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (ue_loader_backend_is_device(backend_)) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(out.ys_ctb);
        ys_btc_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(out.ys_ctb, ys_btc_out.data(), 0, nbytes);
    }
    if (mask_tb && masks_out) {
        const int64_t      Tb = mask_tb->ne[0];
        const int64_t      Bb = mask_tb->ne[1];
        std::vector<float> mhost((size_t) Tb * (size_t) Bb);
        ggml_backend_tensor_get(mask_tb, mhost.data(), 0, mhost.size() * sizeof(float));
        masks_out->resize((size_t) B * (size_t) Tb);
        for (int64_t b = 0; b < Bb; ++b) {
            for (int64_t t = 0; t < Tb; ++t) {
                const float v                                       = mhost[(size_t) t + (size_t) Tb * (size_t) b];
                (*masks_out)[(size_t) b * (size_t) Tb + (size_t) t] = (uint8_t) (v > 0.5f ? 1 : 0);
            }
        }
    }
    ggml_free(ctx);
    return true;
}
bool ueUpsampleEncoderGGUFModelRunner::forward_chunk(const float *        xs_btc,
                                                     int64_t              B,
                                                     int64_t              dt,
                                                     int64_t              C,
                                                     bool                 last_chunk,
                                                     ueEncoderCacheHost * cache_in_out,
                                                     std::vector<float> & ys_btc_out) {
    ys_btc_out.clear();
    if (!backend_ || !model_ || !galloc_) {
        return false;
    }
    if (!xs_btc || B <= 0 || dt <= 0 || C <= 0) {
        return false;
    }
    if (C != model_->output_size()) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner.forward_chunk: expected C=%d, got %lld\n",
                     model_->output_size(), (long long) C);
        return false;
    }
    const int call_id = chunk_call_id_;
    chunk_call_id_++;
    (void) call_id;
    const size_t max_nodes = 16384;
    ggml_init_params params{};
    params.mem_size    = omni_t2w_ctx_mem_size(max_nodes, 1, max_nodes);
    params.mem_buffer  = nullptr;
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * xs_ctb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, dt, B);
    ggml_tensor * cnn_upload_tcb = nullptr;
    ggml_tensor * cnn_ctb        = nullptr;
    ggml_tensor * att            = nullptr;
    if (cache_in_out && cache_in_out->has_cnn_cache()) {
        if (cache_in_out->cnn_B != B || cache_in_out->cnn_C != C) {
            LOG_ERROR( "forward_chunk: cnn_cache shape mismatch\n");
            ggml_free(ctx);
            return false;
        }
        cnn_upload_tcb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cache_in_out->cnn_T, C, B);
        cnn_ctb        = ggml_cont(ctx, ggml_permute(ctx, cnn_upload_tcb, 1, 0, 2, 3));
    }
    if (cache_in_out && cache_in_out->has_att_cache()) {
        if (cache_in_out->att_B != B) {
            LOG_ERROR( "forward_chunk: att_cache shape mismatch (B)\n");
            ggml_free(ctx);
            return false;
        }
        const int64_t BL = cache_in_out->att_B * cache_in_out->att_L;
        att = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cache_in_out->att_E, cache_in_out->att_T, cache_in_out->att_H, BL);
    }
    ggml_tensor * new_cnn_ctb = nullptr;
    ggml_tensor * new_att     = nullptr;
    ggml_tensor * ys_ctb =
        model_->build_forward_chunk_graph(ctx, xs_ctb, last_chunk, cnn_ctb, att, &new_cnn_ctb, &new_att);
    if (!ys_ctb || !new_cnn_ctb || !new_att) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * new_cnn_tcb = ggml_cont(ctx, ggml_permute(ctx, new_cnn_ctb, 1, 0, 2, 3));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(gf, ys_ctb);
    ggml_build_forward_expand(gf, new_cnn_tcb);
    ggml_build_forward_expand(gf, new_att);
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, xs_ctb, xs_btc, (size_t) B * (size_t) dt * (size_t) C * sizeof(float));
    if (cnn_upload_tcb && cache_in_out) {
        backend_tensor_set(backend_, cnn_upload_tcb, cache_in_out->cnn_cache_bct.data(),
                                         cache_in_out->cnn_cache_bct.size() * sizeof(float));
    }
    if (att && cache_in_out) {
        backend_tensor_set(backend_, att, cache_in_out->att_cache_lbhte.data(),
                                         cache_in_out->att_cache_lbhte.size() * sizeof(float));
    }
    {
        std::shared_ptr<ueLinearNoSubsampling> e = model_->embed();
        if (e && e->pos_enc()) {
            std::shared_ptr<ueEspnetRelPositionalEncoding> pe = e->pos_enc();
            if (ggml_tensor * pos1 = ggml_get_tensor(ctx, "ue_uce_pos_stream1")) {
                const int32_t      size1 = (int32_t) ((pos1->ne[1] + 1) / 2);
                std::vector<float> host;
                pe->position_encoding_host(size1, host);
                backend_tensor_set(backend_, pos1, host.data(), host.size() * sizeof(float));
            }
            if (ggml_tensor * pos2 = ggml_get_tensor(ctx, "ue_uce_pos_stream2")) {
                const int32_t      size2 = (int32_t) ((pos2->ne[1] + 1) / 2);
                std::vector<float> host;
                pe->position_encoding_host(size2, host);
                backend_tensor_set(backend_, pos2, host.data(), host.size() * sizeof(float));
            }
        }
    }
    const ggml_status st = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (ue_loader_backend_is_device(backend_)) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(ys_ctb);
        ys_btc_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(ys_ctb, ys_btc_out.data(), 0, nbytes);
    }
    if (cache_in_out) {
        const size_t cnn_bytes = ggml_nbytes(new_cnn_tcb);
        cache_in_out->cnn_cache_bct.resize(cnn_bytes / sizeof(float));
        ggml_backend_tensor_get(new_cnn_tcb, cache_in_out->cnn_cache_bct.data(), 0, cnn_bytes);
        cache_in_out->cnn_B = B;
        cache_in_out->cnn_C = C;
        cache_in_out->cnn_T = new_cnn_tcb->ne[0];
        const size_t att_bytes = ggml_nbytes(new_att);
        cache_in_out->att_cache_lbhte.resize(att_bytes / sizeof(float));
        ggml_backend_tensor_get(new_att, cache_in_out->att_cache_lbhte.data(), 0, att_bytes);
        cache_in_out->att_E = new_att->ne[0];
        cache_in_out->att_T = new_att->ne[1];
        cache_in_out->att_H = new_att->ne[2];
        cache_in_out->att_B = B;
        cache_in_out->att_L = (new_att->ne[3] / B);
    }
    ggml_free(ctx);
    return true;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
ggml_tensor * ue_mha_reshape_heads_4d(ggml_context * ctx,
                               ggml_tensor *  x_ctb,
                               int            head_dim,
                               int            num_heads,
                               int64_t        T,
                               int64_t        B) {
    return ggml_reshape_4d(ctx, x_ctb, head_dim, num_heads, T, B);
}
ggml_tensor * ue_mha_flatten_heads_qk(ggml_context * ctx,
                               ggml_tensor *  heads_dhtb,
                               int            head_dim,
                               int64_t        T,
                               int64_t        B,
                               int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * permuted   = ggml_permute(ctx, heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, head_dim, T, (int64_t) num_heads * B);
}
ggml_tensor * ue_mha_flatten_heads_v(ggml_context * ctx,
                              ggml_tensor *  heads_dhtb,
                              int            head_dim,
                              int64_t        T,
                              int64_t        B,
                              int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * flat_qk    = ue_mha_flatten_heads_qk(ctx, heads_dhtb, head_dim, T, B, num_heads);
    ggml_tensor * permuted   = ggml_permute(ctx, flat_qk, 1, 0, 2, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, T, head_dim, (int64_t) num_heads * B);
}
ggml_tensor * ue_mha_merge_heads_to_channels(ggml_context * ctx,
                                      ggml_tensor *  heads_flat_dtbH,
                                      int            head_dim,
                                      int            num_heads,
                                      int64_t        T,
                                      int64_t        B) {
    if (!heads_flat_dtbH) {
        return nullptr;
    }
    ggml_tensor * view4d     = ggml_reshape_4d(ctx, heads_flat_dtbH, head_dim, T, num_heads, B);
    ggml_tensor * permuted   = ggml_permute(ctx, view4d, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, (int64_t) head_dim * num_heads, T, B);
}
// 从张量中切片
ggml_tensor * ue_mha_slice_att_cache(ggml_context * ctx, ggml_tensor * cache, int head_dim, bool value_slice) {
    if (!cache) {
        return nullptr;
    }
    const int64_t t_cache   = cache->ne[1];
    const int64_t num_heads = cache->ne[2];
    const int64_t B         = cache->ne[3];
    const size_t offset = value_slice ? (size_t) head_dim * cache->nb[0] : 0;
    return ggml_view_4d(ctx, cache, head_dim, t_cache, num_heads, B, cache->nb[1], cache->nb[2], cache->nb[3], offset);
}
// 调整张量维度顺序
ggml_tensor * ue_mha_permute_cache_to_heads(ggml_context * ctx, ggml_tensor * cache_slice_dthb) {
    if (!cache_slice_dthb) {
        return nullptr;
    }
    return ggml_permute(ctx, cache_slice_dthb, 0, 2, 1, 3);
}
// 拼接 k v 缓存
ggml_tensor * ue_mha_build_new_att_cache(ggml_context * ctx, ggml_tensor * k_heads_dhtb, ggml_tensor * v_heads_dhtb) {
    if (!k_heads_dhtb || !v_heads_dhtb) {
        return nullptr;
    }
    // 1.C: 同 fm_attn_build_new_att_cache，去掉 3 次冗余 ggml_cont。
    ggml_tensor * k_perm = ggml_permute(ctx, k_heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_heads_dhtb, 0, 2, 1, 3);
    return ggml_concat(ctx, k_perm, v_perm, 0);
}
//
ggml_tensor * ue_mha_mul_mat_checked(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * label) {
    const bool ok = (a && b) && (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) && (b->ne[3] % a->ne[3] == 0);
    if (!ok) {
        LOG_ERROR(
                     "[ueMultiHeadedAttention] mul_mat mismatch (%s): "
                     "a.ne=(%lld,%lld,%lld,%lld) b.ne=(%lld,%lld,%lld,%lld)\n",
                     label, (a ? a->ne[0] : -1LL), (a ? a->ne[1] : -1LL), (a ? a->ne[2] : -1LL), (a ? a->ne[3] : -1LL),
                     (b ? b->ne[0] : -1LL), (b ? b->ne[1] : -1LL), (b ? b->ne[2] : -1LL), (b ? b->ne[3] : -1LL));
    }
    return ggml_mul_mat(ctx, a, b);
}
ggml_tensor * ue_mha_prepare_valid_mask_bh(ggml_context * ctx,
                                    ggml_tensor *  mask_valid,
                                    int64_t        T_k,
                                    int64_t        T_q,
                                    int64_t        B,
                                    int            num_heads) {
    if (!mask_valid) {
        return nullptr;
    }
    if (mask_valid->ne[0] == 0 || mask_valid->ne[1] == 0 || mask_valid->ne[2] == 0) {
        return nullptr;
    }
    ggml_tensor * m_f32 = (mask_valid->type == GGML_TYPE_F32) ? mask_valid : ggml_cast(ctx, mask_valid, GGML_TYPE_F32);
    ggml_tensor * m_tqb = nullptr;
    const bool    is_2d = (m_f32->ne[2] == 1 && m_f32->ne[3] == 1);
    const bool    is_3d = (m_f32->ne[3] == 1 && m_f32->ne[2] == B);
    if (is_2d) {
        ggml_tensor * m2 = m_f32;
        if (m2->ne[0] != T_k) {
            m2 = ggml_view_2d(ctx, m2, T_k, B, m2->nb[1], 0);
        }
        ggml_tensor * m_t1b = ggml_reshape_3d(ctx, m2, T_k, 1, B);
        ggml_tensor * tmpl  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_k, T_q, B);
        m_tqb               = ggml_repeat(ctx, m_t1b, tmpl);
    } else if (is_3d) {
        ggml_tensor * m3 = m_f32;
        if (m3->ne[0] != T_k) {
            m3 = ggml_view_3d(ctx, m3, T_k, m3->ne[1], B, m3->nb[1], m3->nb[2], 0);
        }
        if (m3->ne[1] == 1 && T_q > 1) {
            ggml_tensor * tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_k, T_q, B);
            m_tqb              = ggml_repeat(ctx, m3, tmpl);
        } else {
            m_tqb = m3;
        }
    } else {
    }
    ggml_tensor * m_4d      = ggml_reshape_4d(ctx, m_tqb, T_k, T_q, 1, B);
    ggml_tensor * tmpl_4d   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T_k, T_q, num_heads, B);
    ggml_tensor * m_hb      = ggml_repeat(ctx, m_4d, tmpl_4d);
    ggml_tensor * m_hb_cont = ggml_cont(ctx, m_hb);
    return ggml_reshape_3d(ctx, m_hb_cont, T_k, T_q, B * num_heads);
}
}  // namespace
ueMultiHeadedAttention::ueMultiHeadedAttention(int32_t n_head, int32_t n_feat, float dropout_rate, bool key_bias) :
    n_head_(n_head),
    n_feat_(n_feat),
    dropout_rate_(dropout_rate),
    key_bias_(key_bias) {
    d_k_ = (n_head_ > 0) ? (n_feat_ / n_head_) : 0;
}
void ueMultiHeadedAttention::set_parameters(ggml_tensor * linear_q_weight,
                                            ggml_tensor * linear_q_bias,
                                            ggml_tensor * linear_k_weight,
                                            ggml_tensor * linear_k_bias,
                                            ggml_tensor * linear_v_weight,
                                            ggml_tensor * linear_v_bias,
                                            ggml_tensor * linear_out_weight,
                                            ggml_tensor * linear_out_bias) {
    linear_q_weight_   = linear_q_weight;
    linear_q_bias_     = linear_q_bias;
    linear_k_weight_   = linear_k_weight;
    linear_k_bias_     = linear_k_bias;
    linear_v_weight_   = linear_v_weight;
    linear_v_bias_     = linear_v_bias;
    linear_out_weight_ = linear_out_weight;
    linear_out_bias_   = linear_out_bias;
}
void ueMultiHeadedAttention::build_forward_qkv(ggml_context * ctx,
                                               ggml_tensor *  query_ctb,
                                               ggml_tensor *  key_ctb,
                                               ggml_tensor *  value_ctb,
                                               ggml_tensor ** q_dhtb_out,
                                               ggml_tensor ** k_dhtb_out,
                                               ggml_tensor ** v_dhtb_out) const {
    if (q_dhtb_out) {
        *q_dhtb_out = nullptr;
    }
    if (k_dhtb_out) {
        *k_dhtb_out = nullptr;
    }
    if (v_dhtb_out) {
        *v_dhtb_out = nullptr;
    }
    if (!ctx || !query_ctb || !key_ctb || !value_ctb) {
        return;
    }
    const int64_t Bq = query_ctb->ne[2];
    const int64_t Tq = query_ctb->ne[1];
    const int64_t Cq = query_ctb->ne[0];
    const int64_t Bk = key_ctb->ne[2];
    const int64_t Tk = key_ctb->ne[1];
    const int64_t Ck = key_ctb->ne[0];
    const int64_t Bv = value_ctb->ne[2];
    const int64_t Tv = value_ctb->ne[1];
    const int64_t Cv = value_ctb->ne[0];
    ggml_tensor * q_ctb = ue_build_linear(ctx, query_ctb, linear_q_weight_, linear_q_bias_);
    ggml_tensor * k_ctb = ue_build_linear(ctx, key_ctb, linear_k_weight_, key_bias_ ? linear_k_bias_ : nullptr);
    ggml_tensor * v_ctb = ue_build_linear(ctx, value_ctb, linear_v_weight_, linear_v_bias_);
    ggml_tensor * q_dhtb = ue_mha_reshape_heads_4d(ctx, q_ctb, d_k_, n_head_, Tq, Bq);
    ggml_tensor * k_dhtb = ue_mha_reshape_heads_4d(ctx, k_ctb, d_k_, n_head_, Tk, Bq);
    ggml_tensor * v_dhtb = ue_mha_reshape_heads_4d(ctx, v_ctb, d_k_, n_head_, Tk, Bq);
    if (q_dhtb_out) {
        *q_dhtb_out = q_dhtb;
    }
    if (k_dhtb_out) {
        *k_dhtb_out = k_dhtb;
    }
    if (v_dhtb_out) {
        *v_dhtb_out = v_dhtb;
    }
}
// 构建注意力计算图
ggml_tensor * ueMultiHeadedAttention::build_forward_attention(ggml_context * ctx,
                                                              ggml_tensor *  value_dhtb,
                                                              ggml_tensor *  scores_ktqh_b,
                                                              ggml_tensor *  mask) const {
    if (!ctx || !value_dhtb || !scores_ktqh_b) {
        return nullptr;
    }
    const int64_t T_k = scores_ktqh_b->ne[0];
    const int64_t T_q = scores_ktqh_b->ne[1];
    const int64_t H   = scores_ktqh_b->ne[2];
    const int64_t B   = scores_ktqh_b->ne[3];
    ggml_tensor * scores_cont = ggml_cont(ctx, scores_ktqh_b);
    ggml_tensor * scores_bh   = ggml_reshape_3d(ctx, scores_cont, T_k, T_q, B * H);
    ggml_tensor * probs = nullptr;
    if (mask != nullptr) {
        ggml_tensor * valid_bh      = ue_mha_prepare_valid_mask_bh(ctx, mask, T_k, T_q, B, (int) H);
        ggml_tensor * one_f32       = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
        // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
        ggml_tensor * neg_valid     = ggml_neg(ctx, valid_bh);
        ggml_tensor * one_rep       = ggml_repeat(ctx, one_f32, neg_valid);
        ggml_tensor * masked_bh     = ggml_add(ctx, neg_valid, one_rep);
        ggml_tensor * mask_add      = ggml_scale(ctx, masked_bh, -1e9f);
        ggml_tensor * scores_masked = ggml_add(ctx, scores_bh, mask_add);
        probs                       = ggml_soft_max(ctx, scores_masked);
        probs                       = ggml_mul(ctx, probs, valid_bh);
    } else {
        probs = ggml_soft_max(ctx, scores_bh);
    }
    (void) dropout_rate_;
    ggml_tensor * v_flat  = ue_mha_flatten_heads_v(ctx, value_dhtb, d_k_, T_k, B, n_head_);
    ggml_tensor * context = ue_mha_mul_mat_checked(ctx, v_flat, probs, "v@p");
    ggml_tensor * merged  = ue_mha_merge_heads_to_channels(ctx, context, d_k_, n_head_, T_q, B);
    return ue_build_linear(ctx, merged, linear_out_weight_, linear_out_bias_);
}
// 构建计算图
ggml_tensor * ueMultiHeadedAttention::build_forward_graph(ggml_context * ctx,
                                                          ggml_tensor *  query_ctb,
                                                          ggml_tensor *  key_ctb,
                                                          ggml_tensor *  value_ctb,
                                                          ggml_tensor *  mask,
                                                          ggml_tensor *  pos_emb,
                                                          ggml_tensor *  cache,
                                                          ggml_tensor ** new_cache_out) const {
    if (new_cache_out) {
        *new_cache_out = nullptr;
    }
    (void) pos_emb;
    if (!ctx || !query_ctb || !key_ctb || !value_ctb) {
        return nullptr;
    }
    const int64_t B  = query_ctb->ne[2];
    const int64_t Tq = query_ctb->ne[1];
    const int64_t C  = query_ctb->ne[0];
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    build_forward_qkv(ctx, query_ctb, key_ctb, value_ctb, &q_heads, &k_heads, &v_heads);
    ggml_tensor * k_total = k_heads;
    ggml_tensor * v_total = v_heads;
    int64_t       t_cache = 0;
    if (cache != nullptr && cache->ne[0] > 0) {
        t_cache = cache->ne[1];
        ggml_tensor * k_cache_slice = ue_mha_slice_att_cache(ctx, cache, d_k_, false);
        ggml_tensor * v_cache_slice = ue_mha_slice_att_cache(ctx, cache, d_k_, true);
        ggml_tensor * k_cache_heads = ue_mha_permute_cache_to_heads(ctx, k_cache_slice);
        ggml_tensor * v_cache_heads = ue_mha_permute_cache_to_heads(ctx, v_cache_slice);
        k_total = ggml_concat(ctx, k_cache_heads, k_heads, 2);
        v_total = ggml_concat(ctx, v_cache_heads, v_heads, 2);
    }
    const int64_t T_k = k_total->ne[2];
    if (new_cache_out) {
        *new_cache_out = ue_mha_build_new_att_cache(ctx, k_total, v_total);
    }
    ggml_tensor * q_flat = ue_mha_flatten_heads_qk(ctx, q_heads, d_k_, Tq, B, n_head_);
    ggml_tensor * k_flat = ue_mha_flatten_heads_qk(ctx, k_total, d_k_, T_k, B, n_head_);
    ggml_tensor * scores_bh = ue_mha_mul_mat_checked(ctx, k_flat, q_flat, "k@q");
    scores_bh               = ggml_scale(ctx, scores_bh, 1.0f / std::sqrt((float) d_k_));
    ggml_tensor * scores_4d = ggml_reshape_4d(ctx, scores_bh, T_k, Tq, n_head_, B);
    ggml_tensor * mask_use = mask;
    if (mask_use && (mask_use->ne[0] == 0 || mask_use->ne[1] == 0 || mask_use->ne[2] == 0)) {
        mask_use = nullptr;
    }
    return build_forward_attention(ctx, v_total, scores_4d, mask_use);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
// 初始化位置感知前馈网络
uePositionwiseFeedForward::uePositionwiseFeedForward(int32_t      idim,
                                                     int32_t      hidden_units,
                                                     float        dropout_rate,
                                                     const char * activation) :
    idim_(idim),
    hidden_units_(hidden_units),
    dropout_rate_(dropout_rate),
    activation_(activation ? activation : "relu") {}
void uePositionwiseFeedForward::set_parameters(ggml_tensor * w1_weight,
                                               ggml_tensor * w1_bias,
                                               ggml_tensor * w2_weight,
                                               ggml_tensor * w2_bias) {
    w1_weight_ = w1_weight;
    w1_bias_   = w1_bias;
    w2_weight_ = w2_weight;
    w2_bias_   = w2_bias;
}
// 构建前向计算图
ggml_tensor * uePositionwiseFeedForward::build_forward_graph(ggml_context * ctx, ggml_tensor * xs_ctb) const {
    if (ctx == nullptr || xs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = xs_ctb->ne[0];
    ggml_tensor * h = ue_build_linear(ctx, xs_ctb, w1_weight_, w1_bias_);
    if (activation_ != nullptr) {
        const std::string act(activation_);
        if (act == "identity" || act == "none") {
        } else if (act == "swish" || act == "silu" || act == "SiLU") {
            h = ggml_silu(ctx, h);
        } else if (act == "gelu" || act == "GELU") {
            h = ggml_gelu(ctx, h);
        } else {
            h = ggml_relu(ctx, h);
        }
    }
    (void) dropout_rate_;
    ggml_tensor * y = ue_build_linear(ctx, h, w2_weight_, w2_bias_);
    return y;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 构建 1D 卷积计算图
static ggml_tensor * ue_prelook_conv1d_im2col_f32_n1(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  x_tcb,
                                          int            stride,
                                          int            padding,
                                          int            dilation) {
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cin  = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * im2col = ggml_im2col(ctx, w_kic_oc, x_tcb, stride, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, w_kic_oc, K * Cin, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, im2col->ne[1], Cout, im2col->ne[2]);
    return y_tcb;
}
static ggml_tensor * ue_prelook_build_pad_zeros_ctb(ggml_context * ctx, int64_t C, int64_t Tpad, int64_t B) {
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * pad_4d      = ggml_repeat_4d(ctx, zero_scalar, C, Tpad, B, 1);
    ggml_tensor * pad_3d      = ggml_reshape_3d(ctx, pad_4d, C, Tpad, B);
    return ggml_cont(ctx, pad_3d);
}
static ggml_tensor * ue_prelook_build_conv1d_f32_ctb(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  b_oc,
                                          ggml_tensor *  x_ctb) {
    const int64_t Cin  = x_ctb->ne[0];
    const int64_t B    = x_ctb->ne[2];
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * x_tcb = ggml_permute(ctx, x_ctb, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    ggml_tensor * y_tcb = nullptr;
    for (int64_t b_idx = 0; b_idx < B; ++b_idx) {
        const size_t  offset = x_tcb->nb[2] * static_cast<size_t>(b_idx);
        ggml_tensor * x_b = ggml_view_3d(ctx, x_tcb, x_tcb->ne[0], x_tcb->ne[1], 1, x_tcb->nb[1], x_tcb->nb[2], offset);
        ggml_tensor * y_b = ue_prelook_conv1d_im2col_f32_n1(ctx, w_kic_oc, x_b, 1, 0, 1);
        if (y_tcb == nullptr) {
            y_tcb = y_b;
        } else {
            y_tcb = ggml_concat(ctx, y_tcb, y_b, 2);
        }
    }
    ggml_tensor * y_ctb = ggml_permute(ctx, y_tcb, 1, 0, 2, 3);
    y_ctb               = ggml_cont(ctx, y_ctb);
    if (b_oc != nullptr) {
        ggml_tensor * b_bcast = ggml_reshape_3d(ctx, b_oc, Cout, 1, 1);
        y_ctb                 = ggml_add(ctx, y_ctb, b_bcast);
    }
    return y_ctb;
}
static ggml_tensor * ue_prelook_slice_time_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int64_t t0, int64_t tlen) {
    const size_t  off = x_ctb->nb[1] * static_cast<size_t>(t0);
    ggml_tensor * v   = ggml_view_3d(ctx, x_ctb, x_ctb->ne[0], tlen, x_ctb->ne[2], x_ctb->nb[1], x_ctb->nb[2], off);
    return ggml_cont(ctx, v);
}
}  // namespace
// 初始化前向prelook
uePreLookaheadLayer::uePreLookaheadLayer(int32_t channels, int32_t pre_lookahead_len) :
    channels_(channels),
    pre_lookahead_len_(pre_lookahead_len) {}
void uePreLookaheadLayer::set_parameters(ggml_tensor * conv1_weight,
                                         ggml_tensor * conv1_bias,
                                         ggml_tensor * conv2_weight,
                                         ggml_tensor * conv2_bias) {
    conv1_weight_ = conv1_weight;
    conv1_bias_   = conv1_bias;
    conv2_weight_ = conv2_weight;
    conv2_bias_   = conv2_bias;
}
// 构建前向计算图
ggml_tensor * uePreLookaheadLayer::build_forward_graph(ggml_context * ctx, ggml_tensor * inputs_ctb) const {
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = inputs_ctb->ne[0];
    const int64_t T = inputs_ctb->ne[1];
    const int64_t B = inputs_ctb->ne[2];
    const int64_t K1 = conv1_weight_->ne[0];
    ggml_tensor * pad_r = ue_prelook_build_pad_zeros_ctb(ctx, C, pre_lookahead_len_, B);
    ggml_tensor * x_cat = ggml_concat(ctx, inputs_ctb, pad_r, 1);
    x_cat               = ggml_cont(ctx, x_cat);
    ggml_tensor * y1 = ue_prelook_build_conv1d_f32_ctb(ctx, conv1_weight_, conv1_bias_, x_cat);
    y1 = ggml_leaky_relu(ctx, y1, 0.01f, false);
    y1 = ggml_cont(ctx, y1);
    const int64_t K2 = conv2_weight_->ne[0];
    ggml_tensor * pad_l2 = ue_prelook_build_pad_zeros_ctb(ctx, C, 2, B);
    ggml_tensor * y1_cat = ggml_concat(ctx, pad_l2, y1, 1);
    y1_cat               = ggml_cont(ctx, y1_cat);
    ggml_tensor * y2 = ue_prelook_build_conv1d_f32_ctb(ctx, conv2_weight_, conv2_bias_, y1_cat);
    y2               = ggml_cont(ctx, y2);
    ggml_tensor * out = ggml_add(ctx, y2, inputs_ctb);
    return ggml_cont(ctx, out);
}
ggml_tensor * uePreLookaheadLayer::build_forward_chunk_graph(ggml_context * ctx,
                                                             ggml_tensor *  inputs_ctb,
                                                             ggml_tensor *  cache_ctb,
                                                             ggml_tensor ** new_cache_ctb_out) const {
    if (new_cache_ctb_out) {
        *new_cache_ctb_out = nullptr;
    }
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C  = inputs_ctb->ne[0];
    const int64_t dt = inputs_ctb->ne[1];
    const int64_t B  = inputs_ctb->ne[2];
    const int64_t K1 = conv1_weight_->ne[0];
    ggml_tensor * y1 = ue_prelook_build_conv1d_f32_ctb(ctx, conv1_weight_, conv1_bias_, inputs_ctb);
    y1               = ggml_leaky_relu(ctx, y1, 0.01f, false);
    y1               = ggml_cont(ctx, y1);
    const int64_t t1 = y1->ne[1];
    ggml_tensor * new_cache = ue_prelook_slice_time_ctb(ctx, y1, t1 - cache_t(), cache_t());
    if (new_cache_ctb_out) {
        *new_cache_ctb_out = new_cache;
    }
    ggml_tensor * cache = cache_ctb;
    if (cache == nullptr) {
        cache = ue_prelook_build_pad_zeros_ctb(ctx, C, cache_t(), B);
    } else {
    }
    ggml_tensor * y1_cat = ggml_concat(ctx, cache, y1, 1);
    y1_cat               = ggml_cont(ctx, y1_cat);
    ggml_tensor * y2 = ue_prelook_build_conv1d_f32_ctb(ctx, conv2_weight_, conv2_bias_, y1_cat);
    y2               = ggml_cont(ctx, y2);
    ggml_tensor * in_trunc = ue_prelook_slice_time_ctb(ctx, inputs_ctb, 0, t1);
    ggml_tensor * out      = ggml_add(ctx, y2, in_trunc);
    return ggml_cont(ctx, out);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
ggml_tensor * ue_rel_mha_reshape_heads_4d(ggml_context * ctx,
                               ggml_tensor *  x_ctb,
                               int            head_dim,
                               int            num_heads,
                               int64_t        T,
                               int64_t        B) {
    return ggml_reshape_4d(ctx, x_ctb, head_dim, num_heads, T, B);
}
ggml_tensor * ue_rel_mha_flatten_heads_qk(ggml_context * ctx,
                               ggml_tensor *  heads_dhtb,
                               int            head_dim,
                               int64_t        T,
                               int64_t        B,
                               int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * permuted   = ggml_permute(ctx, heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, head_dim, T, (int64_t) num_heads * B);
}
// 把通道维 reshape 成 head 维度
ggml_tensor * ue_rel_mha_flatten_heads_v(ggml_context * ctx,
                              ggml_tensor *  heads_dhtb,
                              int            head_dim,
                              int64_t        T,
                              int64_t        B,
                              int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * flat_qk    = ue_rel_mha_flatten_heads_qk(ctx, heads_dhtb, head_dim, T, B, num_heads);
    ggml_tensor * permuted   = ggml_permute(ctx, flat_qk, 1, 0, 2, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, T, head_dim, (int64_t) num_heads * B);
}
ggml_tensor * ue_rel_mha_merge_heads_to_channels(ggml_context * ctx,
                                      ggml_tensor *  heads_flat_dtbH,
                                      int            head_dim,
                                      int            num_heads,
                                      int64_t        T,
                                      int64_t        B) {
    if (!heads_flat_dtbH) {
        return nullptr;
    }
    ggml_tensor * view4d     = ggml_reshape_4d(ctx, heads_flat_dtbH, head_dim, T, num_heads, B);
    ggml_tensor * permuted   = ggml_permute(ctx, view4d, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, (int64_t) head_dim * num_heads, T, B);
}
// 从张量中切片
ggml_tensor * ue_rel_mha_slice_att_cache(ggml_context * ctx, ggml_tensor * cache, int head_dim, bool value_slice) {
    if (!cache) {
        return nullptr;
    }
    const int64_t t_cache   = cache->ne[1];
    const int64_t num_heads = cache->ne[2];
    const int64_t B         = cache->ne[3];
    const size_t offset = value_slice ? (size_t) head_dim * cache->nb[0] : 0;
    return ggml_view_4d(ctx, cache, head_dim, t_cache, num_heads, B, cache->nb[1], cache->nb[2], cache->nb[3], offset);
}
// 调整张量维度顺序
ggml_tensor * ue_rel_mha_permute_cache_to_heads(ggml_context * ctx, ggml_tensor * cache_slice_dthb) {
    if (!cache_slice_dthb) {
        return nullptr;
    }
    return ggml_permute(ctx, cache_slice_dthb, 0, 2, 1, 3);
}
// 构建计算图
ggml_tensor * ue_rel_mha_build_new_att_cache(ggml_context * ctx, ggml_tensor * k_heads_dhtb, ggml_tensor * v_heads_dhtb) {
    if (!k_heads_dhtb || !v_heads_dhtb) {
        return nullptr;
    }
    // 1.C: 同 fm_attn_build_new_att_cache，去掉 3 次冗余 ggml_cont。
    ggml_tensor * k_perm = ggml_permute(ctx, k_heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_heads_dhtb, 0, 2, 1, 3);
    return ggml_concat(ctx, k_perm, v_perm, 0);
}
ggml_tensor * ue_rel_mha_mul_mat_checked(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * label) {
    const bool ok = (a && b) && (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) && (b->ne[3] % a->ne[3] == 0);
    if (!ok) {
        LOG_ERROR(
                     "[ueRelPositionMultiHeadedAttention] mul_mat mismatch (%s): "
                     "a.ne=(%lld,%lld,%lld,%lld) b.ne=(%lld,%lld,%lld,%lld)\n",
                     label, (a ? a->ne[0] : -1LL), (a ? a->ne[1] : -1LL), (a ? a->ne[2] : -1LL), (a ? a->ne[3] : -1LL),
                     (b ? b->ne[0] : -1LL), (b ? b->ne[1] : -1LL), (b ? b->ne[2] : -1LL), (b ? b->ne[3] : -1LL));
    }
    return ggml_mul_mat(ctx, a, b);
}
}  // namespace
ueRelPositionMultiHeadedAttention::ueRelPositionMultiHeadedAttention(int32_t n_head,
                                                                     int32_t n_feat,
                                                                     float   dropout_rate,
                                                                     bool    key_bias) :
    ueMultiHeadedAttention(n_head, n_feat, dropout_rate, key_bias) {}
void ueRelPositionMultiHeadedAttention::set_relpos_parameters(ggml_tensor * linear_pos_weight,
                                                              ggml_tensor * pos_bias_u,
                                                              ggml_tensor * pos_bias_v) {
    linear_pos_weight_ = linear_pos_weight;
    pos_bias_u_        = pos_bias_u;
    pos_bias_v_        = pos_bias_v;
}
// 构建计算图
ggml_tensor * ueRelPositionMultiHeadedAttention::build_rel_shift(ggml_context * ctx, ggml_tensor * x) const {
    if (!ctx || !x) {
        return nullptr;
    }
    const int64_t Tp = x->ne[0];
    const int64_t Tq = x->ne[1];
    const int64_t H  = x->ne[2];
    const int64_t B  = x->ne[3];
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * zero_pad    = ggml_repeat_4d(ctx, zero_scalar, 1, Tq, H, B);
    ggml_tensor * x_padded = ggml_concat(ctx, zero_pad, x, 0);
    x_padded               = ggml_cont(ctx, x_padded);
    ggml_tensor * x_view = ggml_reshape_4d(ctx, x_padded, Tq, Tp + 1, H, B);
    ggml_tensor * x_sliced =
        ggml_view_4d(ctx, x_view, Tq, Tp, H, B, x_view->nb[1], x_view->nb[2], x_view->nb[3], x_view->nb[1]);
    ggml_tensor * x_sliced_cont = ggml_cont(ctx, x_sliced);
    ggml_tensor * x_view_as     = ggml_reshape_4d(ctx, x_sliced_cont, Tp, Tq, H, B);
    const int64_t Tp2 = Tp / 2 + 1;
    return ggml_view_4d(ctx, x_view_as, Tp2, Tq, H, B, x_view_as->nb[1], x_view_as->nb[2], x_view_as->nb[3], 0);
}
ggml_tensor * ueRelPositionMultiHeadedAttention::build_forward_graph(ggml_context * ctx,
                                                                     ggml_tensor *  query_ctb,
                                                                     ggml_tensor *  key_ctb,
                                                                     ggml_tensor *  value_ctb,
                                                                     ggml_tensor *  mask,
                                                                     ggml_tensor *  pos_emb,
                                                                     ggml_tensor *  cache,
                                                                     ggml_tensor ** new_cache_out) const {
    if (new_cache_out) {
        *new_cache_out = nullptr;
    }
    if (!ctx || !query_ctb || !key_ctb || !value_ctb || !pos_emb) {
        return nullptr;
    }
    const int64_t B  = query_ctb->ne[2];
    const int64_t Tq = query_ctb->ne[1];
    const int64_t C  = query_ctb->ne[0];
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    build_forward_qkv(ctx, query_ctb, key_ctb, value_ctb, &q_heads, &k_heads, &v_heads);
    ggml_tensor * k_total = k_heads;
    ggml_tensor * v_total = v_heads;
    int64_t       t_cache = 0;
    if (cache != nullptr && cache->ne[0] > 0) {
        t_cache = cache->ne[1];
        ggml_tensor * k_cache_slice = ue_rel_mha_slice_att_cache(ctx, cache, d_k_, false);
        ggml_tensor * v_cache_slice = ue_rel_mha_slice_att_cache(ctx, cache, d_k_, true);
        ggml_tensor * k_cache_heads = ue_rel_mha_permute_cache_to_heads(ctx, k_cache_slice);
        ggml_tensor * v_cache_heads = ue_rel_mha_permute_cache_to_heads(ctx, v_cache_slice);
        k_total = ggml_concat(ctx, k_cache_heads, k_heads, 2);
        v_total = ggml_concat(ctx, v_cache_heads, v_heads, 2);
    }
    const int64_t Tk = k_total->ne[2];
    if (new_cache_out) {
        *new_cache_out = ue_rel_mha_build_new_att_cache(ctx, k_total, v_total);
    }
    const int64_t Bp = pos_emb->ne[2];
    ggml_tensor * pos_use = pos_emb;
    if (Bp == 1 && B > 1) {
        ggml_tensor * tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, pos_emb->ne[1], B);
        pos_use            = ggml_repeat(ctx, pos_emb, tmpl);
    }
    ggml_tensor * p_ctb   = ue_build_linear(ctx, pos_use, linear_pos_weight_, nullptr);
    const int64_t Tp      = p_ctb->ne[1];
    ggml_tensor * p_heads = ue_rel_mha_reshape_heads_4d(ctx, p_ctb, d_k_, n_head_, Tp, B);
    ggml_tensor * u_4d  = ggml_reshape_4d(ctx, pos_bias_u_, d_k_, n_head_, 1, 1);
    ggml_tensor * v_4d  = ggml_reshape_4d(ctx, pos_bias_v_, d_k_, n_head_, 1, 1);
    ggml_tensor * u_rep = ggml_repeat_4d(ctx, u_4d, d_k_, n_head_, Tq, B);
    ggml_tensor * v_rep = ggml_repeat_4d(ctx, v_4d, d_k_, n_head_, Tq, B);
    ggml_tensor * q_u = ggml_add(ctx, q_heads, u_rep);
    ggml_tensor * q_v = ggml_add(ctx, q_heads, v_rep);
    ggml_tensor * q_u_flat  = ue_rel_mha_flatten_heads_qk(ctx, q_u, d_k_, Tq, B, n_head_);
    ggml_tensor * k_flat    = ue_rel_mha_flatten_heads_qk(ctx, k_total, d_k_, Tk, B, n_head_);
    ggml_tensor * matrix_ac = ue_rel_mha_mul_mat_checked(ctx, k_flat, q_u_flat, "relpos/ac");
    ggml_tensor * q_v_flat  = ue_rel_mha_flatten_heads_qk(ctx, q_v, d_k_, Tq, B, n_head_);
    ggml_tensor * p_flat    = ue_rel_mha_flatten_heads_qk(ctx, p_heads, d_k_, Tp, B, n_head_);
    ggml_tensor * matrix_bd = ue_rel_mha_mul_mat_checked(ctx, p_flat, q_v_flat, "relpos/bd");
    if (matrix_bd->ne[0] != matrix_ac->ne[0]) {
        ggml_tensor * bd_4d         = ggml_reshape_4d(ctx, matrix_bd, Tp, Tq, n_head_, B);
        ggml_tensor * bd_shift      = build_rel_shift(ctx, bd_4d);
        ggml_tensor * bd_shift_cont = ggml_cont(ctx, bd_shift);
        matrix_bd =
            ggml_reshape_3d(ctx, bd_shift_cont, bd_shift->ne[0], bd_shift->ne[1], bd_shift->ne[2] * bd_shift->ne[3]);
    }
    ggml_tensor * scores    = ggml_add(ctx, matrix_ac, matrix_bd);
    scores                  = ggml_scale(ctx, scores, 1.0f / std::sqrt((float) d_k_));
    ggml_tensor * scores_4d = ggml_reshape_4d(ctx, scores, Tk, Tq, n_head_, B);
    ggml_tensor * mask_use = mask;
    if (mask_use && (mask_use->ne[0] == 0 || mask_use->ne[1] == 0 || mask_use->ne[2] == 0)) {
        mask_use = nullptr;
    }
    return build_forward_attention(ctx, v_total, scores_4d, mask_use);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// 线性无下采样输入层
namespace omni {
namespace upsample_encoder_v2 {
ueLinearNoSubsampling::ueLinearNoSubsampling(int32_t                                        idim,
                                             int32_t                                        odim,
                                             float                                          dropout_rate,
                                             std::shared_ptr<ueEspnetRelPositionalEncoding> pos_enc) :
    idim_(idim),
    odim_(odim),
    dropout_rate_(dropout_rate),
    pos_enc_(std::move(pos_enc)) {
    set_pos_enc(pos_enc_);
}
void ueLinearNoSubsampling::set_parameters(ggml_tensor * linear_weight,
                                           ggml_tensor * linear_bias,
                                           ggml_tensor * ln_weight,
                                           ggml_tensor * ln_bias) {
    linear_weight_ = linear_weight;
    linear_bias_   = linear_bias;
    ln_weight_     = ln_weight;
    ln_bias_       = ln_bias;
}
// 构建输入层前向计算图
ggml_tensor * ueLinearNoSubsampling::build_forward_graph(ggml_context * ctx,
                                                         ggml_tensor *  x_ctb,
                                                         ggml_tensor *  x_mask,
                                                         int32_t        offset,
                                                         ggml_tensor ** pos_emb_placeholder_out,
                                                         ggml_tensor ** out_mask_out) const {
    (void) dropout_rate_;
    if (!ctx || !x_ctb || !pos_enc_) {
        if (pos_emb_placeholder_out) {
            *pos_emb_placeholder_out = nullptr;
        }
        if (out_mask_out) {
            *out_mask_out = x_mask;
        }
        return nullptr;
    }
    ggml_tensor * y = ue_build_linear(ctx, x_ctb, linear_weight_, linear_bias_);
    y               = ue_build_layer_norm(ctx, y, ln_weight_, ln_bias_, 1e-5f);
    ggml_tensor * pos      = nullptr;
    ggml_tensor * y_scaled = pos_enc_->build_forward_graph(ctx, y, offset, &pos);
    if (pos_emb_placeholder_out) {
        *pos_emb_placeholder_out = pos;
    }
    if (out_mask_out) {
        *out_mask_out = x_mask;
    }
    return y_scaled;
}
// 构建输入层前向计算图
ggml_tensor * ueLinearNoSubsampling::build_forward_graph(ggml_context * ctx,
                                                         ggml_tensor *  x_ctb,
                                                         std::nullptr_t,
                                                         int32_t        offset,
                                                         ggml_tensor ** pos_emb_placeholder_out) const {
    ggml_tensor * out_mask = nullptr;
    return build_forward_graph(ctx, x_ctb, nullptr, offset, pos_emb_placeholder_out, &out_mask);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
static ggml_tensor * ue_up1d_conv1d_im2col_f32_n1(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  x_tcb,
                                          int            stride,
                                          int            padding,
                                          int            dilation) {
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cin  = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * im2col = ggml_im2col(ctx, w_kic_oc, x_tcb, stride, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, w_kic_oc, K * Cin, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, im2col->ne[1], Cout, im2col->ne[2]);
    return y_tcb;
}
// 构建计算图
static ggml_tensor * ue_up1d_repeat_upsample_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int32_t up_factor) {
    const int64_t C = x_ctb->ne[0];
    const int64_t T = x_ctb->ne[1];
    const int64_t B = x_ctb->ne[2];
    ggml_tensor * x_4d = ggml_reshape_4d(ctx, x_ctb, C, 1, T, B);
    ggml_tensor * rep_4d = ggml_repeat_4d(ctx, x_4d, C, up_factor, T, B);
    ggml_tensor * y_ctb = ggml_reshape_3d(ctx, rep_4d, C, up_factor * T, B);
    return ggml_cont(ctx, y_ctb);
}
// 构建计算图
// 构建左侧补零
static ggml_tensor * ue_up1d_build_left_pad_zeros_ctb(ggml_context * ctx, int64_t C, int64_t Tpad, int64_t B) {
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * pad_4d      = ggml_repeat_4d(ctx, zero_scalar, C, Tpad, B, 1);
    ggml_tensor * pad_3d      = ggml_reshape_3d(ctx, pad_4d, C, Tpad, B);
    return ggml_cont(ctx, pad_3d);
}
static ggml_tensor * ue_up1d_build_conv1d_f32_ctb(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  b_oc,
                                          ggml_tensor *  x_ctb) {
    const int64_t Cin  = x_ctb->ne[0];
    const int64_t B    = x_ctb->ne[2];
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * x_tcb = ggml_permute(ctx, x_ctb, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    ggml_tensor * y_tcb = nullptr;
    for (int64_t b_idx = 0; b_idx < B; ++b_idx) {
        const size_t  offset = x_tcb->nb[2] * static_cast<size_t>(b_idx);
        ggml_tensor * x_b = ggml_view_3d(ctx, x_tcb, x_tcb->ne[0], x_tcb->ne[1], 1, x_tcb->nb[1], x_tcb->nb[2], offset);
        ggml_tensor * y_b = ue_up1d_conv1d_im2col_f32_n1(ctx, w_kic_oc, x_b, 1, 0, 1);
        if (y_tcb == nullptr) {
            y_tcb = y_b;
        } else {
            y_tcb = ggml_concat(ctx, y_tcb, y_b, 2);
        }
    }
    ggml_tensor * y_ctb = ggml_permute(ctx, y_tcb, 1, 0, 2, 3);
    y_ctb               = ggml_cont(ctx, y_ctb);
    if (b_oc != nullptr) {
        ggml_tensor * b_bcast = ggml_reshape_3d(ctx, b_oc, Cout, 1, 1);
        y_ctb                 = ggml_add(ctx, y_ctb, b_bcast);
    }
    return y_ctb;
}
}  // namespace
ueUpsample1D::ueUpsample1D(int32_t channels, int32_t out_channels, int32_t stride, float scale_factor) :
    channels_(channels),
    out_channels_(out_channels),
    stride_(stride),
    scale_factor_(scale_factor) {}
// 绑定参数
void ueUpsample1D::set_parameters(ggml_tensor * conv_weight, ggml_tensor * conv_bias) {
    conv_weight_ = conv_weight;
    conv_bias_   = conv_bias;
}
// 构建前向计算图
// 构建上采样前向计算图
ggml_tensor * ueUpsample1D::build_forward_graph(ggml_context * ctx, ggml_tensor * inputs_ctb) const {
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = inputs_ctb->ne[0];
    const int64_t B = inputs_ctb->ne[2];
    const int32_t up_factor = static_cast<int32_t>(std::llround(static_cast<double>(scale_factor_)));
    const int     pad_left = stride_ * 2;
    const int64_t K        = conv_weight_->ne[0];
    ggml_tensor * up_ctb  = ue_up1d_repeat_upsample_ctb(ctx, inputs_ctb, up_factor);
    ggml_tensor * pad_ctb = ue_up1d_build_left_pad_zeros_ctb(ctx, C, pad_left, B);
    ggml_tensor * x_cat   = ggml_concat(ctx, pad_ctb, up_ctb, 1);
    x_cat                 = ggml_cont(ctx, x_cat);
    return ue_up1d_build_conv1d_f32_ctb(ctx, conv_weight_, conv_bias_, x_cat);
}
ggml_tensor * ueUpsample1D::build_forward_chunk_graph(ggml_context * ctx,
                                                      ggml_tensor *  inputs_ctb,
                                                      ggml_tensor *  cache_ctb,
                                                      ggml_tensor ** new_cache_ctb_out) const {
    if (new_cache_ctb_out) {
        *new_cache_ctb_out = nullptr;
    }
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = inputs_ctb->ne[0];
    const int64_t B = inputs_ctb->ne[2];
    const int32_t up_factor = static_cast<int32_t>(std::llround(static_cast<double>(scale_factor_)));
    const int     cache_t = stride_ * 2;
    const int64_t K       = conv_weight_->ne[0];
    ggml_tensor * up_ctb = ue_up1d_repeat_upsample_ctb(ctx, inputs_ctb, up_factor);
    ggml_tensor * cache_use = cache_ctb;
    if (cache_use == nullptr) {
        cache_use = ue_up1d_build_left_pad_zeros_ctb(ctx, C, cache_t, B);
    } else {
    }
    ggml_tensor * x_cat = ggml_concat(ctx, cache_use, up_ctb, 1);
    x_cat               = ggml_cont(ctx, x_cat);
    if (new_cache_ctb_out) {
        const int64_t Tcat = x_cat->ne[1];
        const size_t  offset         = static_cast<size_t>(Tcat - cache_t) * x_cat->nb[1];
        ggml_tensor * new_cache_view = ggml_view_3d(ctx, x_cat, C, cache_t, B, x_cat->nb[1], x_cat->nb[2], offset);
        *new_cache_ctb_out           = ggml_cont(ctx, new_cache_view);
    }
    return ue_up1d_build_conv1d_f32_ctb(ctx, conv_weight_, conv_bias_, x_cat);
}
ueUpsample1D::ueForwardOut ueUpsample1D::forward(ggml_context * ctx,
                                                 ggml_tensor *  inputs_ctb,
                                                 ggml_tensor *  input_lengths_b) const {
    (void) input_lengths_b;
    ueForwardOut out;
    out.outputs_ctb   = build_forward_graph(ctx, inputs_ctb);
    out.out_lengths_b = nullptr;
    return out;
}
ueUpsample1D::ueForwardChunkOut ueUpsample1D::forward_chunk(ggml_context * ctx,
                                                            ggml_tensor *  inputs_ctb,
                                                            ggml_tensor *  input_lengths_b,
                                                            ggml_tensor *  cache_ctb) const {
    (void) input_lengths_b;
    ueForwardChunkOut out;
    out.outputs_ctb   = build_forward_chunk_graph(ctx, inputs_ctb, cache_ctb, &out.new_cache_ctb);
    out.out_lengths_b = nullptr;
    return out;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 构建计算图
ggml_tensor * ue_uce_make_valid_mask(ggml_context * ctx, ggml_tensor * lengths_b, int64_t T) {
    ggml_tensor * pad_i32_tb = ueMaskUtils::make_pad_mask(ctx, lengths_b, T);
    ggml_tensor * pad_f32_tb =
        (pad_i32_tb->type == GGML_TYPE_F32) ? pad_i32_tb : ggml_cast(ctx, pad_i32_tb, GGML_TYPE_F32);
    ggml_tensor * one_f32      = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * neg_pad      = ggml_neg(ctx, pad_f32_tb);
    ggml_tensor * one_rep      = ggml_repeat(ctx, one_f32, neg_pad);
    ggml_tensor * valid_f32_tb = ggml_add(ctx, neg_pad, one_rep);
    return ggml_cont(ctx, valid_f32_tb);
}
// 从张量中切片
ggml_tensor * ue_uce_slice_time_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int64_t t0, int64_t tlen) {
    const size_t  off = x_ctb->nb[1] * static_cast<size_t>(t0);
    ggml_tensor * v   = ggml_view_3d(ctx, x_ctb, x_ctb->ne[0], tlen, x_ctb->ne[2], x_ctb->nb[1], x_ctb->nb[2], off);
    return ggml_cont(ctx, v);
}
// 构建计算图
ggml_tensor * ue_uce_build_right_pad_zeros_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int64_t Tpad) {
    if (Tpad == 0) {
        return x_ctb;
    }
    const int64_t C           = x_ctb->ne[0];
    const int64_t B           = x_ctb->ne[2];
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * pad_4d      = ggml_repeat_4d(ctx, zero_scalar, C, Tpad, B, 1);
    ggml_tensor * pad_ctb     = ggml_reshape_3d(ctx, pad_4d, C, Tpad, B);
    pad_ctb                   = ggml_cont(ctx, pad_ctb);
    ggml_tensor * out         = ggml_concat(ctx, x_ctb, pad_ctb, 1);
    return ggml_cont(ctx, out);
}
// 从张量中切片
ggml_tensor * ue_uce_slice_att_cache_layer(ggml_context * ctx, ggml_tensor * att_cache_packed, int64_t layer_idx, int64_t B) {
    const int64_t E   = att_cache_packed->ne[0];
    const int64_t T   = att_cache_packed->ne[1];
    const int64_t H   = att_cache_packed->ne[2];
    const size_t  off = att_cache_packed->nb[3] * static_cast<size_t>(layer_idx * B);
    ggml_tensor * v = ggml_view_4d(ctx, att_cache_packed, E, T, H, B, att_cache_packed->nb[1], att_cache_packed->nb[2],
                                   att_cache_packed->nb[3], off);
    return ggml_cont(ctx, v);
}
// 从张量中切片
ggml_tensor * ue_uce_slice_att_cache_prefix(ggml_context * ctx, ggml_tensor * cache_full_ethb, int64_t offset1) {
    if (offset1 == 0) {
        return nullptr;
    }
    ggml_tensor * v =
        ggml_view_4d(ctx, cache_full_ethb, cache_full_ethb->ne[0], offset1, cache_full_ethb->ne[2],
                     cache_full_ethb->ne[3], cache_full_ethb->nb[1], cache_full_ethb->nb[2], cache_full_ethb->nb[3], 0);
    return ggml_cont(ctx, v);
}
}  // namespace
ueUpsampleConformerEncoderV2::ueUpsampleConformerEncoderV2(int32_t input_size,
                                                           int32_t output_size,
                                                           int32_t pre_lookahead_len,
                                                           int32_t num_blocks,
                                                           int32_t num_up_blocks,
                                                           int32_t up_stride,
                                                           float   up_scale_factor,
                                                           int32_t attention_heads,
                                                           bool    key_bias,
                                                           int32_t linear_units,
                                                           float   dropout_rate,
                                                           float   positional_dropout_rate,
                                                           float   attention_dropout_rate,
                                                           bool    normalize_before) :
    input_size_(input_size),
    output_size_(output_size),
    pre_lookahead_len_(pre_lookahead_len),
    num_blocks_(num_blocks),
    num_up_blocks_(num_up_blocks),
    up_stride_(up_stride),
    up_scale_factor_(up_scale_factor),
    attention_heads_(attention_heads),
    key_bias_(key_bias),
    linear_units_(linear_units),
    dropout_rate_(dropout_rate),
    positional_dropout_rate_(positional_dropout_rate),
    attention_dropout_rate_(attention_dropout_rate),
    normalize_before_(normalize_before) {
    auto pos_enc = std::make_shared<ueEspnetRelPositionalEncoding>(output_size_, positional_dropout_rate_, 5000);
    embed_       = std::make_shared<ueLinearNoSubsampling>(input_size_, output_size_, dropout_rate_, pos_enc);
    pre_lookahead_layer_ = std::make_shared<uePreLookaheadLayer>(output_size_, pre_lookahead_len_);
    encoders_.reserve((size_t) num_blocks_);
    for (int32_t i = 0; i < num_blocks_; ++i) {
        auto attn = std::make_shared<ueRelPositionMultiHeadedAttention>(attention_heads_, output_size_,
                                                                        attention_dropout_rate_, key_bias_);
        auto ffn = std::make_shared<uePositionwiseFeedForward>(output_size_, linear_units_, dropout_rate_, "swish");
        encoders_.push_back(
            std::make_shared<ueConformerEncoderLayer>(output_size_, attn, ffn, dropout_rate_, normalize_before_));
    }
    up_layer_ = std::make_shared<ueUpsample1D>(output_size_, output_size_, up_stride_, up_scale_factor_);
    auto up_pos_enc = std::make_shared<ueEspnetRelPositionalEncoding>(output_size_, positional_dropout_rate_, 5000);
    up_embed_       = std::make_shared<ueLinearNoSubsampling>(input_size_, output_size_, dropout_rate_, up_pos_enc);
    up_encoders_.reserve((size_t) num_up_blocks_);
    for (int32_t i = 0; i < num_up_blocks_; ++i) {
        auto attn = std::make_shared<ueRelPositionMultiHeadedAttention>(attention_heads_, output_size_,
                                                                        attention_dropout_rate_, key_bias_);
        auto ffn  = std::make_shared<uePositionwiseFeedForward>(output_size_, linear_units_, dropout_rate_, "swish");
        up_encoders_.push_back(
            std::make_shared<ueConformerEncoderLayer>(output_size_, attn, ffn, dropout_rate_, normalize_before_));
    }
}
// 绑定参数
void ueUpsampleConformerEncoderV2::set_after_norm_parameters(ggml_tensor * after_norm_weight,
                                                             ggml_tensor * after_norm_bias) {
    after_norm_weight_ = after_norm_weight;
    after_norm_bias_   = after_norm_bias;
}
ueUpsampleConformerEncoderV2::ueForwardOut
// 执行前向推理
ueUpsampleConformerEncoderV2::forward(ggml_context * ctx, ggml_tensor * xs_ctb, ggml_tensor * xs_lens_b) const {
    ueForwardOut out;
    if (!ctx || !xs_ctb || !xs_lens_b) {
        return out;
    }
    out.ys_ctb = build_forward_graph(ctx, xs_ctb, xs_lens_b, &out.masks);
    return out;
}
// 构建编码器前向计算图
ggml_tensor * ueUpsampleConformerEncoderV2::build_forward_graph(ggml_context * ctx,
                                                                ggml_tensor *  xs_ctb,
                                                                ggml_tensor *  masks,
                                                                ggml_tensor ** out_masks_out) const {
    if (out_masks_out) {
        *out_masks_out = nullptr;
    }
    if (!ctx || !xs_ctb || !embed_ || !pre_lookahead_layer_ || !up_layer_ || !up_embed_) {
        return nullptr;
    }
    const int64_t B  = xs_ctb->ne[2];
    const int64_t T0 = xs_ctb->ne[1];
    ggml_tensor * lengths_b = nullptr;
    ggml_tensor * mask0_in  = nullptr;
    if (masks != nullptr && masks->ne[0] == B && masks->ne[1] == 1 && masks->ne[2] == 1) {
        lengths_b = masks;
    } else {
        mask0_in = masks;
    }
    ggml_tensor * valid0_tb = nullptr;
    if (lengths_b != nullptr) {
        valid0_tb = ue_uce_make_valid_mask(ctx, lengths_b, T0);
        mask0_in  = valid0_tb;
    }
    ggml_tensor * pos_emb0 = nullptr;
    ggml_tensor * mask0    = nullptr;
    ggml_tensor * x        = embed_->build_forward_graph(ctx, xs_ctb, mask0_in, 0, &pos_emb0, &mask0);
    if (pos_emb0) {
        ggml_set_name(pos_emb0, "ue_uce_pos0");
    }
    x = ggml_cont(ctx, x);
    x = pre_lookahead_layer_->build_forward_graph(ctx, x);
    x = ggml_cont(ctx, x);
    for (int64_t li = 0; li < (int64_t) encoders_.size(); ++li) {
        const auto & layer = encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        x = layer->build_forward_graph(ctx, x, mask0, pos_emb0, nullptr, nullptr, nullptr, nullptr, nullptr);
        x = ggml_cont(ctx, x);
    }
    ggml_tensor * x_up = up_layer_->build_forward_graph(ctx, x);
    x_up               = ggml_cont(ctx, x_up);
    ggml_tensor * pos_emb1       = nullptr;
    ggml_tensor * mask1_valid_tb = nullptr;
    if (lengths_b != nullptr) {
        ggml_tensor * lengths_f32_b =
            (lengths_b->type == GGML_TYPE_F32) ? lengths_b : ggml_cast(ctx, lengths_b, GGML_TYPE_F32);
        ggml_tensor * lengths_up_f32_b = ggml_scale(ctx, lengths_f32_b, (float) up_stride_);
        mask1_valid_tb                 = ue_uce_make_valid_mask(ctx, lengths_up_f32_b, x_up->ne[1]);
    }
    ggml_tensor * tmp_mask_out = nullptr;
    ggml_tensor * x2           = up_embed_->build_forward_graph(ctx, x_up, mask1_valid_tb, 0, &pos_emb1, &tmp_mask_out);
    if (pos_emb1) {
        ggml_set_name(pos_emb1, "ue_uce_pos1");
    }
    x2 = ggml_cont(ctx, x2);
    for (int64_t li = 0; li < (int64_t) up_encoders_.size(); ++li) {
        const auto & layer = up_encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        x2 = layer->build_forward_graph(ctx, x2, tmp_mask_out, pos_emb1, nullptr, nullptr, nullptr, nullptr, nullptr);
        x2 = ggml_cont(ctx, x2);
    }
    if (normalize_before_) {
        x2 = ue_build_layer_norm(ctx, x2, after_norm_weight_, after_norm_bias_, 1e-5f);
        x2 = ggml_cont(ctx, x2);
    }
    if (out_masks_out) {
        *out_masks_out = tmp_mask_out;
    }
    return x2;
}
ggml_tensor * ueUpsampleConformerEncoderV2::build_forward_chunk_graph(ggml_context * ctx,
                                                                      ggml_tensor *  xs_ctb,
                                                                      bool           last_chunk,
                                                                      ggml_tensor *  cnn_cache_ctb,
                                                                      ggml_tensor *  att_cache,
                                                                      ggml_tensor ** new_cnn_cache_ctb_out,
                                                                      ggml_tensor ** new_att_cache_out) const {
    if (new_cnn_cache_ctb_out) {
        *new_cnn_cache_ctb_out = nullptr;
    }
    if (new_att_cache_out) {
        *new_att_cache_out = nullptr;
    }
    if (!ctx || !xs_ctb || !embed_ || !pre_lookahead_layer_ || !up_layer_ || !up_embed_) {
        return nullptr;
    }
    const int64_t B = xs_ctb->ne[2];
    ggml_tensor * cnn_cache1 = nullptr;
    ggml_tensor * cnn_cache2 = nullptr;
    if (cnn_cache_ctb != nullptr) {
        cnn_cache1 = ue_uce_slice_time_ctb(ctx, cnn_cache_ctb, 0, uePreLookaheadLayer::cache_t());
        cnn_cache2 = ue_uce_slice_time_ctb(ctx, cnn_cache_ctb, uePreLookaheadLayer::cache_t(), up_layer_->cache_t());
    }
    int64_t offset1 = 0;
    if (att_cache != nullptr) {
        offset1 = att_cache->ne[1] / 2;
    }
    ggml_tensor * tmp_pos = nullptr;
    ggml_tensor * x       = embed_->build_forward_graph(ctx, xs_ctb, nullptr, 0, &tmp_pos, nullptr);
    x                     = ggml_cont(ctx, x);
    if (last_chunk) {
        x = ue_uce_build_right_pad_zeros_ctb(ctx, x, pre_lookahead_len_);
    }
    ggml_tensor * new_cnn_cache1 = nullptr;
    x                            = pre_lookahead_layer_->build_forward_chunk_graph(ctx, x, cnn_cache1, &new_cnn_cache1);
    x                            = ggml_cont(ctx, x);
    const int64_t T1   = x->ne[1];
    ggml_tensor * pos1 = embed_->position_encoding(ctx, nullptr, (int32_t) (offset1 + T1));
    if (pos1) {
        ggml_set_name(pos1, "ue_uce_pos_stream1");
    }
    ggml_tensor * chunk_masks = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 0, 0, 0);
    ggml_tensor * packed_new_att_cache1 = nullptr;
    int64_t       Tk1                   = 0;
    for (int64_t li = 0; li < (int64_t) encoders_.size(); ++li) {
        const auto & layer = encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        ggml_tensor * cache_in = nullptr;
        if (att_cache != nullptr && offset1 > 0) {
            ggml_tensor * full = ue_uce_slice_att_cache_layer(ctx, att_cache, li, B);
            cache_in           = ue_uce_slice_att_cache_prefix(ctx, full, offset1);
        }
        ggml_tensor * new_cache     = nullptr;
        ggml_tensor * new_cnn_dummy = nullptr;
        x = layer->build_forward_graph(ctx, x, chunk_masks, pos1, nullptr, cache_in, nullptr, &new_cache,
                                       &new_cnn_dummy);
        x = ggml_cont(ctx, x);
        ggml_tensor * new_cache_rep = ggml_concat(ctx, new_cache, new_cache, 1);
        new_cache_rep               = ggml_cont(ctx, new_cache_rep);
        if (li == 0) {
            Tk1                   = new_cache->ne[1];
            packed_new_att_cache1 = new_cache_rep;
        } else {
            packed_new_att_cache1 = ggml_concat(ctx, packed_new_att_cache1, new_cache_rep, 3);
            packed_new_att_cache1 = ggml_cont(ctx, packed_new_att_cache1);
        }
    }
    ggml_tensor * new_cnn_cache2 = nullptr;
    ggml_tensor * x_up           = up_layer_->build_forward_chunk_graph(ctx, x, cnn_cache2, &new_cnn_cache2);
    x_up                         = ggml_cont(ctx, x_up);
    ggml_tensor * tmp_pos2 = nullptr;
    ggml_tensor * x2       = up_embed_->build_forward_graph(ctx, x_up, nullptr, 0, &tmp_pos2, nullptr);
    x2                     = ggml_cont(ctx, x2);
    const int64_t T2   = x2->ne[1];
    ggml_tensor * pos2 = embed_->position_encoding(ctx, nullptr, (int32_t) (offset1 * up_stride_ + T2));
    if (pos2) {
        ggml_set_name(pos2, "ue_uce_pos_stream2");
    }
    ggml_tensor * packed_new_att_cache2 = nullptr;
    int64_t       Tk2                   = 0;
    for (int64_t li = 0; li < (int64_t) up_encoders_.size(); ++li) {
        const auto & layer = up_encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        ggml_tensor * cache_in = nullptr;
        if (att_cache != nullptr && att_cache->ne[1] > 0) {
            const int64_t layer_idx = (int64_t) encoders_.size() + li;
            cache_in                = ue_uce_slice_att_cache_layer(ctx, att_cache, layer_idx, B);
        }
        ggml_tensor * new_cache     = nullptr;
        ggml_tensor * new_cnn_dummy = nullptr;
        x2 = layer->build_forward_graph(ctx, x2, chunk_masks, pos2, nullptr, cache_in, nullptr, &new_cache,
                                        &new_cnn_dummy);
        x2 = ggml_cont(ctx, x2);
        if (li == 0) {
            Tk2                   = new_cache->ne[1];
            packed_new_att_cache2 = new_cache;
        } else {
            packed_new_att_cache2 = ggml_concat(ctx, packed_new_att_cache2, new_cache, 3);
            packed_new_att_cache2 = ggml_cont(ctx, packed_new_att_cache2);
        }
    }
    if (normalize_before_) {
        x2 = ue_build_layer_norm(ctx, x2, after_norm_weight_, after_norm_bias_, 1e-5f);
        x2 = ggml_cont(ctx, x2);
    }
    ggml_tensor * new_att_packed = nullptr;
    if (packed_new_att_cache1 != nullptr && packed_new_att_cache2 != nullptr) {
        new_att_packed = ggml_concat(ctx, packed_new_att_cache1, packed_new_att_cache2, 3);
        new_att_packed = ggml_cont(ctx, new_att_packed);
    } else if (packed_new_att_cache1 != nullptr) {
        new_att_packed = packed_new_att_cache1;
    } else {
        new_att_packed = packed_new_att_cache2;
    }
    ggml_tensor * new_cnn_packed = ggml_concat(ctx, new_cnn_cache1, new_cnn_cache2, 1);
    new_cnn_packed               = ggml_cont(ctx, new_cnn_packed);
    if (new_att_cache_out) {
        *new_att_cache_out = new_att_packed;
    }
    if (new_cnn_cache_ctb_out) {
        *new_cnn_cache_ctb_out = new_cnn_packed;
    }
    return x2;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 释放 gguf 资源
void ue_loader_gguf_free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
// 释放 ggml 上下文
void ue_loader_gguf_free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
// 释放后端 buffer
void ue_loader_gguf_free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
}  // namespace
ueUpsampleEncoderModelLoaderGGUF::ueUpsampleEncoderModelLoaderGGUF() = default;
ueUpsampleEncoderModelLoaderGGUF::~ueUpsampleEncoderModelLoaderGGUF() {
    reset();
}
// 重置并释放旧资源
void ueUpsampleEncoderModelLoaderGGUF::reset() {
    tensors_.clear();
    ue_loader_gguf_free_backend_buffer(buf_weights_);
    buf_weights_ = nullptr;
    ue_loader_gguf_free_ggml_context(ctx_data_);
    ctx_data_ = nullptr;
    ue_loader_gguf_free_ggml_context(ctx_meta_);
    ctx_meta_ = nullptr;
    ue_loader_gguf_free_gguf_context(ctx_gguf_);
    ctx_gguf_ = nullptr;
    backend_ = nullptr;
    path_.clear();
}
// 从 gguf 加载权重
bool ueUpsampleEncoderModelLoaderGGUF::load_from_file(const std::string & gguf_path, ggml_backend_t backend) {
    reset();
    if (!backend) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: backend is null\n");
        return false;
    }
    backend_ = backend;
    path_    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf_     = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta_ = meta;
    if (!ctx_meta_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: gguf meta ctx is null: %s\n", gguf_path.c_str());
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf_);
    if (n_tensors <= 0) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf_) + gguf_get_tensor_offset(ctx_gguf_, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = (size_t) (n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data_              = ggml_init(data_params);
    if (!ctx_data_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: failed to init ctx_data\n");
        return false;
    }
    tensors_.reserve((size_t) n_tensors);
    std::vector<ggml_tensor *> to_load;
    to_load.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta_, name);
        if (!meta_tensor) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: missing meta tensor: %s\n", name);
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data_, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors_.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft     = ggml_backend_get_default_buffer_type(backend_);
    buf_weights_                        = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data_, buft);
    if (!buf_weights_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: failed to open file stream: %s\n", gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    for (ggml_tensor * t : to_load) {
        if (!t || t->name[0] == '\0') {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), (std::streamsize) nbytes);
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), (std::streamsize) nbytes);
        }
        if (!fin) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: read failed for tensor: %s\n", t->name);
            return false;
        }
        if (!ggml_backend_buft_is_host(buft)) {
            // The input scratch is reused for the next tensor. Vulkan already
            // completes pageable uploads inline, so use the synchronous API.
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
    }
    return true;
}
// 按名称获取张量
ggml_tensor * ueUpsampleEncoderModelLoaderGGUF::get_tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// 主要负责这一块的前向构图
// hifigan2 f0_predictor 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
namespace {
// Keep contiguous output rows on the same worker. For interior tiles, reuse each input
// channel across several adjacent windows before moving on to the next channel.
template <typename T, int Kernel = 0>
static void hg_im2col_1d_cpu_typed(ggml_tensor * dst, const ggml_tensor * src,
                                   int kernel, int stride, int pad_left, int dilation, int ith, int nth) {
    const int kw = Kernel ? Kernel : kernel;
    const int64_t iw = src->ne[0];
    const int64_t channels = src->ne[1];
    const int64_t ow = dst->ne[1];
    const int64_t rows = src->ne[2] * ow;
    const int64_t end = rows * (ith + 1) / nth;
    const int64_t row_size = channels * kw;
    const int64_t span = int64_t(kw - 1) * dilation;

    const char * input = static_cast<const char *>(src->data);
    auto * output = static_cast<T *>(dst->data);

    for (int64_t row = rows * ith / nth; row < end;) {
        const int64_t frame = row % ow;
        const int64_t start = frame * stride - pad_left;
        const char * batch = input + (row / ow) * src->nb[2];
        T * out = output + row * row_size;

        constexpr int tile = 4;
        if (Kernel && stride == 1 && start >= 0 && start + span + tile <= iw &&
            frame + tile <= ow && row + tile <= end) {
            for (int64_t c = 0; c < channels; ++c) {
                const T * in = reinterpret_cast<const T *>(batch + c * src->nb[1]) + start;
                T * col = out + c * kw;
                if (dilation == 1) {
                    for (int t = 0; t < tile; ++t) {
                        std::memcpy(col + t * row_size, in + t, kw * sizeof(T));
                    }
                } else {
                    for (int k = 0; k < kw; ++k) {
                        for (int t = 0; t < tile; ++t) {
                            col[t * row_size + k] = in[t + k * dilation];
                        }
                    }
                }
            }
            row += tile;
            continue;
        }

        // Padding is shared by all channels. Clamp the tap range before forming an input pointer.
        const int first = start < 0 ? std::min<int64_t>(kw, (-start + dilation - 1) / dilation) : 0;
        const int last = start < iw ? std::min<int64_t>(kw, (iw - 1 - start) / dilation + 1) : first;
        for (int64_t c = 0; c < channels; ++c) {
            const T * in = reinterpret_cast<const T *>(batch + c * src->nb[1]);
            T * col = out + c * kw;
            std::fill(col, col + first, T{});
            if (dilation == 1 && last > first) {
                std::memcpy(col + first, in + (start + first), (last - first) * sizeof(T));
            } else {
                for (int k = first; k < last; ++k) {
                    col[k] = in[start + int64_t(k) * dilation];
                }
            }
            std::fill(col + last, col + kw, T{});
        }
        ++row;
    }
}

template <typename T>
static void hg_im2col_1d_cpu_dispatch(ggml_tensor * dst, const ggml_tensor * src,
                                      int kw, int stride, int pad_left, int dilation, int ith, int nth) {
    switch (kw) {
        case 3:  hg_im2col_1d_cpu_typed<T, 3>(dst, src, kw, stride, pad_left, dilation, ith, nth); break;
        case 7:  hg_im2col_1d_cpu_typed<T, 7>(dst, src, kw, stride, pad_left, dilation, ith, nth); break;
        case 11: hg_im2col_1d_cpu_typed<T, 11>(dst, src, kw, stride, pad_left, dilation, ith, nth); break;
        default: hg_im2col_1d_cpu_typed<T>(dst, src, kw, stride, pad_left, dilation, ith, nth); break;
    }
}

static void hg_im2col_1d_cpu_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(userdata);
    const int kw = u & 0xFFu;
    const int stride = (u >> 8) & 0xFFu;
    const int pad_left = (u >> 16) & 0xFFu;
    const int dilation = (u >> 24) & 0xFFu;
    if (dst->type == GGML_TYPE_F16) {
        hg_im2col_1d_cpu_dispatch<ggml_fp16_t>(dst, dst->src[0], kw, stride, pad_left, dilation, ith, nth);
    } else {
        hg_im2col_1d_cpu_dispatch<float>(dst, dst->src[0], kw, stride, pad_left, dilation, ith, nth);
    }
}

static ggml_tensor * hg_build_conv1d_1d(ggml_context * ctx,
                                        ggml_tensor *  x_tcb,
                                        ggml_tensor *  w_kic_oc,
                                        ggml_tensor *  b_oc,
                                        int            stride,
                                        int            pad_left,
                                        int            pad_right,
                                        int            dilation,
                                        bool           use_cpu_custom_ops,
                                        ggml_tensor *  snake_alpha = nullptr,
                                        ggml_tensor *  snake_inv_alpha = nullptr,
                                        bool           promote_f32 = false) {
    if (!ctx || !x_tcb || !w_kic_oc || !b_oc || stride <= 0 || dilation <= 0 || pad_left < 0 || pad_right < 0) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 ||
        (w_kic_oc->type != GGML_TYPE_F32 && w_kic_oc->type != GGML_TYPE_F16) ||
        b_oc->type != GGML_TYPE_F32) {
        LOG_ERROR("hg_build_conv1d_1d: expected F32 input/bias and F32/F16 weight\n");
        return nullptr;
    }
    const int64_t IW   = x_tcb->ne[0];
    const int64_t Cin  = x_tcb->ne[1];
    const int64_t B    = x_tcb->ne[2];
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    if (Cinw != Cin || b_oc->ne[0] != Cout) {
        LOG_ERROR("hg_build_conv1d_1d: shape mismatch x=[%lld,%lld,%lld] w=[%lld,%lld,%lld] b=[%lld]\n",
                  (long long) IW, (long long) Cin, (long long) B,
                  (long long) K, (long long) Cinw, (long long) Cout, (long long) b_oc->ne[0]);
        return nullptr;
    }

    ggml_tensor * im2col = nullptr;
    int64_t       OW     = 0;
    const bool cpu_im2col = use_cpu_custom_ops && K >= 1 && K <= 255 &&
                            stride <= 255 && pad_left <= 255 && dilation <= 255;
    if (snake_alpha) {
        const bool fuse_cast = cpu_im2col && w_kic_oc->type == GGML_TYPE_F16;
        x_tcb = hg2_snake::hg_snake_build_graph(ctx, x_tcb, snake_alpha, use_cpu_custom_ops, fuse_cast, snake_inv_alpha);
        if (!x_tcb) {
            return nullptr;
        }
    }
    if (cpu_im2col) {
        const int64_t eff_in = IW + (int64_t) pad_left + (int64_t) pad_right;
        const int64_t k_span = (int64_t) dilation * (K - 1) + 1;
        if (eff_in < k_span) {
            return nullptr;
        }
        OW = (eff_in - k_span) / (int64_t) stride + 1;
        ggml_tensor * x_c   = ggml_is_contiguous(x_tcb) ? x_tcb : ggml_cont(ctx, x_tcb);
        ggml_tensor * x_src = x_c->type == w_kic_oc->type ? x_c : ggml_cast(ctx, x_c, w_kic_oc->type);
        ggml_tensor * args[1] = { x_src };
        const uintptr_t packed = (uintptr_t) ((uint32_t) (K & 0xFF) |
                                              ((uint32_t) (stride & 0xFF) << 8) |
                                              ((uint32_t) (pad_left & 0xFF) << 16) |
                                              ((uint32_t) (dilation & 0xFF) << 24));
        im2col = ggml_custom_4d(ctx, w_kic_oc->type, Cin * K, OW, B, 1, args, 1, hg_im2col_1d_cpu_op,
                                GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
    } else {
        ggml_tensor * x_in = x_tcb;
        int im2col_pad = 0;
        if (pad_left == pad_right) {
            im2col_pad = pad_left;
        } else {
            if (!ggml_is_contiguous(x_in)) {
                x_in = ggml_cont(ctx, x_in);
            }
            x_in       = ggml_pad_ext(ctx, x_in, pad_left, pad_right, 0, 0, 0, 0, 0, 0);
            im2col_pad = 0;
        }
        im2col = ggml_im2col(ctx, w_kic_oc, x_in, stride, 0, im2col_pad, 0, dilation, 0, false, w_kic_oc->type);
        OW     = im2col->ne[1];
    }

    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * OW);
    ggml_tensor * w_src     = ggml_is_contiguous(w_kic_oc) ? w_kic_oc : ggml_cont(ctx, w_kic_oc);
    ggml_tensor * w_2d      = ggml_reshape_2d(ctx, w_src, K * Cin, Cout);
    ggml_tensor * mm        = ggml_mul_mat(ctx, im2col_2d, w_2d);
    if (!use_cpu_custom_ops && promote_f32 && w_kic_oc->type == GGML_TYPE_F16) {
        ggml_mul_mat_set_prec(mm, GGML_PREC_F32);
    }
    ggml_tensor * y_tcb     = ggml_reshape_3d(ctx, mm, OW, Cout, B);
    ggml_tensor * b_1c1     = ggml_reshape_3d(ctx, b_oc, 1, Cout, 1);
    return ggml_add(ctx, y_tcb, b_1c1);
}
}  // namespace

static ggml_tensor * hg_f0_predictor_conv1d_pad_f32(ggml_context * ctx,
                                                    ggml_tensor *  x_tcb,
                                                    ggml_tensor *  w_kic_oc,
                                                    ggml_tensor *  b_oc,
                                                    int            pad_left,
                                                    int            pad_right,
                                                    bool           use_cpu_custom_ops,
                                                    bool           promote_f32) {
    return hg_build_conv1d_1d(ctx, x_tcb, w_kic_oc, b_oc, 1, pad_left, pad_right, 1, use_cpu_custom_ops,
                              nullptr, nullptr, promote_f32);
}
// 构建 f0 预测计算
ggml_tensor * hg2_f0_predictor::hg_f0_predictor_build_graph(ggml_context * ctx,
                                                            ggml_tensor *  x_c80_t_b,
                                                            bool           use_cpu_custom_ops,
                                                            bool           promote_f32) const {
    if (!ctx || !x_c80_t_b) {
        return nullptr;
    }
    if (!conv0_weight || !conv1_weight || !conv2_weight || !conv3_weight || !conv4_weight || !linear_weight ||
        !linear_bias) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: missing weights\n");
        return nullptr;
    }
    if (x_c80_t_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: expected x F32\n");
        return nullptr;
    }
    const int64_t Cin = x_c80_t_b->ne[0];
    const int64_t T   = x_c80_t_b->ne[1];
    const int64_t B   = x_c80_t_b->ne[2];
    if (Cin != 80) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: expected Cin=80, got %lld\n", (long long) Cin);
        return nullptr;
    }
    ggml_tensor * x_tcb = ggml_permute(ctx, x_c80_t_b, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    // CausalConvRNNF0Predictor: condnet[0] (K=4) is causal_type='right' -> pad (0, K-1=3);
    // condnet[2,4,6,8] (K=3) are causal_type='left' -> pad (K-1=2, 0).
    // Legacy ConvRNNF0Predictor: all 5 convs (K=3) use symmetric pad (1, 1).
    const int p0_l = is_causal ? 0 : (int) ((conv0_weight->ne[0] - 1) / 2);
    const int p0_r = is_causal ? (int) (conv0_weight->ne[0] - 1) : (int) ((conv0_weight->ne[0] - 1) / 2);
    ggml_tensor * h = hg_f0_predictor_conv1d_pad_f32(ctx, x_tcb, conv0_weight, conv0_bias, p0_l, p0_r,
                                                     use_cpu_custom_ops, promote_f32);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    auto run_cond = [&](ggml_tensor * in, ggml_tensor * w, ggml_tensor * b) -> ggml_tensor * {
        const int pl = is_causal ? (int) (w->ne[0] - 1) : (int) ((w->ne[0] - 1) / 2);
        const int pr = is_causal ? 0 : (int) ((w->ne[0] - 1) / 2);
        return hg_f0_predictor_conv1d_pad_f32(ctx, in, w, b, pl, pr, use_cpu_custom_ops, promote_f32);
    };
    h = run_cond(h, conv1_weight, conv1_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = run_cond(h, conv2_weight, conv2_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = run_cond(h, conv3_weight, conv3_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = run_cond(h, conv4_weight, conv4_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = ggml_cont(ctx, h);
    ggml_tensor * h_ctb = ggml_permute(ctx, h, 1, 0, 2, 3);
    h_ctb               = ggml_cont(ctx, h_ctb);
    const int64_t C     = h_ctb->ne[0];
    ggml_tensor * h_2d  = ggml_reshape_2d(ctx, h_ctb, C, T * B);
    h_2d                = ggml_cont(ctx, h_2d);
    if (linear_weight->type != GGML_TYPE_F32 || linear_weight->ne[0] != C || linear_weight->ne[1] != 1) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: linear_weight must be [C,1] (got [%lld,%lld])\n",
                     (long long) linear_weight->ne[0], (long long) linear_weight->ne[1]);
        return nullptr;
    }
    ggml_tensor * mm   = ggml_mul_mat(ctx, h_2d, linear_weight);
    ggml_tensor * y_tb = ggml_reshape_2d(ctx, mm, T, B);
    if (linear_bias->ne[0] != 1) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: linear_bias must have 1 element\n");
        return nullptr;
    }
    ggml_tensor * bias_s = ggml_reshape_4d(ctx, linear_bias, 1, 1, 1, 1);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * bias_rep = ggml_repeat(ctx, bias_s, y_tb);
    y_tb                 = ggml_add(ctx, y_tb, bias_rep);
    y_tb                 = ggml_abs(ctx, y_tb);
    y_tb                 = ggml_cont(ctx, y_tb);
    ggml_set_name(y_tb, "hg2.f0_predictor.f0_tb");
    return y_tb;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 hifigan2_model_loader_gguf 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static void hg_free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
static void hg_free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
static void hg_free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
// 重置并释放旧资源
void hg2_gguf_model_loader::hg_gguf_model_loader_reset() {
    tensors.clear();
    inv_alpha_tensors.clear();
    folded_up_tensors.clear();
    hg_free_backend_buffer(buf_folded_ups);
    buf_folded_ups = nullptr;
    hg_free_ggml_context(ctx_folded_ups);
    ctx_folded_ups = nullptr;
    hg_free_backend_buffer(buf_inv_alpha);
    buf_inv_alpha = nullptr;
    hg_free_ggml_context(ctx_inv_alpha);
    ctx_inv_alpha = nullptr;
    hg_free_backend_buffer(buf_weights);
    buf_weights = nullptr;
    hg_free_ggml_context(ctx_data);
    ctx_data = nullptr;
    hg_free_ggml_context(ctx_meta);
    ctx_meta = nullptr;
    hg_free_gguf_context(ctx_gguf);
    ctx_gguf = nullptr;
    backend             = nullptr;
    path.clear();
    is_causal           = false;
    has_causal_kv       = false;
    has_conv_pre_look_right = false;
    conv_pre_look_right = 0;
}
// 加载模型权重
bool hg2_gguf_model_loader::hg_gguf_model_loader_load_from_file(const std::string & gguf_path,
                                                                 ggml_backend_t      backend_in) {
    hg_gguf_model_loader_reset();
    if (!backend_in) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: backend is null\n");
        return false;
    }
    backend = backend_in;
    path    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta = meta;
    if (!ctx_meta) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: gguf meta ctx is null\n");
        hg_gguf_model_loader_reset();
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors <= 0) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: no tensors in gguf: %s\n", gguf_path.c_str());
        hg_gguf_model_loader_reset();
        return false;
    }
    {
        const int64_t k_causal = gguf_find_key(ctx_gguf, "hift.causal");
        if (k_causal >= 0) {
            has_causal_kv = true;
            const enum gguf_type kv_t = gguf_get_kv_type(ctx_gguf, k_causal);
            if (kv_t == GGUF_TYPE_BOOL) {
                is_causal = gguf_get_val_bool(ctx_gguf, k_causal);
            } else if (kv_t == GGUF_TYPE_INT32) {
                is_causal = gguf_get_val_i32(ctx_gguf, k_causal) != 0;
            } else if (kv_t == GGUF_TYPE_UINT32) {
                is_causal = gguf_get_val_u32(ctx_gguf, k_causal) != 0;
            }
        }
        const int64_t k_lr = gguf_find_key(ctx_gguf, "hift.conv_pre_look_right");
        if (k_lr >= 0) {
            has_conv_pre_look_right = true;
            const enum gguf_type kv_t = gguf_get_kv_type(ctx_gguf, k_lr);
            if (kv_t == GGUF_TYPE_INT32) {
                conv_pre_look_right = gguf_get_val_i32(ctx_gguf, k_lr);
            } else if (kv_t == GGUF_TYPE_UINT32) {
                conv_pre_look_right = gguf_get_val_u32(ctx_gguf, k_lr);
            } else if (kv_t == GGUF_TYPE_INT64) {
                conv_pre_look_right = gguf_get_val_i64(ctx_gguf, k_lr);
            } else {
                LOG_ERROR("invalid GGUF type for hift.conv_pre_look_right\n");
                hg_gguf_model_loader_reset();
                return false;
            }
        }
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = (size_t) (n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data               = ggml_init(data_params);
    if (!ctx_data) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: failed to init ctx_data\n");
        hg_gguf_model_loader_reset();
        return false;
    }
    std::vector<ggml_tensor *> to_load;
    tensors.reserve((size_t) n_tensors);
    to_load.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (!meta_tensor) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: missing meta tensor: %s\n", name);
            hg_gguf_model_loader_reset();
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    buf_weights                     = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data, buft);
    if (!buf_weights) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: backend weight alloc failed\n");
        hg_gguf_model_loader_reset();
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: failed to open file stream: %s\n",
                     gguf_path.c_str());
        hg_gguf_model_loader_reset();
        return false;
    }
    std::vector<uint8_t> staging;
    std::vector<std::pair<std::string, std::vector<float>>> inv_alpha_host;
    auto is_snake_alpha_name = [](const std::string & s) -> bool {
        constexpr const char * suffix = ".alpha";
        constexpr size_t suffix_len = 6;
        return s.size() > suffix_len && s.compare(s.size() - suffix_len, suffix_len, suffix) == 0;
    };
    for (ggml_tensor * t : to_load) {
        if (!t || !t->name) {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: missing offset for tensor: %s\n", t->name);
            hg_gguf_model_loader_reset();
            return false;
        }
        const size_t off = it->second;
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: seek failed for tensor: %s\n", t->name);
            hg_gguf_model_loader_reset();
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        const float * alpha_ptr = nullptr;
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), (std::streamsize) nbytes);
            alpha_ptr = reinterpret_cast<const float *>(t->data);
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), (std::streamsize) nbytes);
            alpha_ptr = reinterpret_cast<const float *>(staging.data());
        }
        if (!fin) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: read failed for tensor: %s\n", t->name);
            hg_gguf_model_loader_reset();
            return false;
        }
        if (!ggml_backend_buft_is_host(buft)) {
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
        if (t->type == GGML_TYPE_F32 && is_snake_alpha_name(t->name)) {
            const int64_t ne = ggml_nelements(t);
            std::vector<float> inv_v((size_t) ne);
            for (int64_t k = 0; k < ne; ++k) {
                inv_v[(size_t) k] = 1.0f / (alpha_ptr[k] + 1e-9f);
            }
            inv_alpha_host.emplace_back(std::string(t->name), std::move(inv_v));
        }
    }
    if (!inv_alpha_host.empty()) {
        ggml_init_params inv_params{};
        inv_params.mem_size   = (inv_alpha_host.size() + 1) * ggml_tensor_overhead();
        inv_params.mem_buffer = nullptr;
        inv_params.no_alloc   = true;
        ctx_inv_alpha         = ggml_init(inv_params);
        if (!ctx_inv_alpha) {
            LOG_ERROR("hg2_gguf_model_loader_load_from_file: failed to init ctx_inv_alpha\n");
            hg_gguf_model_loader_reset();
            return false;
        }
        std::vector<std::pair<ggml_tensor *, const std::vector<float> *>> inv_uploads;
        inv_uploads.reserve(inv_alpha_host.size());
        for (const auto & item : inv_alpha_host) {
            ggml_tensor * inv_t = ggml_new_tensor_1d(ctx_inv_alpha, GGML_TYPE_F32, (int64_t) item.second.size());
            if (!inv_t) {
                LOG_ERROR("hg2_gguf_model_loader_load_from_file: failed to allocate inv_alpha tensor\n");
                hg_gguf_model_loader_reset();
                return false;
            }
            inv_alpha_tensors.emplace(item.first, inv_t);
            inv_uploads.emplace_back(inv_t, &item.second);
        }
        buf_inv_alpha = ggml_backend_alloc_ctx_tensors_from_buft(ctx_inv_alpha, buft);
        if (!buf_inv_alpha) {
            LOG_ERROR("hg2_gguf_model_loader_load_from_file: failed to alloc buf_inv_alpha\n");
            hg_gguf_model_loader_reset();
            return false;
        }
        ggml_backend_buffer_set_usage(buf_inv_alpha, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & up : inv_uploads) {
            const size_t nb = up.second->size() * sizeof(float);
            if (ggml_backend_buft_is_host(buft)) {
                std::memcpy(up.first->data, up.second->data(), nb);
            } else {
                ggml_backend_tensor_set(up.first, up.second->data(), 0, nb);
            }
        }
    }
    // Pre-fold CausalHiFT nearest-neighbor upsample Conv1D weights into polyphase kernels.
    // Default ON; set OMNI_T2W_FOLD_CAUSAL_UPSAMPLE=0 to disable for A/B validation.
    const bool fold_ups_enabled = !omni_t2w_env_is_disabled(std::getenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE")); // ci-allow-env: CausalHiFT upsample-fold A/B kill-switch (default ON, mirrors OMNI_T2W_* toggles in token2wav-impl.cpp)
    ggml_tensor * conv_pre_w = hg_gguf_model_loader_get_tensor("conv_pre.weight");
    ggml_tensor * up0_w      = hg_gguf_model_loader_get_tensor("ups.0.weight");
    ggml_tensor * f0_conv0_w = hg_gguf_model_loader_get_tensor("f0_predictor.condnet.0.weight");
    const bool shape_is_causal =
        (conv_pre_w && conv_pre_w->ne[0] == 5) ||
        (up0_w && up0_w->ne[1] == 512) ||
        (f0_conv0_w && f0_conv0_w->ne[0] == 4);
    const bool effective_causal = has_causal_kv ? (is_causal || shape_is_causal) : shape_is_causal;
    if (fold_ups_enabled && effective_causal) {
        struct up_fold_spec {
            const char * name;
            int          scale_factor;
        };
        static constexpr up_fold_spec k_specs[3] = {
            { "ups.0.weight", hg2_hift_generator::HG2_UPSAMPLE_0 },
            { "ups.1.weight", hg2_hift_generator::HG2_UPSAMPLE_1 },
            { "ups.2.weight", hg2_hift_generator::HG2_UPSAMPLE_2 },
        };
        struct prepared_fold {
            std::string              name;
            ggml_type                type;
            int64_t                  K_eff;
            int64_t                  Cin;
            int64_t                  s_Cout;
            std::vector<float>       data_f32;
            std::vector<ggml_fp16_t> data_f16;
        };
        std::vector<prepared_fold> prepared;
        prepared.reserve(3);
        std::vector<ggml_fp16_t> tmp_src_f16;
        std::vector<float>       tmp_src_f32;
        for (const auto & spec : k_specs) {
            ggml_tensor * w = hg_gguf_model_loader_get_tensor(spec.name);
            if (!w || !ggml_is_contiguous(w) || w->ne[3] != 1 ||
                (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) ||
                w->ne[0] < 1 || w->ne[1] < 1 || w->ne[2] < 1) {
                continue;
            }
            const int64_t K    = w->ne[0];
            const int64_t Cin  = w->ne[1];
            const int64_t Cout = w->ne[2];
            const int64_t ne   = ggml_nelements(w);
            tmp_src_f32.resize((size_t) ne);
            if (w->type == GGML_TYPE_F32) {
                if (ggml_backend_buft_is_host(buft)) {
                    std::memcpy(tmp_src_f32.data(), w->data, (size_t) ne * sizeof(float));
                } else {
                    ggml_backend_tensor_get(w, tmp_src_f32.data(), 0, (size_t) ne * sizeof(float));
                }
            } else {
                tmp_src_f16.resize((size_t) ne);
                if (ggml_backend_buft_is_host(buft)) {
                    std::memcpy(tmp_src_f16.data(), w->data, (size_t) ne * sizeof(ggml_fp16_t));
                } else {
                    ggml_backend_tensor_get(w, tmp_src_f16.data(), 0, (size_t) ne * sizeof(ggml_fp16_t));
                }
                for (int64_t i = 0; i < ne; ++i) {
                    tmp_src_f32[(size_t) i] = ggml_fp16_to_fp32(tmp_src_f16[(size_t) i]);
                }
            }
            prepared_fold item{};
            item.name   = spec.name;
            item.type   = w->type;
            item.Cin    = Cin;
            item.s_Cout = (int64_t) spec.scale_factor * Cout;
            item.K_eff  = hg2_hift_generator::fold_causal_upsample_weight_f32(
                tmp_src_f32.data(), K, Cin, Cout, spec.scale_factor, item.data_f32);
            if (item.K_eff <= 0 || item.K_eff > 255) {
                continue;
            }
            if (w->type == GGML_TYPE_F16) {
                item.data_f16.resize(item.data_f32.size());
                for (size_t i = 0; i < item.data_f32.size(); ++i) {
                    item.data_f16[i] = ggml_fp32_to_fp16(item.data_f32[i]);
                }
                item.data_f32.clear();
                item.data_f32.shrink_to_fit();
            }
            prepared.push_back(std::move(item));
        }
        if (!prepared.empty()) {
            ggml_init_params fold_params{};
            fold_params.mem_size   = (prepared.size() + 1) * ggml_tensor_overhead();
            fold_params.mem_buffer = nullptr;
            fold_params.no_alloc   = true;
            ggml_context * local_ctx = ggml_init(fold_params);
            if (local_ctx) {
                std::vector<std::pair<ggml_tensor *, const prepared_fold *>> uploads;
                uploads.reserve(prepared.size());
                bool ok = true;
                for (const auto & item : prepared) {
                    ggml_tensor * ft = ggml_new_tensor_3d(local_ctx, item.type, item.K_eff, item.Cin, item.s_Cout);
                    if (!ft) {
                        ok = false;
                        break;
                    }
                    const std::string tag = item.name + ".folded";
                    ggml_set_name(ft, tag.c_str());
                    uploads.emplace_back(ft, &item);
                }
                ggml_backend_buffer_t local_buf = ok ? ggml_backend_alloc_ctx_tensors_from_buft(local_ctx, buft) : nullptr;
                if (ok && local_buf) {
                    ggml_backend_buffer_set_usage(local_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    for (const auto & up : uploads) {
                        const void * src_ptr = (up.second->type == GGML_TYPE_F16)
                                                   ? static_cast<const void *>(up.second->data_f16.data())
                                                   : static_cast<const void *>(up.second->data_f32.data());
                        const size_t nb = ggml_nbytes(up.first);
                        if (ggml_backend_buft_is_host(buft)) {
                            std::memcpy(up.first->data, src_ptr, nb);
                        } else {
                            ggml_backend_tensor_set(up.first, src_ptr, 0, nb);
                        }
                        folded_up_tensors.emplace(up.second->name, up.first);
                    }
                    ctx_folded_ups = local_ctx;
                    buf_folded_ups = local_buf;
                } else {
                    hg_free_backend_buffer(local_buf);
                    hg_free_ggml_context(local_ctx);
                }
            }
        }
    }
    if (!ggml_backend_synchronize_status(backend)) {
        LOG_ERROR("hg2_gguf_model_loader_load_from_file: backend sync failed after weight upload\n");
        hg_gguf_model_loader_reset();
        return false;
    }
    // 按名称获取张量
    return true;
}
ggml_tensor * hg2_gguf_model_loader::hg_gguf_model_loader_get_tensor(const std::string & name) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        return nullptr;
    }
    return it->second;
}
ggml_tensor * hg2_gguf_model_loader::hg_gguf_model_loader_get_inv_alpha(const std::string & name) const {
    const auto it = inv_alpha_tensors.find(name);
    if (it == inv_alpha_tensors.end()) {
        return nullptr;
    }
    return it->second;
}
ggml_tensor * hg2_gguf_model_loader::hg_gguf_model_loader_get_folded_up(const std::string & name) const {
    const auto it = folded_up_tensors.find(name);
    if (it == folded_up_tensors.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 hifigan 生成器计算
// 主要负责这一块的前向构图
// hifigan2 hift_generator 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_hift_conv1d_pad_f32(ggml_context * ctx,
                                            ggml_tensor *  x_tcb,
                                            ggml_tensor *  w_kic_oc,
                                            ggml_tensor *  b_oc,
                                            int            stride,
                                            int            pad_left,
                                            int            pad_right,
                                            int            dilation,
                                            bool           use_cpu_custom_ops = false,
                                            bool           promote_f32        = false) {
    return hg_build_conv1d_1d(ctx, x_tcb, w_kic_oc, b_oc, stride, pad_left, pad_right, dilation, use_cpu_custom_ops,
                              nullptr, nullptr, promote_f32);
}
static ggml_tensor * hg_hift_conv1d_f32(ggml_context * ctx,
                                        ggml_tensor *  x_tcb,
                                        ggml_tensor *  w_kic_oc,
                                        ggml_tensor *  b_oc,
                                        int            stride,
                                        int            padding,
                                        int            dilation,
                                        bool           use_cpu_custom_ops = false,
                                        bool           promote_f32        = false) {
    return hg_hift_conv1d_pad_f32(ctx, x_tcb, w_kic_oc, b_oc, stride, padding, padding, dilation, use_cpu_custom_ops,
                                  promote_f32);
}
int64_t hg2_hift_generator::fold_causal_upsample_weight_f32(const float *        src_kic_oc,
                                                            int64_t              K,
                                                            int64_t              Cin,
                                                            int64_t              Cout,
                                                            int                  scale_factor,
                                                            std::vector<float> & dst_keff_ic_soc) {
    if (!src_kic_oc || K <= 0 || Cin <= 0 || Cout <= 0 || scale_factor <= 1) {
        dst_keff_ic_soc.clear();
        return 0;
    }
    const int64_t s     = static_cast<int64_t>(scale_factor);
    const int64_t q_max = (K - 1 + s - 1) / s;
    const int64_t K_eff = q_max + 1;
    dst_keff_ic_soc.assign((size_t) (K_eff * Cin * s * Cout), 0.0f);
    for (int64_t co = 0; co < Cout; ++co) {
        for (int64_t c = 0; c < Cin; ++c) {
            const size_t src_base = (size_t) K * ((size_t) c + (size_t) Cin * (size_t) co);
            for (int64_t r = 0; r < s; ++r) {
                const int64_t dst_co   = r + s * co;
                const size_t  dst_base = (size_t) K_eff * ((size_t) c + (size_t) Cin * (size_t) dst_co);
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t d = (K - 1) - k;
                    // d >= 0 and 0 <= r < s => d - r + s - 1 >= 0, so C++ division equals floor.
                    const int64_t q = (d - r + s - 1) / s;
                    const int64_t j = q_max - q;
                    dst_keff_ic_soc[dst_base + (size_t) j] += src_kic_oc[src_base + (size_t) k];
                }
            }
        }
    }
    return K_eff;
}
// CausalConv1dUpsample: nearest-neighbor 1D upsample by scale_factor followed by causal left-padded Conv1d (stride=1).
// When w_folded_keff_ic_soc is provided, folds the repeat into a polyphase Conv1D on the un-repeated [T, Cin, B] input.
ggml_tensor * hg2_hift_generator::build_causal_upsample1d_graph(ggml_context * ctx,
                                                                ggml_tensor *  x_tcb,
                                                                ggml_tensor *  w_kic_oc,
                                                                ggml_tensor *  b_oc,
                                                                int            scale_factor,
                                                                bool           use_cpu_custom_ops,
                                                                bool           promote_f32,
                                                                ggml_tensor *  w_folded_keff_ic_soc) {
    if (!ctx || !x_tcb || !w_kic_oc || !b_oc || scale_factor <= 0) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 || b_oc->type != GGML_TYPE_F32) {
        LOG_ERROR("hg_hift_causal_upsample1d_f32: expected F32 input and bias\n");
        return nullptr;
    }
    const int64_t T    = x_tcb->ne[0];
    const int64_t Cin  = x_tcb->ne[1];
    const int64_t B    = x_tcb->ne[2];
    const int64_t Cout = b_oc->ne[0];
    ggml_tensor * x_c  = ggml_is_contiguous(x_tcb) ? x_tcb : ggml_cont(ctx, x_tcb);
    if (w_folded_keff_ic_soc != nullptr && scale_factor > 1 &&
        (w_folded_keff_ic_soc->type == GGML_TYPE_F32 || w_folded_keff_ic_soc->type == GGML_TYPE_F16) &&
        w_folded_keff_ic_soc->ne[0] >= 1 && w_folded_keff_ic_soc->ne[1] == Cin &&
        w_folded_keff_ic_soc->ne[2] == (int64_t) scale_factor * Cout) {
        const int64_t K_eff    = w_folded_keff_ic_soc->ne[0];
        const int     pad_left = (int) (K_eff - 1);
        const bool    cpu_im2col = use_cpu_custom_ops && K_eff <= 255 && pad_left <= 255;
        ggml_tensor * im2col = nullptr;
        if (cpu_im2col) {
            ggml_tensor * x_src   = (x_c->type == w_folded_keff_ic_soc->type) ? x_c : ggml_cast(ctx, x_c, w_folded_keff_ic_soc->type);
            ggml_tensor * args[1] = { x_src };
            const uintptr_t packed = (uintptr_t) ((uint32_t) (K_eff & 0xFF) |
                                                  (1u << 8) |
                                                  ((uint32_t) (pad_left & 0xFF) << 16) |
                                                  (1u << 24));
            im2col = ggml_custom_4d(ctx, w_folded_keff_ic_soc->type, Cin * K_eff, T, B, 1, args, 1,
                                    hg_im2col_1d_cpu_op, GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
        } else {
            ggml_tensor * x_in = pad_left > 0 ? ggml_pad_ext(ctx, x_c, pad_left, 0, 0, 0, 0, 0, 0, 0) : x_c;
            im2col = ggml_im2col(ctx, w_folded_keff_ic_soc, x_in, 1, 0, 0, 0, 1, 0, false, w_folded_keff_ic_soc->type);
        }
        ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, Cin * K_eff, B * T);
        ggml_tensor * w_src     = ggml_is_contiguous(w_folded_keff_ic_soc) ? w_folded_keff_ic_soc : ggml_cont(ctx, w_folded_keff_ic_soc);
        ggml_tensor * w_2d      = ggml_reshape_2d(ctx, w_src, Cin * K_eff, (int64_t) scale_factor * Cout);
        // Keep w_2d as src0 so ggml-cpu avoids repacking the folded weight matrix on every chunk.
        ggml_tensor * mm        = ggml_mul_mat(ctx, w_2d, im2col_2d);
        if (!use_cpu_custom_ops && promote_f32 && w_folded_keff_ic_soc->type == GGML_TYPE_F16) {
            ggml_mul_mat_set_prec(mm, GGML_PREC_F32);
        }
        ggml_tensor * y_sctb    = ggml_reshape_4d(ctx, mm, scale_factor, Cout, T, B);
        ggml_tensor * y_stcb    = ggml_cont(ctx, ggml_permute(ctx, y_sctb, 0, 2, 1, 3));
        ggml_tensor * y_tcb     = ggml_reshape_3d(ctx, y_stcb, T * (int64_t) scale_factor, Cout, B);
        ggml_tensor * b_1c1     = ggml_reshape_3d(ctx, b_oc, 1, Cout, 1);
        return ggml_add(ctx, y_tcb, b_1c1);
    }
    const int64_t K    = w_kic_oc->ne[0];
    ggml_tensor * x_up = x_c;
    if (scale_factor > 1) {
        // [T, Cin, B] -> [1, T, Cin, B] -> repeat along dim 0 -> [scale_factor, T, Cin, B] -> [T*scale_factor, Cin, B]
        ggml_tensor * x_1tcb = ggml_reshape_4d(ctx, x_c, 1, T, Cin, B);
        ggml_tensor * tmpl   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, scale_factor, T, Cin, B);
        ggml_tensor * x_rep  = ggml_repeat(ctx, x_1tcb, tmpl);
        x_up                 = ggml_reshape_3d(ctx, x_rep, T * (int64_t) scale_factor, Cin, B);
    }
    return hg_hift_conv1d_pad_f32(ctx, x_up, w_kic_oc, b_oc, 1, (int) (K - 1), 0, 1, use_cpu_custom_ops, promote_f32);
}
static ggml_tensor * hg_hift_causal_upsample1d_f32(ggml_context * ctx,
                                                   ggml_tensor *  x_tcb,
                                                   ggml_tensor *  w_kic_oc,
                                                   ggml_tensor *  b_oc,
                                                   int            scale_factor,
                                                   bool           use_cpu_custom_ops = false,
                                                   bool           promote_f32        = false,
                                                   ggml_tensor *  w_folded_keff_ic_soc = nullptr) {
    return hg2_hift_generator::build_causal_upsample1d_graph(
        ctx, x_tcb, w_kic_oc, b_oc, scale_factor, use_cpu_custom_ops, promote_f32, w_folded_keff_ic_soc);
}
static ggml_tensor * hg_hift_deconv1d_pad_f32_b1(ggml_context * ctx,
                                                            ggml_tensor *  x_tcb_b1,
                                                            ggml_tensor *  w_koc_ic_b1,
                                                            ggml_tensor *  b_oc,
                                                            int            stride,
                                                            int            padding) {
    if (!ctx || !x_tcb_b1 || !w_koc_ic_b1 || !b_oc) {
        return nullptr;
    }
    if (x_tcb_b1->type != GGML_TYPE_F32 ||
        (w_koc_ic_b1->type != GGML_TYPE_F32 && w_koc_ic_b1->type != GGML_TYPE_F16) ||
        b_oc->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: expected F32 input/bias and F32/F16 weight\n");
        return nullptr;
    }
    if (x_tcb_b1->ne[2] != 1) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: only B==1 supported\n");
        return nullptr;
    }
    const int64_t Tin  = x_tcb_b1->ne[0];
    const int64_t Cin  = x_tcb_b1->ne[1];
    const int64_t Cout = w_koc_ic_b1->ne[1];
    const int64_t Cinw = w_koc_ic_b1->ne[2];
    if (Cinw != Cin) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: Cin mismatch\n");
        return nullptr;
    }
    if (b_oc->ne[0] != Cout) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: bias mismatch\n");
        return nullptr;
    }
    ggml_tensor * x_c    = ggml_is_contiguous(x_tcb_b1) ? x_tcb_b1 : ggml_cont(ctx, x_tcb_b1);
    ggml_tensor * x_mat  = ggml_reshape_2d(ctx, x_c, Tin, Cin);
    ggml_tensor * y_full = ggml_conv_transpose_1d(ctx, w_koc_ic_b1, x_mat, stride, 0, 1);
    const int64_t L_full = y_full->ne[0];
    const int64_t L_out  = L_full - 2 * (int64_t) padding;
    if (L_out <= 0) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: invalid output length\n");
        return nullptr;
    }
    ggml_tensor * y2d     = ggml_reshape_2d(ctx, y_full, L_full, Cout);
    ggml_tensor * y_slice = ggml_view_2d(ctx, y2d, L_out, Cout, y2d->nb[1], (size_t) padding * y2d->nb[0]);
    y_slice               = ggml_cont(ctx, y_slice);
    ggml_tensor * b_1c    = ggml_reshape_2d(ctx, b_oc, 1, Cout);
    ggml_tensor * y_bias  = ggml_add(ctx, y_slice, b_1c);
    ggml_tensor * y_tcb   = ggml_reshape_3d(ctx, y_bias, L_out, Cout, 1);
    return y_tcb;
}
static ggml_tensor * hg_hift_cache_overwrite_prefix(ggml_context * ctx,
                                                            ggml_tensor *  s_t1_b,
                                                            ggml_tensor *  cache_t1_b) {
    if (!ctx || !s_t1_b || !cache_t1_b) {
        return nullptr;
    }
    const int64_t Ts = s_t1_b->ne[0];
    const int64_t Tc = cache_t1_b->ne[0];
    if (cache_t1_b->ne[1] != 1 || s_t1_b->ne[1] != 1 || cache_t1_b->ne[2] != s_t1_b->ne[2]) {
        LOG_ERROR( "hg2_hift_cache_overwrite_prefix: shape mismatch\n");
        return nullptr;
    }
    if (Tc == 0) {
        return s_t1_b;
    }
    if (Tc > Ts) {
        LOG_ERROR( "hg2_hift_cache_overwrite_prefix: Tc > Ts\n");
        return nullptr;
    }
    ggml_tensor * tail =
        ggml_view_3d(ctx, s_t1_b, Ts - Tc, 1, s_t1_b->ne[2], s_t1_b->nb[1], s_t1_b->nb[2], (size_t) Tc * s_t1_b->nb[0]);
    tail              = ggml_cont(ctx, tail);
    ggml_tensor * out = ggml_concat(ctx, cache_t1_b, tail, 0);
    out               = ggml_cont(ctx, out);
    return out;
}
bool hg2_hift_generator::build_graph_forward(ggml_context * ctx,
                                            ggml_tensor *  speech_feat_c80_t_b,
                                            ggml_tensor *  cache_source_t1_b,
                                            ggml_tensor ** out_wave_t_b,
                                            ggml_tensor ** out_source_t1_b) {
    if (!ctx || !speech_feat_c80_t_b || !cache_source_t1_b || !out_wave_t_b || !out_source_t1_b) {
        return false;
    }
    if (speech_feat_c80_t_b->type != GGML_TYPE_F32 || cache_source_t1_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift.build_graph_forward: expected F32 inputs\n");
        return false;
    }
    const int64_t B = speech_feat_c80_t_b->ne[2];
    if (B != 1) {
        LOG_ERROR( "hg2_hift.build_graph_forward: only B==1 supported for now\n");
        return false;
    }
    const bool promote_sensitive = force_f32_mulmat_prec || f16_acc_promote_sensitive;
    ggml_tensor * f0_tb = f0_pred.hg_f0_predictor_build_graph(ctx, speech_feat_c80_t_b, use_cpu_custom_ops,
                                                              promote_sensitive);
    if (!f0_tb) {
        LOG_ERROR( "hg2_hift.build_graph_forward: f0_pred failed\n");
        return false;
    }
    f0_tb = ggml_cont(ctx, f0_tb);
    const int64_t Tm       = f0_tb->ne[0];
    const int64_t T_audio  = Tm * HG2_SAMPLES_PER_MEL;
    // NEAREST 上采样：每个 f0 值重复 HG2_SAMPLES_PER_MEL 次
    // f0_tb: [Tm, B] -> [Tm, 1, B] -> repeat ne[1] -> [Tm, scale, B]
    // -> permute(1,0,2,3) -> [scale, Tm, B] -> reshape -> [T_audio, 1, B]
    const int64_t scale = HG2_SAMPLES_PER_MEL;
    ggml_tensor * f0_t1b = ggml_reshape_3d(ctx, f0_tb, Tm, 1, B);
    f0_t1b = ggml_cont(ctx, f0_t1b);
    ggml_tensor * f0_tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Tm, scale, B);
    ggml_tensor * f0_rep  = ggml_repeat(ctx, f0_t1b, f0_tmpl);
    f0_rep = ggml_cont(ctx, f0_rep);
    ggml_tensor * f0_perm = ggml_permute(ctx, f0_rep, 1, 0, 2, 3);
    f0_perm = ggml_cont(ctx, f0_perm);
    ggml_tensor * f0_t1_b = ggml_reshape_3d(ctx, f0_perm, T_audio, 1, B);
    f0_t1_b = ggml_cont(ctx, f0_t1_b);
    ggml_tensor * s_t1_b     = nullptr;
    ggml_tensor * noise_t1_b = nullptr;
    ggml_tensor * uv_t1_b    = nullptr;
    if (!source_nsf.hg_source_nsf2_build_graph(ctx, f0_t1_b, &s_t1_b, &noise_t1_b, &uv_t1_b)) {
        LOG_ERROR( "hg2_hift.build_graph_forward: source_nsf failed\n");
        return false;
    }
    (void) noise_t1_b;
    (void) uv_t1_b;
    s_t1_b = ggml_cont(ctx, s_t1_b);
    ggml_tensor * s_over = hg_hift_cache_overwrite_prefix(ctx, s_t1_b, cache_source_t1_b);
    if (!s_over) {
        LOG_ERROR( "hg2_hift.build_graph_forward: cache overwrite failed\n");
        return false;
    }
    s_over = ggml_cont(ctx, s_over);
    ggml_tensor * wave_t_b = nullptr;
    if (!build_graph_decode(ctx, speech_feat_c80_t_b, s_over, &wave_t_b)) {
        LOG_ERROR( "hg2_hift.build_graph_forward: decode failed\n");
        return false;
    }
    *out_wave_t_b    = wave_t_b;
    *out_source_t1_b = s_over;
    return true;
}
bool hg2_hift_generator::build_graph_decode(ggml_context * ctx,
                                            ggml_tensor *  speech_feat_c80_t_b,
                                            ggml_tensor *  source_t1_b,
                                            ggml_tensor ** out_wave_t_b) {
    if (!ctx || !speech_feat_c80_t_b || !source_t1_b || !out_wave_t_b) {
        return false;
    }
    if (speech_feat_c80_t_b->type != GGML_TYPE_F32 || source_t1_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift.build_graph_decode: expected F32 inputs\n");
        return false;
    }
    const int64_t B = speech_feat_c80_t_b->ne[2];
    if (B != 1 || source_t1_b->ne[2] != 1) {
        LOG_ERROR( "hg2_hift.build_graph_decode: only B==1 supported for now\n");
        return false;
    }
    if (!dsp.window || !dsp.dft_cos_t || !dsp.window_sq || !dsp.istft_ola_kernel) {
        LOG_ERROR( "hg2_hift.build_graph_decode: dsp params not initialized\n");
        return false;
    }
    if (!conv_pre_weight || !conv_pre_bias || !conv_post_weight || !conv_post_bias || !up0_weight || !up0_bias ||
        !up1_weight || !up1_bias || !up2_weight || !up2_bias || !source_down0_weight || !source_down0_bias ||
        !source_down1_weight || !source_down1_bias || !source_down2_weight || !source_down2_bias) {
        LOG_ERROR( "hg2_hift.build_graph_decode: missing weights\n");
        return false;
    }
    if (resblocks.size() != 9) {
        LOG_ERROR( "hg2_hift.build_graph_decode: expected 9 resblocks, got %zu\n",
                     resblocks.size());
        return false;
    }
    const int64_t Ts            = source_t1_b->ne[0];
    ggml_tensor * s_tb          = ggml_reshape_2d(ctx, source_t1_b, Ts, B);
    ggml_tensor * stft_real_ftb = nullptr;
    ggml_tensor * stft_imag_ftb = nullptr;
    if (!hg2_stft16::hg_stft16_build_graph(ctx, dsp, s_tb, &stft_real_ftb, &stft_imag_ftb, use_cpu_custom_ops)) {
        LOG_ERROR( "hg2_hift.build_graph_decode: stft failed\n");
        return false;
    }
    ggml_tensor * stft_real_tfb = ggml_permute(ctx, stft_real_ftb, 1, 0, 2, 3);
    ggml_tensor * stft_imag_tfb = ggml_permute(ctx, stft_imag_ftb, 1, 0, 2, 3);
    stft_real_tfb               = ggml_cont(ctx, stft_real_tfb);
    stft_imag_tfb               = ggml_cont(ctx, stft_imag_tfb);
    ggml_tensor * s_stft_tcb    = ggml_concat(ctx, stft_real_tfb, stft_imag_tfb, 1);
    s_stft_tcb                  = ggml_cont(ctx, s_stft_tcb);
    const bool promote_sensitive = force_f32_mulmat_prec || f16_acc_promote_sensitive;
    const bool promote_all       = force_f32_mulmat_prec;
    ggml_tensor * x_tcb = ggml_permute(ctx, speech_feat_c80_t_b, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    if (is_causal) {
        const int pad_r = conv_pre_look_right;
        const int pad_l = static_cast<int>(conv_pre_weight->ne[0] - 1) - pad_r;
        x_tcb = hg_hift_conv1d_pad_f32(ctx, x_tcb, conv_pre_weight, conv_pre_bias, 1, pad_l, pad_r, 1,
                                       use_cpu_custom_ops, promote_sensitive);
    } else {
        x_tcb = hg_hift_conv1d_f32(ctx, x_tcb, conv_pre_weight, conv_pre_bias, 1, 3, 1, use_cpu_custom_ops,
                                   promote_sensitive);
    }
    if (!x_tcb) {
        LOG_ERROR( "hg2_hift.build_graph_decode: conv_pre failed\n");
        return false;
    }
    x_tcb = ggml_leaky_relu(ctx, x_tcb, lrelu_slope, false);
    if (is_causal) {
        x_tcb = hg_hift_causal_upsample1d_f32(ctx, x_tcb, up0_weight, up0_bias, HG2_UPSAMPLE_0, use_cpu_custom_ops,
                                              promote_sensitive, up0_folded_weight);
    } else {
        x_tcb = hg_hift_deconv1d_pad_f32_b1(ctx, x_tcb, up0_weight, up0_bias, 8, 4);
    }
    if (!x_tcb) {
        return false;
    }
    ggml_tensor * si0 = is_causal
                            ? hg_hift_conv1d_pad_f32(ctx, s_stft_tcb, source_down0_weight, source_down0_bias, 15, 14, 0, 1, use_cpu_custom_ops, promote_all)
                            : hg_hift_conv1d_f32(ctx, s_stft_tcb, source_down0_weight, source_down0_bias, 15, 7, 1, use_cpu_custom_ops, promote_all);
    if (!si0) {
        return false;
    }
    si0 = source_rb0.hg_resblock_build_graph(ctx, si0, use_cpu_custom_ops, promote_all);
    if (!si0) {
        return false;
    }
    x_tcb = ggml_add(ctx, x_tcb, si0);
    ggml_tensor * xs0 = nullptr;
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * y = resblocks[(size_t) (0 * 3 + j)].hg_resblock_build_graph(ctx, x_tcb, use_cpu_custom_ops, promote_all);
        if (!y) {
            return false;
        }
        xs0 = (xs0 == nullptr) ? y : ggml_add(ctx, xs0, y);
    }
    x_tcb = ggml_scale(ctx, xs0, 1.0f / 3.0f);
    x_tcb = ggml_leaky_relu(ctx, x_tcb, lrelu_slope, false);
    if (is_causal) {
        x_tcb = hg_hift_causal_upsample1d_f32(ctx, x_tcb, up1_weight, up1_bias, HG2_UPSAMPLE_1, use_cpu_custom_ops, promote_all, up1_folded_weight);
    } else {
        x_tcb = hg_hift_deconv1d_pad_f32_b1(ctx, x_tcb, up1_weight, up1_bias, 5, 3);
    }
    if (!x_tcb) {
        return false;
    }
    ggml_tensor * si1 = is_causal
                            ? hg_hift_conv1d_pad_f32(ctx, s_stft_tcb, source_down1_weight, source_down1_bias, 3, 2, 0, 1, use_cpu_custom_ops, promote_all)
                            : hg_hift_conv1d_f32(ctx, s_stft_tcb, source_down1_weight, source_down1_bias, 3, 1, 1, use_cpu_custom_ops, promote_all);
    if (!si1) {
        return false;
    }
    si1 = source_rb1.hg_resblock_build_graph(ctx, si1, use_cpu_custom_ops, promote_all);
    if (!si1) {
        return false;
    }
    x_tcb = ggml_add(ctx, x_tcb, si1);
    ggml_tensor * xs1 = nullptr;
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * y = resblocks[(size_t) (1 * 3 + j)].hg_resblock_build_graph(ctx, x_tcb, use_cpu_custom_ops, promote_all);
        if (!y) {
            return false;
        }
        xs1 = (xs1 == nullptr) ? y : ggml_add(ctx, xs1, y);
    }
    x_tcb = ggml_scale(ctx, xs1, 1.0f / 3.0f);
    x_tcb = ggml_leaky_relu(ctx, x_tcb, lrelu_slope, false);
    if (is_causal) {
        x_tcb = hg_hift_causal_upsample1d_f32(ctx, x_tcb, up2_weight, up2_bias, HG2_UPSAMPLE_2, use_cpu_custom_ops, promote_all, up2_folded_weight);
    } else {
        x_tcb = hg_hift_deconv1d_pad_f32_b1(ctx, x_tcb, up2_weight, up2_bias, 3, 2);
    }
    if (!x_tcb) {
        return false;
    }
    x_tcb = hg2_ops::hg_ops_reflect_pad_left_1(ctx, x_tcb);
    if (!x_tcb) {
        return false;
    }
    ggml_tensor * si2 = hg_hift_conv1d_f32(ctx, s_stft_tcb, source_down2_weight, source_down2_bias, 1, 0, 1, use_cpu_custom_ops, promote_all);
    if (!si2) {
        return false;
    }
    si2 = source_rb2.hg_resblock_build_graph(ctx, si2, use_cpu_custom_ops, promote_all);
    if (!si2) {
        return false;
    }
    x_tcb = ggml_add(ctx, x_tcb, si2);
    ggml_tensor * xs2 = nullptr;
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * y = resblocks[(size_t) (2 * 3 + j)].hg_resblock_build_graph(ctx, x_tcb, use_cpu_custom_ops, promote_all);
        if (!y) {
            return false;
        }
        xs2 = (xs2 == nullptr) ? y : ggml_add(ctx, xs2, y);
    }
    x_tcb = ggml_scale(ctx, xs2, 1.0f / 3.0f);
    x_tcb = ggml_leaky_relu(ctx, x_tcb, 0.01f, false);
    ggml_tensor * post_tcb = is_causal
                                 ? hg_hift_conv1d_pad_f32(ctx, x_tcb, conv_post_weight, conv_post_bias, 1,
                                                          (int) (conv_post_weight->ne[0] - 1), 0, 1, use_cpu_custom_ops,
                                                          promote_sensitive)
                                 : hg_hift_conv1d_f32(ctx, x_tcb, conv_post_weight, conv_post_bias, 1, 3, 1,
                                                      use_cpu_custom_ops, promote_sensitive);
    if (!post_tcb) {
        return false;
    }
    const int64_t TT    = post_tcb->ne[0];
    const int64_t Cpost = post_tcb->ne[1];
    if (Cpost != 18) {
        LOG_ERROR( "hg2_hift.build_graph_decode: conv_post expected 18 channels, got %lld\n",
                     (long long) Cpost);
        return false;
    }
    ggml_tensor * mag_tfb = ggml_view_3d(ctx, post_tcb, TT, HG2_F, B, post_tcb->nb[1], post_tcb->nb[2], 0);
    ggml_tensor * raw_phase_tfb =
        ggml_view_3d(ctx, post_tcb, TT, HG2_F, B, post_tcb->nb[1], post_tcb->nb[2], post_tcb->nb[1] * (size_t) HG2_F);
    mag_tfb       = ggml_cont(ctx, mag_tfb);
    raw_phase_tfb = ggml_cont(ctx, raw_phase_tfb);
    ggml_tensor * magnitude = ggml_exp(ctx, mag_tfb);
    magnitude               = ggml_clamp(ctx, magnitude, -1e30f, 1e2f);
    ggml_tensor * phase = ggml_sin(ctx, raw_phase_tfb);
    ggml_tensor * cos_p         = ggml_cos(ctx, phase);
    ggml_tensor * sin_p         = ggml_sin(ctx, phase);
    ggml_tensor * ifft_real_tfb = ggml_mul(ctx, magnitude, cos_p);
    ggml_tensor * ifft_imag_tfb = ggml_mul(ctx, magnitude, sin_p);
    ggml_tensor * real_ftb = ggml_permute(ctx, ifft_real_tfb, 1, 0, 2, 3);
    ggml_tensor * imag_ftb = ggml_permute(ctx, ifft_imag_tfb, 1, 0, 2, 3);
    real_ftb               = ggml_cont(ctx, real_ftb);
    imag_ftb               = ggml_cont(ctx, imag_ftb);
    ggml_tensor * wave_tb = nullptr;
    if (!hg2_istft16::hg_istft16_build_graph(ctx, dsp, real_ftb, imag_ftb, &wave_tb, use_cpu_custom_ops)) {
        LOG_ERROR( "hg2_hift.build_graph_decode: istft failed\n");
        return false;
    }
    wave_tb = ggml_clamp(ctx, wave_tb, -audio_limit, audio_limit);
    *out_wave_t_b = wave_tb;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 istft 计算
// hifigan2 istft16 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 检查 repeat 维度是否可广播
static ggml_tensor * hg_istft16_repeat_checked(ggml_context * ctx,
                                                ggml_tensor *  a,
                                                ggml_tensor *  like,
                                                const char *   what) {
    if (!ggml_can_repeat(a, like)) {
        LOG_ERROR(
            "hg2_istft16_repeat_checked(%s): cannot repeat a[%lld,%lld,%lld,%lld] to like[%lld,%lld,%lld,%lld]\n", what,
            (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
            (long long) like->ne[0], (long long) like->ne[1], (long long) like->ne[2], (long long) like->ne[3]);
        return nullptr;
    }
    return ggml_repeat(ctx, a, like);
}
// Fused multi-threaded CPU iSTFT16 (N_FFT=16, HOP=4, PAD=8, F=9, B=1).
// Partitions the trimmed output into disjoint 4-sample groups across threads so
// each frame's 16-point windowed IRFFT is computed once per thread slice with zero
// write contention and deterministic accumulation order across thread counts.
static void hg_istft16_cpu_op(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    constexpr int64_t N   = hg2_stft16_params::HG2_N_FFT;
    constexpr int64_t HOP = hg2_stft16_params::HG2_HOP;
    constexpr int64_t PAD = hg2_stft16_params::HG2_PAD;
    constexpr int64_t F   = hg2_stft16_params::HG2_F;

    const ggml_tensor * real_t = dst->src[0];
    const ggml_tensor * imag_t = dst->src[1];
    const auto * real_data     = static_cast<const float *>(real_t->data);
    const auto * imag_data     = static_cast<const float *>(imag_t->data);
    const auto * window        = static_cast<const float *>(dst->src[2]->data);
    const auto * window_sq     = static_cast<const float *>(dst->src[3]->data);
    const auto * dft_cos_t     = static_cast<const float *>(dst->src[4]->data);
    const auto * dft_sin_t     = static_cast<const float *>(dst->src[5]->data);
    const auto * nyq_sign      = static_cast<const float *>(dst->src[6]->data);
    auto *       out           = static_cast<float *>(dst->data);

    const int64_t TT       = real_t->ne[1];
    const int64_t T_trim   = dst->ne[0];
    const int64_t n_groups = T_trim / HOP;

    const int64_t g0 = (n_groups * ith) / nth;
    const int64_t g1 = (n_groups * (ith + 1)) / nth;
    if (g0 >= g1) {
        return;
    }

    const int64_t i_start = g0 * HOP;
    const int64_t i_end   = g1 * HOP;
    std::memset(out + i_start, 0, static_cast<size_t>(i_end - i_start) * sizeof(float));

    // Pre-fold (1/N) * window[r], Nyquist sign, and 2x mid-band scaling into
    // 16-wide row tables (1 KiB total, stays in L1).
    alignas(64) float w_re[F][N];
    alignas(64) float w_im[F - 2][N];
    constexpr float inv_n     = 1.0f / static_cast<float>(N);
    constexpr float two_inv_n = 2.0f / static_cast<float>(N);
    for (int r = 0; r < N; ++r) {
        const float w_scaled = window[r] * inv_n;
        const float w_mid    = window[r] * two_inv_n;
        w_re[0][r]           = w_scaled;
        w_re[F - 1][r]       = nyq_sign[r] * w_scaled;
        for (int k = 1; k < F - 1; ++k) {
            w_re[k][r]     =  dft_cos_t[r + N * k] * w_mid;
            w_im[k - 1][r] = -dft_sin_t[r + N * k] * w_mid;
        }
    }

    // Frames whose trimmed support [4*t - PAD, 4*t - PAD + N) overlaps [i_start, i_end).
    const int64_t t_begin = std::max<int64_t>(0, g0 - 1);
    const int64_t t_end   = std::min<int64_t>(TT, g1 + 2);

    for (int64_t t = t_begin; t < t_end; ++t) {
        const float * xr = real_data + t * F;
        const float * xi = imag_data + t * F;
        alignas(64) float buf[N];

#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t acc0 = vmulq_n_f32(vld1q_f32(&w_re[0][0]),  xr[0]);
        float32x4_t acc1 = vmulq_n_f32(vld1q_f32(&w_re[0][4]),  xr[0]);
        float32x4_t acc2 = vmulq_n_f32(vld1q_f32(&w_re[0][8]),  xr[0]);
        float32x4_t acc3 = vmulq_n_f32(vld1q_f32(&w_re[0][12]), xr[0]);

        acc0 = vfmaq_n_f32(acc0, vld1q_f32(&w_re[F - 1][0]),  xr[F - 1]);
        acc1 = vfmaq_n_f32(acc1, vld1q_f32(&w_re[F - 1][4]),  xr[F - 1]);
        acc2 = vfmaq_n_f32(acc2, vld1q_f32(&w_re[F - 1][8]),  xr[F - 1]);
        acc3 = vfmaq_n_f32(acc3, vld1q_f32(&w_re[F - 1][12]), xr[F - 1]);

        for (int k = 1; k < F - 1; ++k) {
            const float rk = xr[k];
            const float ik = xi[k];
            acc0 = vfmaq_n_f32(acc0, vld1q_f32(&w_re[k][0]),  rk);
            acc1 = vfmaq_n_f32(acc1, vld1q_f32(&w_re[k][4]),  rk);
            acc2 = vfmaq_n_f32(acc2, vld1q_f32(&w_re[k][8]),  rk);
            acc3 = vfmaq_n_f32(acc3, vld1q_f32(&w_re[k][12]), rk);

            acc0 = vfmaq_n_f32(acc0, vld1q_f32(&w_im[k - 1][0]),  ik);
            acc1 = vfmaq_n_f32(acc1, vld1q_f32(&w_im[k - 1][4]),  ik);
            acc2 = vfmaq_n_f32(acc2, vld1q_f32(&w_im[k - 1][8]),  ik);
            acc3 = vfmaq_n_f32(acc3, vld1q_f32(&w_im[k - 1][12]), ik);
        }

        const int64_t base = t * HOP - PAD;
        if (base >= i_start && base + N <= i_end) {
            float * dst_p = out + base;
            vst1q_f32(dst_p + 0,  vaddq_f32(vld1q_f32(dst_p + 0),  acc0));
            vst1q_f32(dst_p + 4,  vaddq_f32(vld1q_f32(dst_p + 4),  acc1));
            vst1q_f32(dst_p + 8,  vaddq_f32(vld1q_f32(dst_p + 8),  acc2));
            vst1q_f32(dst_p + 12, vaddq_f32(vld1q_f32(dst_p + 12), acc3));
            continue;
        }
        vst1q_f32(&buf[0],  acc0);
        vst1q_f32(&buf[4],  acc1);
        vst1q_f32(&buf[8],  acc2);
        vst1q_f32(&buf[12], acc3);
#else
        const float r0   = xr[0];
        const float rnyq = xr[F - 1];
        for (int r = 0; r < N; ++r) {
            buf[r] = r0 * w_re[0][r] + rnyq * w_re[F - 1][r];
        }
        for (int k = 1; k < F - 1; ++k) {
            const float rk = xr[k];
            const float ik = xi[k];
            for (int r = 0; r < N; ++r) {
                buf[r] += rk * w_re[k][r] + ik * w_im[k - 1][r];
            }
        }
        const int64_t base = t * HOP - PAD;
        if (base >= i_start && base + N <= i_end) {
            float * dst_p = out + base;
            for (int r = 0; r < N; ++r) {
                dst_p[r] += buf[r];
            }
            continue;
        }
#endif
        const int r_begin = (base < i_start) ? static_cast<int>(i_start - base) : 0;
        const int r_end   = (base + N > i_end) ? static_cast<int>(i_end - base) : static_cast<int>(N);
        for (int r = r_begin; r < r_end; ++r) {
            out[base + r] += buf[r];
        }
    }

    // Window-squared overlap-add normalization.
    // All interior samples i in [HOP, T_trim - HOP) have full 4-frame overlap.
    float inv_wsum_inner[HOP];
    for (int rem = 0; rem < HOP; ++rem) {
        const float s = window_sq[rem] + window_sq[rem + HOP] + window_sq[rem + 2 * HOP] + window_sq[rem + 3 * HOP];
        inv_wsum_inner[rem] = 1.0f / std::max(s, 1e-8f);
    }

    const int64_t left_end    = std::min(i_end, std::min<int64_t>(HOP, T_trim));
    const int64_t inner_begin = std::max(i_start, left_end);
    const int64_t inner_end   = std::max(inner_begin, std::min(i_end, T_trim - HOP));

    auto normalize_boundary = [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t p      = i + PAD;
            const int64_t t_lo   = std::max<int64_t>(0, (p - (N - 1) + HOP - 1) / HOP);
            const int64_t t_hi   = std::min<int64_t>(TT - 1, p / HOP);
            float         wsum   = 0.0f;
            for (int64_t t = t_lo; t <= t_hi; ++t) {
                wsum += window_sq[p - t * HOP];
            }
            out[i] /= std::max(wsum, 1e-8f);
        }
    };

    if (i_start < left_end) {
        normalize_boundary(i_start, left_end);
    }
    if (inner_begin < inner_end) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t v_inv = vld1q_f32(inv_wsum_inner);
        for (int64_t i = inner_begin; i < inner_end; i += HOP) {
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), v_inv));
        }
#else
        for (int64_t i = inner_begin; i < inner_end; i += HOP) {
            out[i + 0] *= inv_wsum_inner[0];
            out[i + 1] *= inv_wsum_inner[1];
            out[i + 2] *= inv_wsum_inner[2];
            out[i + 3] *= inv_wsum_inner[3];
        }
#endif
    }
    if (inner_end < i_end) {
        normalize_boundary(inner_end, i_end);
    }
}

// 构建 istft 计算
bool hg2_istft16::hg_istft16_build_graph(ggml_context *            ctx,
                                          const hg2_stft16_params & params,
                                          ggml_tensor *             real_ftb,
                                          ggml_tensor *             imag_ftb,
                                          ggml_tensor **            out_y_tb,
                                          bool                      use_cpu_custom_ops) {
    if (!ctx || !real_ftb || !imag_ftb || !out_y_tb) {
        return false;
    }
    if (real_ftb->type != GGML_TYPE_F32 || imag_ftb->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_istft16_build_graph: expected F32 inputs\n");
        return false;
    }
    if (!params.window || !params.window_sq || !params.dft_cos_t || !params.dft_sin_t || !params.nyq_sign) {
        LOG_ERROR( "hg2_istft16_build_graph: params not initialized\n");
        return false;
    }
    if (!params.istft_ola_kernel) {
        LOG_ERROR( "hg2_istft16_build_graph: missing istft_ola_kernel const\n");
        return false;
    }
    const int64_t F  = real_ftb->ne[0];
    const int64_t TT = real_ftb->ne[1];
    const int64_t B  = real_ftb->ne[2];
    if (imag_ftb->ne[0] != F || imag_ftb->ne[1] != TT || imag_ftb->ne[2] != B) {
        LOG_ERROR( "hg2_istft16_build_graph: real/imag shape mismatch\n");
        return false;
    }
    if (F != hg2_stft16_params::HG2_F) {
        LOG_ERROR( "hg2_istft16_build_graph: expected F=%d, got %lld\n", hg2_stft16_params::HG2_F,
                     (long long) F);
        return false;
    }
    if (B != 1) {
        LOG_ERROR( "hg2_istft16_build_graph: only B==1 is supported for now, got B=%lld\n", (long long) B);
        return false;
    }
    if (use_cpu_custom_ops) {
        const int64_t out_len = (TT - 1) * (int64_t) hg2_stft16_params::HG2_HOP + (int64_t) hg2_stft16_params::HG2_N_FFT;
        const int64_t trim    = 2 * (int64_t) hg2_stft16_params::HG2_PAD;
        if (out_len <= trim) {
            LOG_ERROR( "hg2_istft16_build_graph: output too short to trim\n");
            return false;
        }
        const int64_t T_trim = out_len - trim;
        ggml_tensor * xr_cont = ggml_is_contiguous(real_ftb) ? real_ftb : ggml_cont(ctx, real_ftb);
        ggml_tensor * xi_cont = ggml_is_contiguous(imag_ftb) ? imag_ftb : ggml_cont(ctx, imag_ftb);
        ggml_tensor * args[]  = {
            xr_cont, xi_cont, params.window, params.window_sq, params.dft_cos_t, params.dft_sin_t, params.nyq_sign
        };
        ggml_tensor * y_trim = ggml_custom_4d(ctx, GGML_TYPE_F32, T_trim, 1, 1, 1, args, 7,
                                              hg_istft16_cpu_op, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(y_trim, "hg2.istft16.y_tb");
        *out_y_tb = y_trim;
        return true;
    }
    ggml_tensor * xr_ft = real_ftb;
    ggml_tensor * xi_ft = imag_ftb;
    // 转成 TF 布局，方便按频段切片
    ggml_tensor * xr_tf = ggml_transpose(ctx, xr_ft);
    ggml_tensor * xi_tf = ggml_transpose(ctx, xi_ft);
    xr_tf               = ggml_cont(ctx, xr_tf);
    xi_tf               = ggml_cont(ctx, xi_tf);
    // 拆出 DC、Nyquist 和中间频段
    ggml_tensor * x0_t1 = ggml_view_2d(ctx, xr_tf, TT, 1, xr_tf->nb[1], 0);
    ggml_tensor * xnyq_t1 =
        ggml_view_2d(ctx, xr_tf, TT, 1, xr_tf->nb[1], xr_tf->nb[1] * (size_t) (hg2_stft16_params::HG2_F - 1));
    ggml_tensor * xr_mid_t7 =
        ggml_view_2d(ctx, xr_tf, TT, hg2_stft16_params::HG2_F - 2, xr_tf->nb[1], xr_tf->nb[1] * (size_t) 1);
    ggml_tensor * xi_mid_t7 =
        ggml_view_2d(ctx, xi_tf, TT, hg2_stft16_params::HG2_F - 2, xi_tf->nb[1], xi_tf->nb[1] * (size_t) 1);
    xr_mid_t7 = ggml_cont(ctx, xr_mid_t7);
    xi_mid_t7 = ggml_cont(ctx, xi_mid_t7);
    // 取 DFT 表的中频部分
    ggml_tensor * cos_mid_n7 =
        ggml_view_2d(ctx, params.dft_cos_t, hg2_stft16_params::HG2_N_FFT, hg2_stft16_params::HG2_F - 2,
                     params.dft_cos_t->nb[1], params.dft_cos_t->nb[1] * (size_t) 1);
    ggml_tensor * sin_mid_n7 =
        ggml_view_2d(ctx, params.dft_sin_t, hg2_stft16_params::HG2_N_FFT, hg2_stft16_params::HG2_F - 2,
                     params.dft_sin_t->nb[1], params.dft_sin_t->nb[1] * (size_t) 1);
    ggml_tensor * cos_mid_7n = ggml_transpose(ctx, cos_mid_n7);
    ggml_tensor * sin_mid_7n = ggml_transpose(ctx, sin_mid_n7);
    cos_mid_7n               = ggml_cont(ctx, cos_mid_7n);
    sin_mid_7n               = ggml_cont(ctx, sin_mid_7n);
    ggml_tensor * xr_mid_7t = ggml_transpose(ctx, xr_mid_t7);
    ggml_tensor * xi_mid_7t = ggml_transpose(ctx, xi_mid_t7);
    xr_mid_7t               = ggml_cont(ctx, xr_mid_7t);
    xi_mid_7t               = ggml_cont(ctx, xi_mid_7t);
    // 中频按 cos/sin 重建到时域并求和
    ggml_tensor * mm_cos_Tn = ggml_mul_mat(ctx, xr_mid_7t, cos_mid_7n);
    ggml_tensor * mm_sin_Tn = ggml_mul_mat(ctx, xi_mid_7t, sin_mid_7n);
    ggml_tensor * sum_k_Tn  = ggml_sub(ctx, mm_cos_Tn, mm_sin_Tn);
    sum_k_Tn                = ggml_cont(ctx, sum_k_Tn);
    ggml_tensor * x0_Tn   = hg_istft16_repeat_checked(ctx, x0_t1, sum_k_Tn, "x0");
    ggml_tensor * xnyq_Tn = hg_istft16_repeat_checked(ctx, xnyq_t1, sum_k_Tn, "xnyq");
    if (!x0_Tn || !xnyq_Tn) {
        return false;
    }
    // 带符号翻转
    ggml_tensor * nyq_n1 = ggml_reshape_2d(ctx, params.nyq_sign, hg2_stft16_params::HG2_N_FFT, 1);
    ggml_tensor * nyq_1n = ggml_transpose(ctx, nyq_n1);
    nyq_1n               = ggml_cont(ctx, nyq_1n);
    ggml_tensor * nyq_Tn = hg_istft16_repeat_checked(ctx, nyq_1n, sum_k_Tn, "nyq_sign");
    if (!nyq_Tn) {
        return false;
    }
    ggml_tensor * win_n1 = ggml_reshape_2d(ctx, params.window, hg2_stft16_params::HG2_N_FFT, 1);
    ggml_tensor * win_1n = ggml_transpose(ctx, win_n1);
    win_1n               = ggml_cont(ctx, win_1n);
    ggml_tensor * win_Tn = hg_istft16_repeat_checked(ctx, win_1n, sum_k_Tn, "window");
    if (!win_Tn) {
        return false;
    }
    // 合成时域帧：DC + Nyq + 2 * 中频
    ggml_tensor * term_nyq = ggml_mul(ctx, xnyq_Tn, nyq_Tn);
    ggml_tensor * term_k   = ggml_scale(ctx, sum_k_Tn, 2.0f);
    ggml_tensor * time_Tn  = ggml_add(ctx, x0_Tn, term_nyq);
    time_Tn                = ggml_add(ctx, time_Tn, term_k);
    time_Tn                = ggml_scale(ctx, time_Tn, 1.0f / float(hg2_stft16_params::HG2_N_FFT));
    // 乘窗后做 overlap-add
    time_Tn = ggml_mul(ctx, time_Tn, win_Tn);
    time_Tn = ggml_cont(ctx, time_Tn);
    ggml_tensor * y_t1b1 =
        ggml_conv_transpose_1d(ctx, params.istft_ola_kernel, time_Tn, hg2_stft16_params::HG2_HOP, 0, 1);
    y_t1b1 = ggml_cont(ctx, y_t1b1);
    // 用窗平方的 overlap-add 做归一化
    ggml_tensor * wsq_n1   = ggml_reshape_2d(ctx, params.window_sq, hg2_stft16_params::HG2_N_FFT, 1);
    ggml_tensor * dummy_nT = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hg2_stft16_params::HG2_N_FFT, TT);
    ggml_tensor * wsq_nT   = hg_istft16_repeat_checked(ctx, wsq_n1, dummy_nT, "window_sq_repeat");
    if (!wsq_nT) {
        return false;
    }
    ggml_tensor * wsq_Tn = ggml_transpose(ctx, wsq_nT);
    wsq_Tn               = ggml_cont(ctx, wsq_Tn);
    ggml_tensor * wsum_t1b1 =
        ggml_conv_transpose_1d(ctx, params.istft_ola_kernel, wsq_Tn, hg2_stft16_params::HG2_HOP, 0, 1);
    wsum_t1b1 = ggml_cont(ctx, wsum_t1b1);
    ggml_tensor * wsum_clamped = ggml_clamp(ctx, wsum_t1b1, 1e-8f, 1e30f);
    ggml_tensor * y_norm       = ggml_div(ctx, y_t1b1, wsum_clamped);
    y_norm                     = ggml_cont(ctx, y_norm);
    // 去掉 stft pad 对应的首尾样本
    const int64_t out_len = y_norm->ne[0];
    const int64_t trim    = 2 * (int64_t) hg2_stft16_params::HG2_PAD;
    if (out_len <= trim) {
        LOG_ERROR( "hg2_istft16_build_graph: output too short to trim\n");
        return false;
    }
    const int64_t T_trim = out_len - trim;
    ggml_tensor * y_outlen_1 = ggml_reshape_2d(ctx, y_norm, out_len, 1);
    ggml_tensor * y_trim     = ggml_view_2d(ctx, y_outlen_1, T_trim, 1, y_outlen_1->nb[1],
                                            (size_t) hg2_stft16_params::HG2_PAD * y_outlen_1->nb[0]);
    y_trim                   = ggml_cont(ctx, y_trim);
    ggml_set_name(y_trim, "hg2.istft16.y_tb");
    *out_y_tb = y_trim;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 model_loader 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_model_req_tensor(const hg2_gguf_model_loader & loader, const std::string & name) {
    ggml_tensor * t = loader.hg_gguf_model_loader_get_tensor(name);
    if (!t) {
        LOG_ERROR( "hg2_model_bind_from_loader: missing tensor: %s\n", name.c_str());
    }
    return t;
}
static void hg_model_init_resblock_struct(hg2_resblock & rb,
                                           int64_t        channels,
                                           int32_t        kernel_size,
                                           const int32_t  dils_135[3],
                                           bool           is_causal) {
    rb.convs1.resize(3);
    rb.convs2.resize(3);
    rb.activations1_alpha.resize(3);
    rb.activations2_alpha.resize(3);
    rb.activations1_inv_alpha.assign(3, nullptr);
    rb.activations2_inv_alpha.assign(3, nullptr);
    for (int i = 0; i < 3; ++i) {
        rb.convs1[(size_t) i].kernel_size   = kernel_size;
        rb.convs1[(size_t) i].dilation      = dils_135[i];
        rb.convs1[(size_t) i].padding       = is_causal ? (kernel_size - 1) * dils_135[i]
                                                        : hg2_ops::hg_ops_get_padding(kernel_size, dils_135[i]);
        rb.convs1[(size_t) i].is_causal     = is_causal;
        rb.convs1[(size_t) i].weight_kic_oc = nullptr;
        rb.convs1[(size_t) i].bias_oc       = nullptr;
        rb.convs2[(size_t) i].kernel_size   = kernel_size;
        rb.convs2[(size_t) i].dilation      = 1;
        rb.convs2[(size_t) i].padding       = is_causal ? (kernel_size - 1)
                                                        : hg2_ops::hg_ops_get_padding(kernel_size, 1);
        rb.convs2[(size_t) i].is_causal     = is_causal;
        rb.convs2[(size_t) i].weight_kic_oc = nullptr;
        rb.convs2[(size_t) i].bias_oc       = nullptr;
        rb.activations1_alpha[(size_t) i] = nullptr;
        rb.activations2_alpha[(size_t) i] = nullptr;
    }
    (void) channels;
}
// 绑定权重到模型结构
static bool hg_bind_resblock(hg2_resblock &                rb,
                                                const hg2_gguf_model_loader & loader,
                                                const std::string &           prefix) {
    for (int i = 0; i < 3; ++i) {
        rb.convs1[(size_t) i].weight_kic_oc =
            hg_model_req_tensor(loader, prefix + ".convs1." + std::to_string(i) + ".weight");
        rb.convs1[(size_t) i].bias_oc = hg_model_req_tensor(loader, prefix + ".convs1." + std::to_string(i) + ".bias");
        rb.convs2[(size_t) i].weight_kic_oc =
            hg_model_req_tensor(loader, prefix + ".convs2." + std::to_string(i) + ".weight");
        rb.convs2[(size_t) i].bias_oc = hg_model_req_tensor(loader, prefix + ".convs2." + std::to_string(i) + ".bias");
        const std::string a1_name = prefix + ".activations1." + std::to_string(i) + ".alpha";
        const std::string a2_name = prefix + ".activations2." + std::to_string(i) + ".alpha";
        rb.activations1_alpha[(size_t) i]     = hg_model_req_tensor(loader, a1_name);
        rb.activations2_alpha[(size_t) i]     = hg_model_req_tensor(loader, a2_name);
        rb.activations1_inv_alpha[(size_t) i] = loader.hg_gguf_model_loader_get_inv_alpha(a1_name);
        rb.activations2_inv_alpha[(size_t) i] = loader.hg_gguf_model_loader_get_inv_alpha(a2_name);
    }
    for (int i = 0; i < 3; ++i) {
        if (!rb.convs1[(size_t) i].weight_kic_oc || !rb.convs1[(size_t) i].bias_oc ||
            !rb.convs2[(size_t) i].weight_kic_oc || !rb.convs2[(size_t) i].bias_oc ||
            !rb.activations1_alpha[(size_t) i] || !rb.activations2_alpha[(size_t) i]) {
            return false;
        }
    }
    return true;
}
// 绑定权重到模型结构
bool hg2_model::hg_model_bind_from_loader(const hg2_gguf_model_loader & loader) {
    gen.f0_pred.conv0_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.0.weight");
    gen.f0_pred.conv0_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.0.bias");
    gen.f0_pred.conv1_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.2.weight");
    gen.f0_pred.conv1_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.2.bias");
    gen.f0_pred.conv2_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.4.weight");
    gen.f0_pred.conv2_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.4.bias");
    gen.f0_pred.conv3_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.6.weight");
    gen.f0_pred.conv3_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.6.bias");
    gen.f0_pred.conv4_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.8.weight");
    gen.f0_pred.conv4_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.8.bias");
    gen.f0_pred.linear_weight = hg_model_req_tensor(loader, "f0_predictor.classifier.weight");
    gen.f0_pred.linear_bias   = hg_model_req_tensor(loader, "f0_predictor.classifier.bias");
    gen.source_nsf.linear_weight = hg_model_req_tensor(loader, "m_source.l_linear.weight");
    gen.source_nsf.linear_bias   = hg_model_req_tensor(loader, "m_source.l_linear.bias");
    gen.conv_pre_weight  = hg_model_req_tensor(loader, "conv_pre.weight");
    gen.conv_pre_bias    = hg_model_req_tensor(loader, "conv_pre.bias");
    gen.conv_post_weight = hg_model_req_tensor(loader, "conv_post.weight");
    gen.conv_post_bias   = hg_model_req_tensor(loader, "conv_post.bias");
    gen.up0_weight = hg_model_req_tensor(loader, "ups.0.weight");
    gen.up0_bias   = hg_model_req_tensor(loader, "ups.0.bias");
    gen.up1_weight = hg_model_req_tensor(loader, "ups.1.weight");
    gen.up1_bias   = hg_model_req_tensor(loader, "ups.1.bias");
    gen.up2_weight = hg_model_req_tensor(loader, "ups.2.weight");
    gen.up2_bias   = hg_model_req_tensor(loader, "ups.2.bias");
    gen.source_down0_weight = hg_model_req_tensor(loader, "source_downs.0.weight");
    gen.source_down0_bias   = hg_model_req_tensor(loader, "source_downs.0.bias");
    gen.source_down1_weight = hg_model_req_tensor(loader, "source_downs.1.weight");
    gen.source_down1_bias   = hg_model_req_tensor(loader, "source_downs.1.bias");
    gen.source_down2_weight = hg_model_req_tensor(loader, "source_downs.2.weight");
    gen.source_down2_bias   = hg_model_req_tensor(loader, "source_downs.2.bias");
    // Auto-detect CausalHiFTGenerator from BOTH GGUF KV ("hift.causal") AND tensor shapes:
    // - causal_hift.gguf: conv_pre K=5, up0 ne=[16, 512(Cin), 256(Cout)], f0.condnet.0 K=4
    // - hifigan2.gguf:    conv_pre K=7, up0 ne=[16, 256(Cout), 512(Cin)], f0.condnet.0 K=3
    const bool shape_is_causal =
        (gen.conv_pre_weight && gen.conv_pre_weight->ne[0] == 5) ||
        (gen.up0_weight && gen.up0_weight->ne[1] == 512) ||
        (gen.f0_pred.conv0_weight && gen.f0_pred.conv0_weight->ne[0] == 4);
    const bool is_causal = loader.has_causal_kv ? (loader.is_causal || shape_is_causal) : shape_is_causal;
    gen.is_causal                     = is_causal;
    gen.f0_pred.is_causal             = is_causal;
    gen.source_nsf.sine_gen.is_causal = is_causal;
    gen.up0_folded_weight             = is_causal ? loader.hg_gguf_model_loader_get_folded_up("ups.0.weight") : nullptr;
    gen.up1_folded_weight             = is_causal ? loader.hg_gguf_model_loader_get_folded_up("ups.1.weight") : nullptr;
    gen.up2_folded_weight             = is_causal ? loader.hg_gguf_model_loader_get_folded_up("ups.2.weight") : nullptr;
    if (is_causal && gen.conv_pre_weight && gen.conv_pre_weight->ne[0] >= 1) {
        const int64_t total_padding = gen.conv_pre_weight->ne[0] - 1;
        const int64_t look_right = loader.has_conv_pre_look_right ? loader.conv_pre_look_right : total_padding;
        if (look_right < 0 || look_right > total_padding) {
            LOG_ERROR("hift.conv_pre_look_right is outside the convolution padding range\n");
            return false;
        }
        gen.conv_pre_look_right = static_cast<int32_t>(look_right);
    }
    std::fprintf(stderr,
                 "[vocoder] bound %s HiFT model (kv_causal=%d/%d, conv_pre K=%lld, up0=[%lld,%lld,%lld], f0.conv0 K=%lld)\n",
                 is_causal ? "CausalHiFTGenerator" : "HiFTGenerator (legacy)",
                 (int) loader.has_causal_kv, (int) loader.is_causal,
                 (long long) (gen.conv_pre_weight ? gen.conv_pre_weight->ne[0] : 0),
                 (long long) (gen.up0_weight ? gen.up0_weight->ne[0] : 0),
                 (long long) (gen.up0_weight ? gen.up0_weight->ne[1] : 0),
                 (long long) (gen.up0_weight ? gen.up0_weight->ne[2] : 0),
                 (long long) (gen.f0_pred.conv0_weight ? gen.f0_pred.conv0_weight->ne[0] : 0));

    const int32_t dils_135[3] = { 1, 3, 5 };
    hg_model_init_resblock_struct(gen.source_rb0, 256, 7, dils_135, is_causal);
    hg_model_init_resblock_struct(gen.source_rb1, 128, 7, dils_135, is_causal);
    hg_model_init_resblock_struct(gen.source_rb2, 64, 11, dils_135, is_causal);
    if (!hg_bind_resblock(gen.source_rb0, loader, "source_resblocks.0") ||
        !hg_bind_resblock(gen.source_rb1, loader, "source_resblocks.1") ||
        !hg_bind_resblock(gen.source_rb2, loader, "source_resblocks.2")) {
        LOG_ERROR( "hg2_model_bind_from_loader: missing source_resblocks tensors\n");
        return false;
    }
    gen.resblocks.resize(9);
    const int32_t klist[3] = { 3, 7, 11 };
    for (int stage = 0; stage < 3; ++stage) {
        const int64_t ch = (stage == 0) ? 256 : (stage == 1) ? 128 : 64;
        (void) ch;
        for (int j = 0; j < 3; ++j) {
            const int idx = stage * 3 + j;
            hg_model_init_resblock_struct(gen.resblocks[(size_t) idx], ch, klist[j], dils_135, is_causal);
            if (!hg_bind_resblock(gen.resblocks[(size_t) idx], loader,
                                                     "resblocks." + std::to_string(idx))) {
                LOG_ERROR( "hg2_model_bind_from_loader: missing resblocks tensors at %d\n", idx);
                return false;
            }
        }
    }
    if (!gen.f0_pred.conv0_weight || !gen.source_nsf.linear_weight || !gen.conv_pre_weight || !gen.up0_weight ||
        !gen.conv_post_weight) {
        LOG_ERROR( "hg2_model_bind_from_loader: missing required tensors\n");
        return false;
    }
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 ops 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 计算卷积 padding
int32_t hg2_ops::hg_ops_get_padding(int32_t kernel_size, int32_t dilation) {
    return int32_t((kernel_size * dilation - dilation) / 2);
}
void hg2_ops::
    // 构建反射 padding
    hg_ops_init_weights_for_debug() {}
ggml_tensor * hg2_ops::hg_ops_reflect_pad_left_1(ggml_context * ctx, ggml_tensor * x_tcb) {
    if (!ctx || !x_tcb) {
        return nullptr;
    }
    if (x_tcb->ne[0] < 2) {
        LOG_ERROR( "hg2_ops_reflect_pad_left_1: requires T>=2, got T=%lld\n", (long long) x_tcb->ne[0]);
        return nullptr;
    }
    // ReflectionPad1d((1, 0)): prepend x[1] before x[0..T-1].
    // Implemented with view + concat to avoid GGML_OP_PAD_REFLECT_1D backend gaps.
    ggml_tensor * x_c  = ggml_is_contiguous(x_tcb) ? x_tcb : ggml_cont(ctx, x_tcb);
    ggml_tensor * x_1  = ggml_view_3d(ctx, x_c, 1, x_c->ne[1], x_c->ne[2], x_c->nb[1], x_c->nb[2], x_c->nb[0]);
    x_1                = ggml_cont(ctx, x_1);
    return ggml_concat(ctx, x_1, x_c, 0);
}
int32_t hg2_ops::hg_ops_conv_transpose1d_out_len(int32_t in_len,
                                                  int32_t stride,
                                                  int32_t padding,
                                                  int32_t kernel_size,
                                                  int32_t dilation,
                                                  int32_t out_pad) {
    return (in_len - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + out_pad + 1;
}
ggml_tensor * hg2_ops::hg_ops_sample_phase_zeros(ggml_context * ctx,
                                                  int64_t        ne0,
                                                  int64_t        ne1,
                                                  int64_t        ne2,
                                                  int64_t        ne3) {
    if (!ctx) {
        return nullptr;
    }
    ggml_tensor * z = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
    ggml_set_name(z, "hg2.phase_zeros");
    if (z->data) {
        std::memset(z->data, 0, ggml_nbytes(z));
    }
    return z;
}
ggml_tensor * hg2_ops::hg_ops_sample_noise_zeros_like(ggml_context * ctx, ggml_tensor * ref) {
    if (!ctx || !ref) {
        return nullptr;
    }
    const int     nd = ggml_n_dims(ref);
    ggml_tensor * z  = ggml_new_tensor(ctx, GGML_TYPE_F32, nd, ref->ne);
    ggml_set_name(z, "hg2.noise_zeros_like");
    if (z->data) {
        std::memset(z->data, 0, ggml_nbytes(z));
    }
    return z;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 主要负责这一块的前向构图
// hifigan2 resblock 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_resblock_conv1d_f32(ggml_context *                          ctx,
                                             ggml_tensor *                           x_tcb,
                                             const hg2_resblock::hg2_resblock_conv & c,
                                             bool                                    use_cpu_custom_ops,
                                             ggml_tensor *                           snake_alpha,
                                             ggml_tensor *                           snake_inv_alpha = nullptr,
                                             bool                                    promote_f32     = false) {
    if (!ctx || !x_tcb || !c.weight_kic_oc || !c.bias_oc) {
        return nullptr;
    }
    if (c.kernel_size != (int32_t) c.weight_kic_oc->ne[0]) {
        LOG_ERROR("hg2_resblock_conv1d_f32: kernel_size mismatch, c.kernel_size=%d, w.K=%lld\n",
                  c.kernel_size, (long long) c.weight_kic_oc->ne[0]);
        return nullptr;
    }
    const int pad_left  = c.padding;
    const int pad_right = c.is_causal ? 0 : c.padding;
    return hg_build_conv1d_1d(ctx, x_tcb, c.weight_kic_oc, c.bias_oc, 1, pad_left, pad_right, c.dilation,
                              use_cpu_custom_ops, snake_alpha, snake_inv_alpha, promote_f32);
}
// 构建残差块计算
ggml_tensor * hg2_resblock::hg_resblock_build_graph(ggml_context * ctx,
                                                    ggml_tensor *  x_tcb,
                                                    bool           use_cpu_custom_ops,
                                                    bool           promote_f32) const {
    if (!ctx || !x_tcb) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_resblock_build_graph: expected F32 input\n");
        return nullptr;
    }
    if (convs1.size() != convs2.size()) {
        LOG_ERROR( "hg2_resblock_build_graph: convs1/convs2 size mismatch\n");
        return nullptr;
    }
    if (activations1_alpha.size() != convs1.size() || activations2_alpha.size() != convs2.size()) {
        LOG_ERROR( "hg2_resblock_build_graph: activations alpha size mismatch\n");
        return nullptr;
    }
    ggml_tensor * x = x_tcb;
    for (size_t i = 0; i < convs1.size(); ++i) {
        ggml_tensor * a1 = activations1_alpha[i];
        ggml_tensor * a2 = activations2_alpha[i];
        if (!a1 || !a2) {
            LOG_ERROR( "hg2_resblock_build_graph: missing Snake alpha at idx=%zu\n", i);
            return nullptr;
        }
        ggml_tensor * inv_a1 = (i < activations1_inv_alpha.size()) ? activations1_inv_alpha[i] : nullptr;
        ggml_tensor * inv_a2 = (i < activations2_inv_alpha.size()) ? activations2_inv_alpha[i] : nullptr;
        ggml_tensor * xt = hg_resblock_conv1d_f32(ctx, x, convs1[i], use_cpu_custom_ops, a1, inv_a1, promote_f32);
        if (!xt) {
            return nullptr;
        }
        xt = hg_resblock_conv1d_f32(ctx, xt, convs2[i], use_cpu_custom_ops, a2, inv_a2, promote_f32);
        if (!xt) {
            return nullptr;
        }
        x = ggml_add(ctx, x, xt);
    }
    ggml_set_name(x, "hg2.resblock.y_tcb");
    return x;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 sine_gen2 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 初始化正弦源参数
bool hg2_sine_gen2::hg_sine_gen2_init(ggml_context * ctx, int32_t harmonic_num_in) {
    if (!ctx) {
        return false;
    }
    harmonic_num = harmonic_num_in;
    dim          = harmonic_num + 1;
    harmonic_mul = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
    ggml_set_name(harmonic_mul, "hg2.const.harmonic_mul");
    host_harmonic_mul.resize((size_t) dim);
    for (int32_t i = 0; i < dim; ++i) {
        host_harmonic_mul[(size_t) i] = float(i + 1);
    }
    if (harmonic_mul->data) {
        std::memcpy(harmonic_mul->data, host_harmonic_mul.data(), host_harmonic_mul.size() * sizeof(float));
    }
    return true;
}
// 上传常量到后端
bool hg2_sine_gen2::hg_sine_gen2_upload_consts(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    if (!harmonic_mul || !harmonic_mul->buffer || host_harmonic_mul.empty()) {
        return false;
    }
    ggml_backend_tensor_set(harmonic_mul, host_harmonic_mul.data(), 0, host_harmonic_mul.size() * sizeof(float));
    return ggml_backend_synchronize_status(backend);
}
bool hg2_sine_gen2::hg_sine_gen2_build_graph(ggml_context * ctx,
                                              ggml_tensor *  f0_t1_b,
                                              ggml_tensor ** out_sine_tdb,
                                              ggml_tensor ** out_uv_t1_b,
                                              ggml_tensor ** out_noise_tdb) {
    if (!ctx || !f0_t1_b || !out_sine_tdb || !out_uv_t1_b || !out_noise_tdb) {
        return false;
    }
    if (flag_for_pulse) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: flag_for_pulse=true is not supported\n");
        return false;
    }
    if (!harmonic_mul) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: not initialized\n");
        return false;
    }
    if (f0_t1_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: expected f0 F32\n");
        return false;
    }
    const int64_t T = f0_t1_b->ne[0];
    const int64_t B = f0_t1_b->ne[2];
    if (f0_t1_b->ne[1] != 1) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: expected f0 ne1==1\n");
        return false;
    }
    if ((T % HG2_UPSAMPLE_SCALE) != 0) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: expected T divisible by %d, got T=%lld\n", HG2_UPSAMPLE_SCALE,
                     (long long) T);
        return false;
    }
    const int64_t Tm = T / HG2_UPSAMPLE_SCALE;
    ggml_tensor * f0_shift = ggml_scale_bias(ctx, f0_t1_b, 1.0f, -voiced_threshold);
    ggml_tensor * uv_t1_b  = ggml_step(ctx, f0_shift);
    uv_t1_b                = ggml_cont(ctx, uv_t1_b);
    ggml_tensor * dummy_tdb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, dim, B);
    ggml_tensor * f0_tdb    = ggml_repeat(ctx, f0_t1_b, dummy_tdb);
    ggml_tensor * hm_1d1 = ggml_reshape_3d(ctx, harmonic_mul, 1, dim, 1);
    hm_1d1               = ggml_cont(ctx, hm_1d1);
    ggml_tensor * hm_tdb = ggml_repeat(ctx, hm_1d1, dummy_tdb);
    ggml_tensor * fn_tdb = ggml_mul(ctx, f0_tdb, hm_tdb);
    ggml_tensor * rad_tdb = ggml_scale(ctx, fn_tdb, 1.0f / float(HG2_SAMPLING_RATE));
    rad_tdb               = ggml_cont(ctx, rad_tdb);
    // 🔧 用 reshape + sum + scale 替代 ggml_interpolate 下采样，支持 Metal 加速
    // 下采样 [T, dim, B] -> [Tm, dim, B]，对每 scale 个值取平均
    const int64_t scale_ds = HG2_UPSAMPLE_SCALE;
    // reshape [T, dim, B] -> [scale, Tm, dim, B]
    ggml_tensor * rad_4d = ggml_reshape_4d(ctx, rad_tdb, scale_ds, Tm, dim, B);
    rad_4d = ggml_cont(ctx, rad_4d);
    // 在 dim=0 (scale 维度) 上求和，得到 [1, Tm, dim, B]
    ggml_tensor * rad_sum_4d = ggml_sum_rows(ctx, rad_4d);
    rad_sum_4d = ggml_cont(ctx, rad_sum_4d);
    // 除以 scale 得到平均值
    ggml_tensor * rad_dn_4d = ggml_scale(ctx, rad_sum_4d, 1.0f / float(scale_ds));
    rad_dn_4d = ggml_cont(ctx, rad_dn_4d);
    ggml_tensor * rad_dn_t1db = ggml_reshape_4d(ctx, rad_dn_4d, Tm, 1, dim, B);
    rad_dn_t1db               = ggml_cont(ctx, rad_dn_t1db);
    ggml_tensor * rad_dn_tdb = ggml_reshape_3d(ctx, rad_dn_t1db, Tm, dim, B);
    rad_dn_tdb               = ggml_cont(ctx, rad_dn_tdb);
    dbg_rad_dn_tdb           = rad_dn_tdb;
    // Exact FP32 Hillis-Steele inclusive prefix sum along dim 0 ([Tm, dim, B]) using only
    // view + pad_ext + add (ceil(log2(Tm)) steps = 6 tiny ops for Tm=58). Avoids both
    // GGML_OP_CUMSUM (unsupported on Adreno Vulkan) and F32->F16 coopmat2 matmul rounding.
    ggml_tensor * phase_tdb = rad_dn_tdb;
    for (int64_t step = 1; step < Tm; step <<= 1) {
        ggml_tensor * head    = ggml_cont(ctx, ggml_view_3d(ctx, phase_tdb, Tm - step, dim, B,
                                                            phase_tdb->nb[1], phase_tdb->nb[2], 0));
        ggml_tensor * shifted = ggml_pad_ext(ctx, head, static_cast<int>(step), 0, 0, 0, 0, 0, 0, 0);
        phase_tdb             = ggml_add(ctx, phase_tdb, shifted);
    }
    phase_tdb = ggml_scale(ctx, phase_tdb, 2.0f * float(M_PI));
    const int64_t scale_up = HG2_UPSAMPLE_SCALE;
    ggml_tensor * phase_up_tdb = nullptr;
    if (is_causal || Tm < 2) {
        // CausalHiFTGenerator SineGen2(causal=True):
        // phase_up = F.interpolate(phase * scale, scale_factor=scale, mode="nearest")
        ggml_tensor * phase_scaled = ggml_scale(ctx, phase_tdb, float(HG2_UPSAMPLE_SCALE));
        phase_scaled               = ggml_cont(ctx, phase_scaled);
        ggml_tensor * phase_1tdb   = ggml_reshape_4d(ctx, phase_scaled, 1, Tm, dim, B);
        ggml_tensor * phase_tmpl   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, scale_up, Tm, dim, B);
        ggml_tensor * phase_rep    = ggml_repeat(ctx, phase_1tdb, phase_tmpl);
        phase_rep                  = ggml_cont(ctx, phase_rep);
        phase_up_tdb               = ggml_reshape_3d(ctx, phase_rep, T, dim, B);
        phase_up_tdb               = ggml_cont(ctx, phase_up_tdb);
    } else {
        ggml_tensor * phase_t1db = ggml_reshape_4d(ctx, phase_tdb, Tm, 1, dim, B);
        // 🔧 用线性插值替代 ggml_interpolate BILINEAR，支持 Metal 加速
        // 关键：相位需要平滑过渡，不能用 repeat（会产生电音）
        // 方法：对每个 frame 的相位差进行线性展开
        // phase[i] 到 phase[i+1] 之间的 scale 个点应该是线性递增的
        // 1. 计算相邻 frame 的相位差 delta_phase[i] = phase[i+1] - phase[i]
        //    对最后一个 frame，使用前一个差值
        ggml_tensor * phase_shift = ggml_view_4d(ctx, phase_t1db, Tm-1, 1, dim, B,
                                                 phase_t1db->nb[0], phase_t1db->nb[1], phase_t1db->nb[2],
                                                 phase_t1db->nb[0]);  // phase[1:Tm]
        phase_shift = ggml_cont(ctx, phase_shift);
        ggml_tensor * phase_base = ggml_view_4d(ctx, phase_t1db, Tm-1, 1, dim, B,
                                                phase_t1db->nb[0], phase_t1db->nb[1], phase_t1db->nb[2], 0);  // phase[0:Tm-1]
        phase_base = ggml_cont(ctx, phase_base);
        ggml_tensor * delta = ggml_sub(ctx, phase_shift, phase_base);  // [Tm-1, 1, dim, B]
        delta = ggml_cont(ctx, delta);
        // 获取最后一个差值并拼接，得到完整的 delta [Tm, 1, dim, B]
        ggml_tensor * last_delta = ggml_view_4d(ctx, delta, 1, 1, dim, B,
                                                delta->nb[0], delta->nb[1], delta->nb[2],
                                                (Tm-2) * delta->nb[0]);  // delta[-1]
        last_delta = ggml_cont(ctx, last_delta);
        ggml_tensor * delta_full = ggml_concat(ctx, delta, last_delta, 0);  // [Tm, 1, dim, B]
        delta_full = ggml_cont(ctx, delta_full);
        // 2. 创建 [0, 1, 2, ..., scale-1] / scale 的斜坡，用于线性插值
        ggml_tensor * ramp = ggml_arange(ctx, 0.0f, (float)scale_up, 1.0f);  // [scale]
        ramp = ggml_scale(ctx, ramp, 1.0f / (float)scale_up);  // [0, 1/scale, 2/scale, ...]
        ramp = ggml_cont(ctx, ramp);
        // 3. phase_up[t*scale + k] = phase[t] + delta[t] * (k / scale)
        //    repeat phase_t1db [Tm,1,dim,B] -> [Tm,scale,dim,B] (element repeat in ne[1])
        //    repeat delta_full [Tm,1,dim,B] -> [Tm,scale,dim,B]
        //    ramp [1,scale,1,1] -> [Tm,scale,dim,B]
        ggml_tensor * phase_tmpl = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Tm, scale_up, dim, B);
        ggml_tensor * phase_rep  = ggml_repeat(ctx, phase_t1db, phase_tmpl);
        phase_rep = ggml_cont(ctx, phase_rep);
        ggml_tensor * delta_rep = ggml_repeat(ctx, delta_full, phase_tmpl);
        delta_rep = ggml_cont(ctx, delta_rep);
        ggml_tensor * ramp_4d = ggml_reshape_4d(ctx, ramp, 1, scale_up, 1, 1);
        ramp_4d = ggml_cont(ctx, ramp_4d);
        ggml_tensor * ramp_rep = ggml_repeat(ctx, ramp_4d, phase_tmpl);
        ramp_rep = ggml_cont(ctx, ramp_rep);
        // 线性插值：phase_up = phase + delta * ramp  (all [Tm, scale, dim, B])
        ggml_tensor * interp_add = ggml_mul(ctx, delta_rep, ramp_rep);
        interp_add = ggml_cont(ctx, interp_add);
        ggml_tensor * phase_interp = ggml_add(ctx, phase_rep, interp_add);
        phase_interp = ggml_cont(ctx, phase_interp);
        // 4. permute(1,0,2,3) -> [scale,Tm,dim,B], then reshape -> [T,dim,B]
        ggml_tensor * phase_perm = ggml_permute(ctx, phase_interp, 1, 0, 2, 3);
        phase_perm = ggml_cont(ctx, phase_perm);
        // 5. 最后乘以 scale（因为原来 phase_scaled = phase * scale）
        ggml_tensor * phase_scaled_perm = ggml_scale(ctx, phase_perm, float(HG2_UPSAMPLE_SCALE));
        phase_scaled_perm = ggml_cont(ctx, phase_scaled_perm);
        ggml_tensor * phase_up_t1db = ggml_reshape_4d(ctx, phase_scaled_perm, T, 1, dim, B);
        phase_up_t1db               = ggml_cont(ctx, phase_up_t1db);
        phase_up_tdb                = ggml_reshape_3d(ctx, phase_up_t1db, T, dim, B);
        phase_up_tdb                = ggml_cont(ctx, phase_up_tdb);
    }
    dbg_phase_up_tdb            = phase_up_tdb;
    ggml_tensor * sines_tdb = ggml_sin(ctx, phase_up_tdb);
    ggml_tensor * sine_tdb  = ggml_scale(ctx, sines_tdb, sine_amp);
    ggml_tensor * uv_1db     = ggml_reshape_3d(ctx, uv_t1_b, T, 1, B);
    uv_1db                   = ggml_cont(ctx, uv_1db);
    ggml_tensor * uv_tdb     = ggml_repeat(ctx, uv_1db, sine_tdb);
    ggml_tensor * sine_gated = ggml_mul(ctx, sine_tdb, uv_tdb);
    sine_gated               = ggml_cont(ctx, sine_gated);
    ggml_tensor * noise_tdb = ggml_scale(ctx, sine_gated, 0.0f);
    noise_tdb               = ggml_cont(ctx, noise_tdb);
    *out_sine_tdb  = sine_gated;
    *out_uv_t1_b   = uv_t1_b;
    *out_noise_tdb = noise_tdb;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 主要负责这一块的前向构图
// hifigan2 snake 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
namespace {
static void hg_snake_store_f16(const float * input, ggml_fp16_t * output, int64_t count) {
    int64_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4 <= count; i += 4) {
        const float16x4_t half = vcvt_f16_f32(vld1q_f32(input + i));
        vst1_u16(output + i, vreinterpret_u16_f16(half));
    }
#endif
    ggml_cpu_fp32_to_fp16(input + i, output + i, count - i);
}

static inline float hg_snake_fast_sin2_scalar(float x) noexcept {
    // 3-part Cody-Waite reduction modulo pi: sin^2(x) == sin^2(x - k*pi)
    // (sign (-1)^k cancels upon squaring). Exact to < 3.6e-7 over |x| < 1024.
    if (!(std::fabs(x) < 1024.0f)) {
        const float s = std::sin(x);
        return s * s;
    }
    constexpr float kInvPi = 0.31830988618379067154f;
    constexpr float kPi1   = 3.140625f;
    constexpr float kPi2   = 0.000967502594f;
    constexpr float kPi3   = 1.509958025e-7f;
    constexpr float kC1    = -1.666666567e-1f;
    constexpr float kC2    =  8.333258331e-3f;
    constexpr float kC3    = -1.982495451e-4f;
    constexpr float kC4    =  2.641872697e-6f;
    const float k  = std::nearbyint(x * kInvPi);
    const float r  = ((x - k * kPi1) - k * kPi2) - k * kPi3;
    const float r2 = r * r;
    float p = kC4 * r2 + kC3;
    p = p * r2 + kC2;
    p = p * r2 + kC1;
    const float s = r + (r * r2) * p;
    return s * s;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t hg_snake_eval_neon_4(float32x4_t v, float32x4_t va, float32x4_t vinv_a,
                                               float a_scalar, float inv_a_scalar) noexcept {
    const float32x4_t x     = vmulq_f32(va, v);
    const float32x4_t limit = vdupq_n_f32(1024.0f);
    // All lanes must satisfy |x| < 1024 (also false for NaN and Inf).
    if (vminvq_u32(vcltq_f32(vabsq_f32(x), limit)) != 0u) {
        const float32x4_t k  = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(0.31830988618379067154f)));
        float32x4_t       r  = vfmsq_f32(x, k, vdupq_n_f32(3.140625f));
        r                    = vfmsq_f32(r, k, vdupq_n_f32(0.000967502594f));
        r                    = vfmsq_f32(r, k, vdupq_n_f32(1.509958025e-7f));
        const float32x4_t r2 = vmulq_f32(r, r);
        float32x4_t       p  = vfmaq_f32(vdupq_n_f32(-1.982495451e-4f), r2, vdupq_n_f32(2.641872697e-6f));
        p                    = vfmaq_f32(vdupq_n_f32(8.333258331e-3f), r2, p);
        p                    = vfmaq_f32(vdupq_n_f32(-1.666666567e-1f), r2, p);
        const float32x4_t s  = vfmaq_f32(r, vmulq_f32(r, r2), p);
        const float32x4_t s2 = vmulq_f32(s, s);
        return vfmaq_f32(v, s2, vinv_a);
    }
    float vals[4];
    vst1q_f32(vals, v);
    for (int j = 0; j < 4; ++j) {
        const float s = std::sin(a_scalar * vals[j]);
        vals[j]       = vals[j] + (s * s) * inv_a_scalar;
    }
    return vld1q_f32(vals);
}
#endif

// The CPU F16 convolution packs half-precision input windows. Convert the Snake
// output in small blocks so the graph need not materialize an F32 activation.
static void hg_snake_cpu_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const auto * alpha = static_cast<const float *>(dst->src[1]->data);
    const auto * input = static_cast<const float *>(x->data);
    const int64_t time = x->ne[0];
    const int64_t channels = x->ne[1];
    const int64_t rows = ggml_nrows(x);

    for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; ++row) {
        const float a = alpha[row % channels];
        const float inv_a = 1.0f / (a + 1e-9f);
        const float * in = input + row * time;
        const auto activate = [=](float v) {
            const float sin_ax = std::sin(a * v);
            return v + (sin_ax * sin_ax) * inv_a;
        };
        if (dst->type == GGML_TYPE_F32) {
            auto * out = static_cast<float *>(dst->data) + row * time;
            int64_t t = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float32x4_t va     = vdupq_n_f32(a);
            const float32x4_t vinv_a = vdupq_n_f32(inv_a);
            for (; t + 4 <= time; t += 4) {
                const float32x4_t y = hg_snake_eval_neon_4(vld1q_f32(in + t), va, vinv_a, a, inv_a);
                vst1q_f32(out + t, y);
            }
#endif
            for (; t < time; ++t) {
                out[t] = activate(in[t]);
            }
        } else {
            auto * out = static_cast<ggml_fp16_t *>(dst->data) + row * time;
            int64_t t = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float32x4_t va     = vdupq_n_f32(a);
            const float32x4_t vinv_a = vdupq_n_f32(inv_a);
            for (; t + 4 <= time; t += 4) {
                const float32x4_t y    = hg_snake_eval_neon_4(vld1q_f32(in + t), va, vinv_a, a, inv_a);
                const float16x4_t half = vcvt_f16_f32(y);
                vst1_u16(out + t, vreinterpret_u16_f16(half));
            }
#endif
            constexpr int64_t block_size = 64;
            float block[block_size];
            for (; t < time; t += block_size) {
                const int64_t count = std::min(block_size, time - t);
                std::transform(in + t, in + t + count, block, activate);
                hg_snake_store_f16(block, out + t, count);
            }
        }
    }
}
}  // namespace

float hg2_snake::fast_sin2_f32(float x) {
    return hg_snake_fast_sin2_scalar(x);
}

// 构建 snake 激活计算
ggml_tensor * hg2_snake::hg_snake_build_graph(ggml_context * ctx,
                                              ggml_tensor *  x_tcb,
                                              ggml_tensor *  alpha_c,
                                              bool           use_cpu_custom_ops,
                                              bool           fuse_f16_cast,
                                              ggml_tensor *  inv_alpha_c) {
    if (!ctx || !x_tcb || !alpha_c) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 || alpha_c->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_snake_build_graph: expected F32 tensors\n");
        return nullptr;
    }
    const int64_t C = x_tcb->ne[1];
    if (alpha_c->ne[0] != C) {
        LOG_ERROR( "hg2_snake_build_graph: alpha shape mismatch (expected C=%lld, got %lld)\n", (long long) C,
                     (long long) alpha_c->ne[0]);
        return nullptr;
    }
    if (use_cpu_custom_ops) {
        ggml_tensor * x = ggml_is_contiguous(x_tcb) ? x_tcb : ggml_cont(ctx, x_tcb);
        ggml_tensor * alpha = ggml_is_contiguous(alpha_c) ? alpha_c : ggml_cont(ctx, alpha_c);
        ggml_tensor * args[] = {x, alpha};
        const ggml_type type = fuse_f16_cast ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * y = ggml_custom_4d(ctx, type, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                        args, 2, hg_snake_cpu_op, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(y, fuse_f16_cast ? "hg2.snake.f16" : "hg2.snake.y_tcb");
        return y;
    }
    const bool allow_fused = inv_alpha_c != nullptr &&
                             inv_alpha_c->type == GGML_TYPE_F32 &&
                             inv_alpha_c->ne[0] == C &&
                             !omni_t2w_env_is_disabled(std::getenv("OMNI_VOC_FUSED_SNAKE"));
    if (allow_fused) {
        // Match ggml-vulkan's 5-op fused snake_pattern:
        //   mul(x, alpha[1,C]) -> sin -> sqr -> mul(..., inv_alpha[1,C]) -> add(x, ...)
        // Both alpha_1c and inv_alpha_1c are contiguous [1, C, 1, 1] F32 tensors.
        ggml_tensor * x_c          = ggml_is_contiguous(x_tcb) ? x_tcb : ggml_cont(ctx, x_tcb);
        ggml_tensor * alpha_src    = ggml_is_contiguous(alpha_c) ? alpha_c : ggml_cont(ctx, alpha_c);
        ggml_tensor * inv_src      = ggml_is_contiguous(inv_alpha_c) ? inv_alpha_c : ggml_cont(ctx, inv_alpha_c);
        ggml_tensor * alpha_1c     = ggml_reshape_2d(ctx, alpha_src, 1, C);
        ggml_tensor * inv_alpha_1c = ggml_reshape_2d(ctx, inv_src, 1, C);
        ggml_tensor * xa           = ggml_mul(ctx, x_c, alpha_1c);
        ggml_tensor * s            = ggml_sin(ctx, xa);
        ggml_tensor * s2           = ggml_sqr(ctx, s);
        ggml_tensor * term         = ggml_mul(ctx, s2, inv_alpha_1c);
        ggml_tensor * y            = ggml_add(ctx, x_c, term);
        ggml_set_name(y, "hg2.snake.y_tcb");
        return y;
    }
    ggml_tensor * alpha_1cb = ggml_reshape_3d(ctx, alpha_c, 1, C, 1);
    ggml_tensor * alpha_tcb = ggml_repeat(ctx, alpha_1cb, x_tcb);
    ggml_tensor * xa        = ggml_mul(ctx, x_tcb, alpha_tcb);
    ggml_tensor * s         = ggml_sin(ctx, xa);
    ggml_tensor * s2        = ggml_mul(ctx, s, s);
    ggml_tensor * denom     = ggml_scale_bias(ctx, alpha_tcb, 1.0f, 1e-9f);
    ggml_tensor * term      = ggml_div(ctx, s2, denom);
    ggml_tensor * y         = ggml_add(ctx, x_tcb, term);
    ggml_set_name(y, "hg2.snake.y_tcb");
    return y;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 NSF 源模块计算
// 主要负责这一块的前向构图
// hifigan2 source_module_nsf2 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
bool hg2_source_nsf2::hg_source_nsf2_build_graph(ggml_context * ctx,
                                                  ggml_tensor *  f0_t1_b,
                                                  ggml_tensor ** out_sine_merge_t1_b,
                                                  ggml_tensor ** out_noise_t1_b,
                                                  ggml_tensor ** out_uv_t1_b) {
    if (!ctx || !f0_t1_b || !out_sine_merge_t1_b || !out_noise_t1_b || !out_uv_t1_b) {
        return false;
    }
    if (!linear_weight || !linear_bias) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: missing linear weights\n");
        return false;
    }
    ggml_tensor * sine_tdb  = nullptr;
    ggml_tensor * uv_t1_b   = nullptr;
    ggml_tensor * noise_tdb = nullptr;
    if (!sine_gen.hg_sine_gen2_build_graph(ctx, f0_t1_b, &sine_tdb, &uv_t1_b, &noise_tdb)) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: sine_gen build_graph failed\n");
        return false;
    }
    sine_tdb = ggml_cont(ctx, sine_tdb);
    uv_t1_b  = ggml_cont(ctx, uv_t1_b);
    const int64_t T   = sine_tdb->ne[0];
    const int64_t dim = sine_tdb->ne[1];
    const int64_t B   = sine_tdb->ne[2];
    ggml_tensor * w = linear_weight;
    if (w->type != GGML_TYPE_F32 || linear_bias->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: expected F32 weights\n");
        return false;
    }
    if (!(w->ne[0] == dim && w->ne[1] == 1)) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: linear_weight must be [dim,1]\n");
        return false;
    }
    if (linear_bias->ne[0] != 1) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: linear_bias must have 1 element\n");
        return false;
    }
    ggml_tensor * sine_dtb = ggml_permute(ctx, sine_tdb, 1, 0, 2, 3);
    sine_dtb               = ggml_cont(ctx, sine_dtb);
    ggml_tensor * sine_2d  = ggml_reshape_2d(ctx, sine_dtb, dim, T * B);
    sine_2d                = ggml_cont(ctx, sine_2d);
    ggml_tensor * mm   = ggml_mul_mat(ctx, sine_2d, w);
    ggml_tensor * y_tb = ggml_reshape_2d(ctx, mm, T, B);
    ggml_tensor * b_s = ggml_reshape_4d(ctx, linear_bias, 1, 1, 1, 1);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * b_rep = ggml_repeat(ctx, b_s, y_tb);
    y_tb              = ggml_add(ctx, y_tb, b_rep);
    y_tb              = ggml_tanh(ctx, y_tb);
    y_tb              = ggml_cont(ctx, y_tb);
    ggml_tensor * sine_merge_t1_b = ggml_reshape_3d(ctx, y_tb, T, 1, B);
    sine_merge_t1_b               = ggml_cont(ctx, sine_merge_t1_b);
    ggml_set_name(sine_merge_t1_b, "hg2.source_nsf2.sine_merge_t1_b");
    ggml_tensor * noise_t1_b = ggml_scale(ctx, uv_t1_b, 0.0f);
    noise_t1_b               = ggml_cont(ctx, noise_t1_b);
    ggml_set_name(noise_t1_b, "hg2.source_nsf2.noise_t1_b");
    *out_sine_merge_t1_b = sine_merge_t1_b;
    *out_noise_t1_b      = noise_t1_b;
    *out_uv_t1_b         = uv_t1_b;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 stft 计算
// hifigan2 stft16 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static void hg_stft16_windowed_frames_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    constexpr int64_t N = hg2_stft16_params::HG2_N_FFT;
    constexpr int64_t hop = hg2_stft16_params::HG2_HOP;
    constexpr int64_t pad = hg2_stft16_params::HG2_PAD;
    const ggml_tensor * src = dst->src[0];
    const auto * samples = static_cast<const float *>(src->data);
    const auto * window = static_cast<const float *>(dst->src[1]->data);
    auto * frames = static_cast<float *>(dst->data);
    const int64_t T = src->ne[0];
    const int64_t frames_per_batch = dst->ne[1];
    const int64_t total_frames = frames_per_batch * dst->ne[2];

    const int64_t end = total_frames * (ith + 1) / nth;
    for (int64_t row = total_frames * ith / nth; row < end;) {
        const int64_t batch = row / frames_per_batch;
        const float * signal = samples + batch * T;
        const int64_t batch_end = std::min(end, (batch + 1) * frames_per_batch);
        int64_t start = (row - batch * frames_per_batch) * hop - pad;
        for (; row < batch_end; ++row, start += hop) {
            float * frame = frames + row * N;
            if (start >= 0 && start + N <= T) {
                for (int64_t k = 0; k < N; ++k) {
                    frame[k] = signal[start + k] * window[k];
                }
            } else {
                for (int64_t k = 0; k < N; ++k) {
                    int64_t sample = start + k;
                    if (sample < 0) {
                        sample = -sample;
                    } else if (sample >= T) {
                        sample = 2 * (T - 1) - sample;
                    }
                    frame[k] = signal[sample] * window[k];
                }
            }
        }
    }
}

static ggml_tensor * hg_stft16_reflect_pad_1d(ggml_context * ctx,
                                              ggml_tensor *  x_tb,
                                              ggml_tensor *  reflect_rev_idx) {
    constexpr int64_t pad = hg2_stft16_params::HG2_PAD;
    const int64_t     T   = x_tb->ne[0];
    const int64_t     B   = x_tb->ne[1];
    // Bit-exact 1D reflect padding of width `pad` on both sides using only
    // standard backend ops (view + get_rows/concat), avoiding GGML_OP_PAD_REFLECT_1D.
    // Left pad:  [x[pad], x[pad-1], ..., x[1]]
    // Right pad: [x[T-2], x[T-3],   ..., x[T-1-pad]]
    auto reverse_segment = [&](int64_t start_col) -> ggml_tensor * {
        if (reflect_rev_idx != nullptr && reflect_rev_idx->type == GGML_TYPE_I32 && reflect_rev_idx->ne[0] == pad) {
            ggml_tensor * seg = ggml_cont(ctx, ggml_view_2d(ctx, x_tb, pad, B, x_tb->nb[1],
                                                            (size_t) start_col * x_tb->nb[0]));
            if (B == 1) {
                ggml_tensor * seg_1p = ggml_reshape_2d(ctx, seg, 1, pad);
                ggml_tensor * rev_1p = ggml_get_rows(ctx, seg_1p, reflect_rev_idx);
                return ggml_reshape_2d(ctx, rev_1p, pad, 1);
            }
            ggml_tensor * seg_bp = ggml_cont(ctx, ggml_transpose(ctx, seg));
            ggml_tensor * rev_bp = ggml_get_rows(ctx, seg_bp, reflect_rev_idx);
            return ggml_cont(ctx, ggml_transpose(ctx, rev_bp));
        }
        // Fallback when reflect_rev_idx is not supplied (e.g. standalone helper call):
        // reverse `pad` columns via 1-element slices and pairwise concat.
        ggml_tensor * slices[pad];
        for (int64_t k = 0; k < pad; ++k) {
            const int64_t col = start_col + (pad - 1 - k);
            slices[k] = ggml_cont(ctx, ggml_view_2d(ctx, x_tb, 1, B, x_tb->nb[1], (size_t) col * x_tb->nb[0]));
        }
        int64_t count = pad;
        while (count > 1) {
            int64_t next = 0;
            for (int64_t k = 0; k + 1 < count; k += 2) {
                slices[next++] = ggml_concat(ctx, slices[k], slices[k + 1], 0);
            }
            if ((count & 1) != 0) {
                slices[next++] = slices[count - 1];
            }
            count = next;
        }
        return slices[0];
    };
    ggml_tensor * left_pad  = reverse_segment(1);
    ggml_tensor * right_pad = reverse_segment(T - 1 - pad);
    ggml_tensor * lx        = ggml_concat(ctx, left_pad, x_tb, 0);
    return ggml_concat(ctx, lx, right_pad, 0);
}

ggml_tensor * hg2_stft16::build_windowed_frames(ggml_context * ctx, ggml_tensor * x_tb,
                                               ggml_tensor * window, bool use_cpu_custom_ops,
                                               ggml_tensor * reflect_rev_idx) {
    const int64_t T = x_tb->ne[0];
    const int64_t B = x_tb->ne[1];
    constexpr int64_t N = hg2_stft16_params::HG2_N_FFT;
    constexpr int64_t hop = hg2_stft16_params::HG2_HOP;
    constexpr int64_t pad = hg2_stft16_params::HG2_PAD;
    // Match ggml_pad_reflect_1d's domain. The 2D layout also makes each batch contiguous.
    if (T <= pad || x_tb->type != GGML_TYPE_F32 || !ggml_is_matrix(x_tb) || !ggml_is_contiguous(x_tb)) {
        return nullptr;
    }
    if (use_cpu_custom_ops) {
        ggml_tensor * args[] = { x_tb, window };
        const int64_t frames = (T + 2 * pad - N) / hop + 1;
        ggml_tensor * result = ggml_custom_4d(ctx, GGML_TYPE_F32, N, frames, B, 1, args, 2,
                                             hg_stft16_windowed_frames_cpu, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(result, "hg2.stft16.windowed_frames");
        return result;
    }

    // 对输入做 reflect pad，方便按窗口取帧（避免依赖 GGML_OP_PAD_REFLECT_1D 以支持 Vulkan/通用后端）
    ggml_tensor * x_pad_tb = hg_stft16_reflect_pad_1d(ctx, x_tb, reflect_rev_idx);
    x_pad_tb               = ggml_cont(ctx, x_pad_tb);
    ggml_tensor * x_pad_t1b = ggml_reshape_3d(ctx, x_pad_tb, x_pad_tb->ne[0], 1, B);
    x_pad_t1b               = ggml_cont(ctx, x_pad_t1b);
    ggml_tensor * dummy_kernel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hg2_stft16_params::HG2_N_FFT, 1, 1);
    ggml_set_name(dummy_kernel, "hg2.stft16.dummy_kernel");
    // 按 hop 分帧，得到每帧长度为 N_FFT 的时间片
    ggml_tensor * im2col =
        ggml_im2col(ctx, dummy_kernel, x_pad_t1b, hg2_stft16_params::HG2_HOP, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * frames_ntb = ggml_reshape_3d(ctx, im2col, im2col->ne[0], im2col->ne[1], im2col->ne[2]);
    frames_ntb               = ggml_cont(ctx, frames_ntb);
    // 逐帧乘窗
    ggml_tensor * window_n11 = ggml_reshape_3d(ctx, window, hg2_stft16_params::HG2_N_FFT, 1, 1);
    ggml_tensor * window_ntb = ggml_repeat(ctx, window_n11, frames_ntb);
    ggml_tensor * frames_w   = ggml_mul(ctx, frames_ntb, window_ntb);
    frames_w                 = ggml_cont(ctx, frames_w);
    return frames_w;
}

// 构建 stft 计算
bool hg2_stft16::hg_stft16_build_graph(ggml_context *            ctx,
                                        const hg2_stft16_params & params,
                                        ggml_tensor *             x_tb,
                                        ggml_tensor **            out_real_ftb,
                                        ggml_tensor **            out_imag_ftb,
                                        bool                      use_cpu_custom_ops) {
    if (!ctx || !x_tb || !out_real_ftb || !out_imag_ftb) {
        return false;
    }
    if (x_tb->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_stft16_build_graph: expected F32 input\n");
        return false;
    }
    if (!params.window || !params.dft_cos_t || !params.dft_sin_t) {
        LOG_ERROR( "hg2_stft16_build_graph: params not initialized\n");
        return false;
    }
    const int64_t B = x_tb->ne[1];
    ggml_tensor * frames_w = build_windowed_frames(ctx, x_tb, params.window, use_cpu_custom_ops, params.reflect_rev_idx);
    if (!frames_w) {
        LOG_ERROR("hg2_stft16_build_graph: invalid reflect-padding input\n");
        return false;
    }
    ggml_tensor * frames_2d =
        ggml_reshape_2d(ctx, frames_w, hg2_stft16_params::HG2_N_FFT, frames_w->ne[1] * frames_w->ne[2]);
    if (!use_cpu_custom_ops) {
        frames_2d = ggml_cont(ctx, frames_2d);
    }
    // 用预计算的 DFT 矩阵做投影，得到实部和虚部
    ggml_tensor * mm_cos = ggml_mul_mat(ctx, frames_2d, params.dft_cos_t);
    ggml_tensor * mm_sin = ggml_mul_mat(ctx, frames_2d, params.dft_sin_t);
    const int64_t TT       = frames_w->ne[1];
    ggml_tensor * real_tfb = ggml_reshape_3d(ctx, mm_cos, TT, hg2_stft16_params::HG2_F, B);
    ggml_tensor * imag_tfb = ggml_reshape_3d(ctx, mm_sin, TT, hg2_stft16_params::HG2_F, B);
    imag_tfb               = ggml_neg(ctx, imag_tfb);
    // 输出布局转成 FTB
    ggml_tensor * real_ftb = ggml_permute(ctx, real_tfb, 1, 0, 2, 3);
    ggml_tensor * imag_ftb = ggml_permute(ctx, imag_tfb, 1, 0, 2, 3);
    real_ftb               = ggml_cont(ctx, real_ftb);
    imag_ftb               = ggml_cont(ctx, imag_ftb);
    ggml_set_name(real_ftb, "hg2.stft16.real_ftb");
    ggml_set_name(imag_ftb, "hg2.stft16.imag_ftb");
    *out_real_ftb = real_ftb;
    *out_imag_ftb = imag_ftb;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 stft_istft_params 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static void hg_stft16_fill_periodic_hann_f32(float * w, int32_t N) {
    for (int32_t n = 0; n < N; ++n) {
        w[n] = 0.5f - 0.5f * std::cos(2.0f * float(M_PI) * float(n) / float(N));
    }
}
// 初始化 stft 相关参数
bool hg2_stft16_params::hg_stft16_params_init(ggml_context * ctx) {
    return hg_stft16_params_build_consts(ctx);
}
// 构建 stft 或 istft 计算
bool hg2_stft16_params::hg_stft16_params_build_consts(ggml_context * ctx) {
    if (!ctx) {
        return false;
    }
    // 初始化 window、DFT 表、Nyquist 符号与 OLA kernel
    window    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HG2_N_FFT);
    window_sq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HG2_N_FFT);
    nyq_sign  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HG2_N_FFT);
    ggml_set_name(window, "hg2.const.window");
    ggml_set_name(window_sq, "hg2.const.window_sq");
    ggml_set_name(nyq_sign, "hg2.const.nyq_sign");
    host_window.resize((size_t) HG2_N_FFT);
    host_window_sq.resize((size_t) HG2_N_FFT);
    host_nyq_sign.resize((size_t) HG2_N_FFT);
    // 周期 Hann 窗与窗平方
    hg_stft16_fill_periodic_hann_f32(host_window.data(), HG2_N_FFT);
    for (int32_t n = 0; n < HG2_N_FFT; ++n) {
        host_window_sq[(size_t) n] = host_window[(size_t) n] * host_window[(size_t) n];
        host_nyq_sign[(size_t) n]  = std::cos(float(M_PI) * float(n));
    }
    // DFT 的 cos/sin 查表，stft/istft 都复用
    dft_cos_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HG2_N_FFT, HG2_F);
    dft_sin_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HG2_N_FFT, HG2_F);
    ggml_set_name(dft_cos_t, "hg2.const.dft_cos_t");
    ggml_set_name(dft_sin_t, "hg2.const.dft_sin_t");
    host_dft_cos_t.resize((size_t) HG2_N_FFT * (size_t) HG2_F);
    host_dft_sin_t.resize((size_t) HG2_N_FFT * (size_t) HG2_F);
    for (int32_t n = 0; n < HG2_N_FFT; ++n) {
        for (int32_t k = 0; k < HG2_F; ++k) {
            const float ang = (2.0f * float(M_PI) / float(HG2_N_FFT)) * float(k) * float(n);
            host_dft_cos_t[(size_t) n + (size_t) HG2_N_FFT * (size_t) k] = std::cos(ang);
            host_dft_sin_t[(size_t) n + (size_t) HG2_N_FFT * (size_t) k] = std::sin(ang);
        }
    }
    // 用反卷积做 overlap-add，这里 kernel 是单位矩阵形式
    istft_ola_kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HG2_N_FFT, 1, HG2_N_FFT, 1);
    ggml_set_name(istft_ola_kernel, "hg2.const.istft_ola_kernel");
    host_istft_ola_kernel.assign((size_t) HG2_N_FFT * (size_t) HG2_N_FFT, 0.0f);
    for (int32_t ic = 0; ic < HG2_N_FFT; ++ic) {
        for (int32_t k = 0; k < HG2_N_FFT; ++k) {
            const size_t idx           = (size_t) k + (size_t) HG2_N_FFT * (size_t) ic;
            host_istft_ola_kernel[idx] = (k == ic) ? 1.0f : 0.0f;
        }
    }
    reflect_rev_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, HG2_PAD);
    ggml_set_name(reflect_rev_idx, "hg2.const.reflect_rev_idx");
    host_reflect_rev_idx.resize((size_t) HG2_PAD);
    for (int32_t i = 0; i < HG2_PAD; ++i) {
        host_reflect_rev_idx[(size_t) i] = HG2_PAD - 1 - i;
    }
    // 把 host 常量写进 ggml tensor（CPU 模式）
    if (window->data) {
        std::memcpy(window->data, host_window.data(), host_window.size() * sizeof(float));
    }
    if (window_sq->data) {
        std::memcpy(window_sq->data, host_window_sq.data(), host_window_sq.size() * sizeof(float));
    }
    if (nyq_sign->data) {
        std::memcpy(nyq_sign->data, host_nyq_sign.data(), host_nyq_sign.size() * sizeof(float));
    }
    if (dft_cos_t->data) {
        std::memcpy(dft_cos_t->data, host_dft_cos_t.data(), host_dft_cos_t.size() * sizeof(float));
    }
    if (dft_sin_t->data) {
        std::memcpy(dft_sin_t->data, host_dft_sin_t.data(), host_dft_sin_t.size() * sizeof(float));
    }
    if (istft_ola_kernel->data) {
        std::memcpy(istft_ola_kernel->data, host_istft_ola_kernel.data(), host_istft_ola_kernel.size() * sizeof(float));
    }
    if (reflect_rev_idx->data) {
        std::memcpy(reflect_rev_idx->data, host_reflect_rev_idx.data(), host_reflect_rev_idx.size() * sizeof(int32_t));
    }
    return true;
}
// 上传常量到后端
bool hg2_stft16_params::hg_stft16_params_upload_consts(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    if (!window || !window_sq || !dft_cos_t || !dft_sin_t || !nyq_sign || !istft_ola_kernel || !reflect_rev_idx) {
        return false;
    }
    if (host_window.empty() || host_window_sq.empty() || host_dft_cos_t.empty() || host_dft_sin_t.empty() ||
        host_nyq_sign.empty() || host_istft_ola_kernel.empty() || host_reflect_rev_idx.empty()) {
        return false;
    }
    // 把常量拷到 backend（GPU/CPU）
    ggml_backend_tensor_set(window, host_window.data(), 0, host_window.size() * sizeof(float));
    ggml_backend_tensor_set(window_sq, host_window_sq.data(), 0, host_window_sq.size() * sizeof(float));
    ggml_backend_tensor_set(nyq_sign, host_nyq_sign.data(), 0, host_nyq_sign.size() * sizeof(float));
    ggml_backend_tensor_set(dft_cos_t, host_dft_cos_t.data(), 0, host_dft_cos_t.size() * sizeof(float));
    ggml_backend_tensor_set(dft_sin_t, host_dft_sin_t.data(), 0, host_dft_sin_t.size() * sizeof(float));
    if (istft_ola_kernel && istft_ola_kernel->buffer && !host_istft_ola_kernel.empty()) {
        ggml_backend_tensor_set(istft_ola_kernel, host_istft_ola_kernel.data(), 0,
                                host_istft_ola_kernel.size() * sizeof(float));
    }
    if (reflect_rev_idx && reflect_rev_idx->buffer && !host_reflect_rev_idx.empty()) {
        ggml_backend_tensor_set(reflect_rev_idx, host_reflect_rev_idx.data(), 0,
                                host_reflect_rev_idx.size() * sizeof(int32_t));
    }
    return ggml_backend_synchronize_status(backend);
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 vocoder_hifigan2 模块
namespace omni {
namespace vocoder {
namespace {
// 判断 backend 是否在设备侧
inline bool hg_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
inline void hg_backend_tensor_set(ggml_backend_t backend,
                                                     ggml_tensor *  tensor,
                                                     const void *   data,
                                                     size_t         nbytes) {
    if (!backend || !tensor || !data || nbytes == 0) {
        return;
    }
    if (hg_backend_is_device(backend)) {
        ggml_backend_tensor_set_async(backend, tensor, data, 0, nbytes);
    } else {
        ggml_backend_tensor_set(tensor, data, 0, nbytes);
    }
}
// 读取张量到 host
bool hg_read_tensor_2d_tb_f32(ggml_backend_t backend, ggml_tensor * t, std::vector<float> & out_tb) {
    out_tb.clear();
    if (!backend || !t || t->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t T      = t->ne[0];
    const int64_t B      = t->ne[1];
    const size_t  nb0    = t->nb[0];
    const size_t  nb1    = t->nb[1];
    const size_t  nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
        if (!ggml_backend_synchronize_status(backend)) {
            return false;
        }
    }
    out_tb.resize((size_t) T * (size_t) B);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t tt = 0; tt < T; ++tt) {
            const size_t  off                             = (size_t) tt * nb0 + (size_t) b * nb1;
            const float * p                               = reinterpret_cast<const float *>(raw.data() + off);
            out_tb[(size_t) tt + (size_t) T * (size_t) b] = *p;
        }
    }
    return true;
    // 读取张量到 host
}
void hg_tb_to_bt(const std::vector<float> & tb, int64_t T, int64_t B, std::vector<float> & bt_out) {
    bt_out.resize((size_t) B * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            bt_out[(size_t) b * (size_t) T + (size_t) t] = tb[(size_t) t + (size_t) T * (size_t) b];
            // 做维度转换
        }
    }
}
struct voc_hg2_cached_slot {
    voc_hg2_graph_binding binding;
    int64_t        T_mel               = -1;
    int64_t        Tc                  = -1;
    ggml_context * ctx                 = nullptr;
    ggml_cgraph *  gf                  = nullptr;
    ggml_tensor *  speech_upload_tcb   = nullptr;
    ggml_tensor *  cache_source_t1_b   = nullptr;
    ggml_tensor *  wave_t_b            = nullptr;
    ggml_tensor *  source_t1_b         = nullptr;
    ggml_tensor *  dsp_window          = nullptr;
    ggml_tensor *  dsp_window_sq       = nullptr;
    ggml_tensor *  dsp_nyq_sign        = nullptr;
    ggml_tensor *  dsp_dft_cos_t       = nullptr;
    ggml_tensor *  dsp_dft_sin_t       = nullptr;
    ggml_tensor *  dsp_istft_ola       = nullptr;
    ggml_tensor *  dsp_reflect_rev_idx = nullptr;
    ggml_tensor *  sine_harmonic_mul   = nullptr;

    ~voc_hg2_cached_slot() { clear(); }

    void clear() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        binding             = {};
        T_mel               = -1;
        Tc                  = -1;
        gf                  = nullptr;
        speech_upload_tcb   = nullptr;
        cache_source_t1_b   = nullptr;
        wave_t_b            = nullptr;
        source_t1_b         = nullptr;
        dsp_window          = nullptr;
        dsp_window_sq       = nullptr;
        dsp_nyq_sign        = nullptr;
        dsp_dft_cos_t       = nullptr;
        dsp_dft_sin_t       = nullptr;
        dsp_istft_ola       = nullptr;
        dsp_reflect_rev_idx = nullptr;
        sine_harmonic_mul   = nullptr;
    }

    bool upload_consts(ggml_backend_t backend, const hifigan2::hg2_hift_generator & gen) const {
        if (!backend) {
            return false;
        }
        const auto & dsp = gen.dsp;
        const auto & sg  = gen.source_nsf.sine_gen;
        auto upload_required = [&](ggml_tensor * t, const void * data, size_t nbytes) -> bool {
            if (!t || !t->buffer || !data || nbytes == 0) {
                return false;
            }
            ggml_backend_tensor_set(t, data, 0, nbytes);
            return true;
        };
        if (!upload_required(dsp_window,        dsp.host_window.data(),           dsp.host_window.size() * sizeof(float)) ||
            !upload_required(dsp_window_sq,     dsp.host_window_sq.data(),        dsp.host_window_sq.size() * sizeof(float)) ||
            !upload_required(dsp_nyq_sign,      dsp.host_nyq_sign.data(),         dsp.host_nyq_sign.size() * sizeof(float)) ||
            !upload_required(dsp_dft_cos_t,     dsp.host_dft_cos_t.data(),        dsp.host_dft_cos_t.size() * sizeof(float)) ||
            !upload_required(dsp_dft_sin_t,     dsp.host_dft_sin_t.data(),        dsp.host_dft_sin_t.size() * sizeof(float)) ||
            !upload_required(sine_harmonic_mul, sg.host_harmonic_mul.data(),      sg.host_harmonic_mul.size() * sizeof(float))) {
            return false;
        }
        if (!gen.use_cpu_custom_ops) {
            if (!upload_required(dsp_istft_ola, dsp.host_istft_ola_kernel.data(),
                                 dsp.host_istft_ola_kernel.size() * sizeof(float)) ||
                !upload_required(dsp_reflect_rev_idx, dsp.host_reflect_rev_idx.data(),
                                 dsp.host_reflect_rev_idx.size() * sizeof(int32_t))) {
                return false;
            }
        } else {
            if (dsp_istft_ola && dsp_istft_ola->buffer && !dsp.host_istft_ola_kernel.empty()) {
                ggml_backend_tensor_set(dsp_istft_ola, dsp.host_istft_ola_kernel.data(), 0,
                                        dsp.host_istft_ola_kernel.size() * sizeof(float));
            }
            if (dsp_reflect_rev_idx && dsp_reflect_rev_idx->buffer && !dsp.host_reflect_rev_idx.empty()) {
                ggml_backend_tensor_set(dsp_reflect_rev_idx, dsp.host_reflect_rev_idx.data(), 0,
                                        dsp.host_reflect_rev_idx.size() * sizeof(int32_t));
            }
        }
        return ggml_backend_synchronize_status(backend);
    }
};

}  // namespace

struct voc_hg2_exec_cache {
    static constexpr int kSecondChunkSlot = voc_hg2_cache_keys::kNumSlots;
    voc_hg2_cache_keys keys;
    voc_hg2_cached_slot slots[kSecondChunkSlot + 1];
    int active_slot = -1;
};

bool voc_hg2_graph_binding::bind(ggml_gallocr_t arena, ggml_context * ctx, ggml_cgraph * graph) {
    if (generation_ == ggml_gallocr_get_alloc_gen(arena)) {
        return true;
    }
    if (generation_ != 0) {
        // Arena growth invalidates tensor addresses. Clear the slot's metadata before
        // rebinding, leaving tensors in the model's weight context untouched.
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            t->data = nullptr;
            t->buffer = nullptr;
            t->extra = nullptr;
        }
        generation_ = 0;
    }
    if (!ggml_gallocr_alloc_graph(arena, graph)) {
        return false;
    }
    generation_ = ggml_gallocr_get_alloc_gen(arena);
    return true;
}

int voc_hg2_cache_keys::find(int64_t T_mel, int64_t Tc) {
    for (int i = 0; i < kNumSlots; ++i) {
        if (slots_[i].T_mel == T_mel && slots_[i].Tc == Tc) {
            if (i >= kDynamicSlot) {
                next_dynamic_ = i == kDynamicSlot ? kDynamicSlot + 1 : kDynamicSlot;
            }
            return i;
        }
    }
    return -1;
}

int voc_hg2_cache_keys::replacement(int64_t T_mel, int64_t Tc) const {
    if (T_mel == kFirstTmel && Tc == 0 && slots_[kFirstChunkSlot].T_mel < 0) {
        return kFirstChunkSlot;
    }
    if (T_mel == kSteadyTmel && Tc == kSteadyTc) {
        return kSteadySlot;
    }
    for (int i = kDynamicSlot; i < kNumSlots; ++i) {
        if (slots_[i].T_mel < 0) {
            return i;
        }
    }
    return next_dynamic_;
}

void voc_hg2_cache_keys::set(int slot, int64_t T_mel, int64_t Tc) {
    slots_[slot] = { T_mel, Tc };
    if (slot >= kDynamicSlot) {
        next_dynamic_ = slot == kDynamicSlot ? kDynamicSlot + 1 : kDynamicSlot;
    }
}

void voc_hg2_cache_keys::clear(int slot) {
    slots_[slot] = {};
}

namespace {
static bool voc_hg2_build_cached_slot(voc_hg2_model &       model,
                                      const voc_hg2_runner & runner,
                                      int64_t               T_mel,
                                      int64_t               Tc,
                                      voc_hg2_cached_slot & slot) {
    slot.clear();
    if (!model.hg2 || T_mel <= 0 || Tc < 0) {
        return false;
    }
    const int64_t B         = 1;
    const int64_t C         = 80;
    const size_t  max_nodes = (size_t) std::max<int64_t>(4096, 2048 + T_mel * 8);
    ggml_init_params params{};
    params.mem_size   = omni_t2w_ctx_mem_size(max_nodes, 1, max_nodes);
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    slot.ctx          = ggml_init(params);
    if (!slot.ctx) {
        return false;
    }
    slot.speech_upload_tcb = ggml_new_tensor_3d(slot.ctx, GGML_TYPE_F32, T_mel, C, B);
    ggml_set_input(slot.speech_upload_tcb);
    ggml_tensor * speech_feat_c80_t_b = ggml_cont(slot.ctx, ggml_permute(slot.ctx, slot.speech_upload_tcb, 1, 0, 2, 3));
    slot.cache_source_t1_b            = ggml_new_tensor_3d(slot.ctx, GGML_TYPE_F32, Tc, 1, B);
    ggml_set_input(slot.cache_source_t1_b);
    slot.gf = ggml_new_graph_custom(slot.ctx, max_nodes, false);
    if (!runner.voc_hg2_runner_build_graph(slot.ctx, slot.gf, speech_feat_c80_t_b, slot.cache_source_t1_b,
                                           &slot.wave_t_b, &slot.source_t1_b)) {
        slot.clear();
        return false;
    }
    ggml_set_output(slot.wave_t_b);
    ggml_set_output(slot.source_t1_b);

    auto & gen                = model.hg2->gen;
    slot.dsp_window           = gen.dsp.window;
    slot.dsp_window_sq        = gen.dsp.window_sq;
    slot.dsp_nyq_sign         = gen.dsp.nyq_sign;
    slot.dsp_dft_cos_t        = gen.dsp.dft_cos_t;
    slot.dsp_dft_sin_t        = gen.dsp.dft_sin_t;
    slot.dsp_istft_ola        = gen.dsp.istft_ola_kernel;
    slot.dsp_reflect_rev_idx  = gen.dsp.reflect_rev_idx;
    slot.sine_harmonic_mul    = gen.source_nsf.sine_gen.harmonic_mul;

    // Mark constant leaf tensors as persistent so gallocr never aliases them across graph compute calls.
    for (ggml_tensor * ct : { slot.dsp_window, slot.dsp_window_sq, slot.dsp_nyq_sign, slot.dsp_dft_cos_t,
                              slot.dsp_dft_sin_t, slot.dsp_istft_ola, slot.dsp_reflect_rev_idx,
                              slot.sine_harmonic_mul }) {
        if (ct) {
            ggml_set_input(ct);
            ggml_set_output(ct);
        }
    }
    slot.T_mel = T_mel;
    slot.Tc    = Tc;
    return true;
}

static bool voc_hg2_activate_slot(voc_hg2_model & model, voc_hg2_exec_cache & cache, int slot_idx) {
    if (slot_idx < 0 || slot_idx > voc_hg2_exec_cache::kSecondChunkSlot) {
        return false;
    }
    if (cache.active_slot == slot_idx) {
        return true;
    }
    voc_hg2_cached_slot & slot = cache.slots[slot_idx];
    if (!slot.ctx || !slot.gf || !model.galloc || !model.backend || !model.hg2) {
        return false;
    }
    cache.active_slot = -1;
    if (!slot.binding.bind(model.galloc, slot.ctx, slot.gf)) {
        LOG_ERROR("voc_hg2_activate_slot: ggml_gallocr_alloc_graph failed for T_mel=%lld Tc=%lld\n",
                  (long long) slot.T_mel, (long long) slot.Tc);
        return false;
    }
    // Other slots may have overwritten these addresses in the shared arena.
    if (!slot.upload_consts(model.backend, model.hg2->gen)) {
        return false;
    }
    cache.active_slot = slot_idx;
    return true;
}
}  // namespace

void voc_hg2_model::voc_hg2_model_set_num_threads(int32_t n_threads) {
    std::lock_guard<std::mutex> lock(exec_mutex_);
    if (cpu_pool_pinned_) {
        return;
    }
    const int32_t previous_threads = num_threads;
    num_threads = n_threads > 0 ? n_threads : omni_t2w_default_threads();
    if (!ggml_backend_is_cpu(backend)) {
        return;
    }
    if (num_threads > 1 && (!cpu_pool_ || previous_threads != num_threads)) {
        ggml_threadpool_params params = ggml_threadpool_params_default(num_threads);
        params.poll = 0; // Sleep between graphs instead of competing with LLM decode.
        auto * pool = ggml_threadpool_new(&params);
        ggml_backend_cpu_set_threadpool(backend, pool);
        cpu_pool_.reset(pool);
    } else if (num_threads == 1 && cpu_pool_) {
        ggml_backend_cpu_set_threadpool(backend, nullptr);
        cpu_pool_.reset();
    }
    ggml_backend_cpu_set_n_threads(backend, num_threads);
}

bool voc_hg2_backend_supports_graph_ops(ggml_backend_t backend) {
    if (!backend || ggml_backend_is_cpu(backend)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return false;
    }
    ggml_init_params p{};
    p.mem_size   = 64 * ggml_tensor_overhead() + 4096;
    p.mem_buffer = nullptr;
    p.no_alloc   = true;
    ggml_context * ctx = ggml_init(p);
    if (!ctx) {
        return false;
    }
    ggml_tensor * x1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 9);
    ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
    ggml_tensor * k1   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 4, 4);
    ggml_tensor * x3   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, 1);
    ggml_tensor * ktr  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 1, 16, 1);
    ggml_tensor * xtr  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 16);
    ggml_tensor * ops[] = {
        ggml_step(ctx, x1),
        ggml_elu(ctx, x1),
        ggml_leaky_relu(ctx, x1, 0.1f, false),
        ggml_sin(ctx, x1),
        ggml_cos(ctx, x1),
        ggml_sqr(ctx, x1),
        ggml_pad_ext(ctx, x3, 2, 0, 0, 0, 0, 0, 0, 0),
        ggml_im2col(ctx, k1, x3, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16),
        ggml_get_rows(ctx, x1, idx),
        ggml_conv_transpose_1d(ctx, ktr, xtr, 4, 0, 1),
    };
    bool ok = true;
    for (ggml_tensor * op : ops) {
        if (!ggml_backend_dev_supports_op(dev, op)) {
            std::fprintf(stderr, "voc_hg2_model: backend %s lacks support for op %s; falling back to CPU\n",
                         ggml_backend_name(backend), ggml_op_name(op->op));
            ok = false;
        }
    }
    ggml_free(ctx);
    return ok;
}

bool voc_hg2_backend_f16_mulmat_accumulates_f32(ggml_backend_t backend) {
    if (!backend || ggml_backend_is_cpu(backend)) {
        return true;
    }
    // Probe default-precision F16xF16 mul_mat with a tier-2 shape (M=16, N=128, K=64) matching
    // CausalHiFT conv1d GEMMs:
    //   a[k, m] = 1.0
    //   b[k, n] = 4096.0 for k in [0..3], 0.125 for k in [4..63]
    // FP32 accumulation produces exact 4*4096 + 60*0.125 = 16391.5.
    // FP16 accumulation swamps +0.125 against 4096.0 (ULP=4.0) / 16384.0 (ULP=16.0) -> 16384.0.
    constexpr int64_t K = 64;
    constexpr int64_t M = 16;
    constexpr int64_t N = 128;
    ggml_init_params p{};
    p.mem_size   = 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false) + 64 * 1024;
    p.mem_buffer = nullptr;
    p.no_alloc   = true;
    ggml_context * ctx = ggml_init(p);
    if (!ctx) {
        return false;
    }
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
    ggml_set_input(a);
    ggml_set_input(b);
    ggml_tensor * d = ggml_mul_mat(ctx, a, b);
    ggml_set_output(d);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    if (!gf) {
        ggml_free(ctx);
        return false;
    }
    ggml_build_forward_expand(gf, d);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc || !ggml_gallocr_alloc_graph(galloc, gf)) {
        if (galloc) {
            ggml_gallocr_free(galloc);
        }
        ggml_free(ctx);
        return false;
    }

    const ggml_fp16_t h_one  = ggml_fp32_to_fp16(1.0f);
    const ggml_fp16_t h_big  = ggml_fp32_to_fp16(4096.0f);
    const ggml_fp16_t h_tiny = ggml_fp32_to_fp16(0.125f);
    std::vector<ggml_fp16_t> ha(static_cast<size_t>(K * M), h_one);
    std::vector<ggml_fp16_t> hb(static_cast<size_t>(K * N), h_tiny);
    for (int64_t col = 0; col < N; ++col) {
        for (int64_t k = 0; k < 4; ++k) {
            hb[static_cast<size_t>(col * K + k)] = h_big;
        }
    }
    ggml_backend_tensor_set(a, ha.data(), 0, ha.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, hb.size() * sizeof(ggml_fp16_t));
    bool ok = ggml_backend_synchronize_status(backend) &&
              ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    float got = 0.0f;
    if (ok) {
        ggml_backend_tensor_get(d, &got, 0, sizeof(float));
        ok = ggml_backend_synchronize_status(backend);
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return ok && std::isfinite(got) && std::fabs(got - 16391.5f) < 0.25f;
}

double voc_hg2_resolve_slow_gpu_fallback_ms(const char * env_val, double chunk_audio_ms, bool weights_are_f16) {
    if (env_val && env_val[0] != '\0') {
        if (omni_t2w_env_is_disabled(env_val)) {
            return 0.0;
        }
        errno = 0;
        char *       end = nullptr;
        const double v   = std::strtod(env_val, &end);
        if (errno == 0 && end != env_val && std::isfinite(v)) {
            while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
                ++end;
            }
            if (*end == '\0') {
                if (v <= 0.0) {
                    return 0.0;
                }
                return std::min(v, 600000.0);
            }
        }
    }
    // Derive default budget dynamically from chunk audio duration and weight bandwidth ratio:
    // F16 vocoder on fast mobile GPUs runs well under 0.15x realtime (vs ~0.37x on 4T CPU),
    // while non-fast-MM/slow GPUs exceed 0.40x. F32 weights take ~2x bandwidth on both GPU and CPU.
    if (chunk_audio_ms > 0.0 && std::isfinite(chunk_audio_ms)) {
        return chunk_audio_ms * (weights_are_f16 ? 0.28 : 0.55);
    }
    return 0.0;
}

bool voc_hg2_model::uses_vulkan() const {
    return omni_t2w_backend_is_vulkan(backend);
}

bool voc_hg2_model::voc_hg2_model_init_from_gguf(const std::string & gguf_path_in,
                                                 const std::string & device,
                                                 int32_t             num_threads_in,
                                                 int64_t             first_mel_frames,
                                                 const duplex_cpu::stage & cpu_budget) {
    voc_hg2_model_free();
    gguf_path   = gguf_path_in;
    num_threads = num_threads_in > 0 ? num_threads_in : omni_t2w_default_threads();
    if (first_mel_frames <= 0) {
        first_mel_frames = voc_hg2_cache_keys::kFirstTmel;
    }
    std::string backend_name;
    // Reflect padding and cumsum are lowered to standard ops, so Vulkan is supported
    // whenever the Vulkan device implements all required vocoder ops (probed below).
    backend = omni_t2w_init_backend(device, /*allow_vulkan=*/true, backend_name, "voc_hg2_model");
    if (backend && !voc_hg2_backend_supports_graph_ops(backend)) {
        ggml_backend_free(backend);
        backend = omni_t2w_init_backend("cpu", /*allow_vulkan=*/false, backend_name, "voc_hg2_model");
    }
    if (!backend) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to init backend\n");
        voc_hg2_model_free();
        return false;
    }

    const bool is_cpu = ggml_backend_is_cpu(backend);
    if (is_cpu && cpu_budget.threads > 0) {
        cpu_pool_.reset(duplex_cpu::make_pool(cpu_budget));
        if (cpu_pool_) {
            cpu_pool_pinned_ = true;
            num_threads = cpu_budget.threads;
            ggml_backend_cpu_set_threadpool(backend, cpu_pool_.get());
            ggml_backend_cpu_set_n_threads(backend, num_threads);
            std::fprintf(stderr, "Duplex vocoder: %d pinned CPU threads\n", num_threads);
        }
    }
    voc_hg2_model_set_num_threads(num_threads);
    if (is_cpu && num_threads > 1) {
        std::fprintf(stderr, "voc_hg2_model: CPU backend using %d threads\n", num_threads);
    }

    auto loader = std::make_shared<hifigan2::hg2_gguf_model_loader>();
    if (!loader->hg_gguf_model_loader_load_from_file(gguf_path, backend)) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to load gguf: %s\n", gguf_path.c_str());
        voc_hg2_model_free();
        return false;
    }

    hg2 = std::make_shared<hifigan2::hg2_model>();
    if (!hg2->hg_model_bind_from_loader(*loader)) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to bind weights\n");
        voc_hg2_model_free();
        return false;
    }
    hg2->gen.use_cpu_custom_ops = is_cpu;
    weights_f16_ = (hg2->gen.conv_pre_weight && hg2->gen.conv_pre_weight->type == GGML_TYPE_F16) ||
                   (hg2->gen.up0_weight && hg2->gen.up0_weight->type == GGML_TYPE_F16);

    if (!is_cpu) {
        const char * prec_env = std::getenv("OMNI_VOC_MULMAT_PREC");
        const std::string prec_mode = prec_env ? omni_t2w_to_lower(prec_env) : "";
        if (prec_mode == "f32") {
            hg2->gen.force_f32_mulmat_prec     = true;
            hg2->gen.f16_acc_promote_sensitive = true;
        } else if (prec_mode == "default") {
            hg2->gen.force_f32_mulmat_prec     = false;
            hg2->gen.f16_acc_promote_sensitive = false;
        } else if (weights_f16_) {
            const bool f32_acc = voc_hg2_backend_f16_mulmat_accumulates_f32(backend);
            hg2->gen.f16_acc_promote_sensitive = !f32_acc;
            if (!f32_acc) {
                std::fprintf(stderr,
                             "[voc_hg2_model] backend %s uses FP16 mul_mat accumulation; promoting sensitive vocoder layers (f0/pre/up0/post) to FP32\n",
                             ggml_backend_name(backend));
            }
        }
    }

    weights_owner = loader;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    galloc                          = ggml_gallocr_new(buft);
    if (!galloc) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to create gallocr\n");
        voc_hg2_model_free();
        return false;
    }

    // Size the shared arena with the steady-state graph first so switching between first and steady
    // chunks never triggers arena reallocation.
    using keys = voc_hg2_cache_keys;
    auto cache = std::make_shared<voc_hg2_exec_cache>();
    voc_hg2_runner tmp_runner{ this };
    if (voc_hg2_build_cached_slot(*this, tmp_runner, keys::kSteadyTmel, keys::kSteadyTc, cache->slots[keys::kSteadySlot])) {
        cache->keys.set(keys::kSteadySlot, keys::kSteadyTmel, keys::kSteadyTc);
    }
    if (voc_hg2_build_cached_slot(*this, tmp_runner, first_mel_frames, 0, cache->slots[keys::kFirstChunkSlot])) {
        cache->keys.set(keys::kFirstChunkSlot, first_mel_frames, 0);
    }
    const int second_slot = voc_hg2_exec_cache::kSecondChunkSlot;
    if (first_mel_frames < keys::kFirstTmel) {
        // The second short window prepends the eight mel frames and source
        // samples retained by the first. Keep its graph through final tails.
        const int64_t second_mel_frames = first_mel_frames + flow::Token2Wav::kMelCacheLen;
        (void) voc_hg2_build_cached_slot(*this, tmp_runner, second_mel_frames, keys::kSteadyTc, cache->slots[second_slot]);
    }

    const bool do_vk_warmup = omni_t2w_backend_is_vulkan(backend) &&
                              !omni_t2w_env_is_disabled(std::getenv("OMNI_VOC_WARMUP"));
    if (do_vk_warmup && cache->slots[keys::kSteadySlot].gf) {
        auto warm_slot = [&](int slot_idx, double & elapsed_ms) -> bool {
            elapsed_ms = 0.0;
            if (!voc_hg2_activate_slot(*this, *cache, slot_idx)) {
                return false;
            }
            const auto & slot = cache->slots[slot_idx];
            const std::vector<float> zero_mel(static_cast<size_t>(ggml_nelements(slot.speech_upload_tcb)), 0.0f);
            hg_backend_tensor_set(backend, slot.speech_upload_tcb, zero_mel.data(),
                                  zero_mel.size() * sizeof(float));
            if (slot.Tc > 0 && slot.cache_source_t1_b) {
                const std::vector<float> zero_src(static_cast<size_t>(ggml_nelements(slot.cache_source_t1_b)), 0.0f);
                hg_backend_tensor_set(backend, slot.cache_source_t1_b, zero_src.data(),
                                      zero_src.size() * sizeof(float));
            }
            if (!ggml_backend_synchronize_status(backend)) {
                return false;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const ggml_status st = ggml_backend_graph_compute(backend, slot.gf);
            if (st != GGML_STATUS_SUCCESS || !ggml_backend_synchronize_status(backend)) {
                return false;
            }
            elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        };

        double jit_ms    = 0.0;
        double steady_ms = 0.0;
        // Call 1 compiles SPIR-V pipelines; Call 2 measures post-JIT steady latency for slow-GPU gating.
        if (!warm_slot(keys::kSteadySlot, jit_ms) || !warm_slot(keys::kSteadySlot, steady_ms)) {
            LOG_ERROR("voc_hg2_model_init_from_gguf: Vulkan warmup failed\n");
            voc_hg2_model_free();
            return false;
        }
        const double steady_audio_ms =
            1000.0 * static_cast<double>(omni::flow::Token2Mel::kChunkMain *
                                         omni::flow::Token2Mel::kMelFramesPerToken *
                                         hifigan2::hg2_hift_generator::HG2_SAMPLES_PER_MEL) /
            static_cast<double>(hifigan2::hg2_hift_generator::HG2_SAMPLING_RATE);
        const double threshold_ms = voc_hg2_resolve_slow_gpu_fallback_ms(
            std::getenv("OMNI_VOC_SLOW_GPU_FALLBACK_MS"), steady_audio_ms, weights_f16_);
        if (threshold_ms > 0.0 && steady_ms > threshold_ms) {
            std::fprintf(stderr,
                         "[voc_hg2_model] slow Vulkan GPU detected during warmup (%.1f ms > %.1f ms); falling back to CPU\n",
                         steady_ms, threshold_ms);
            const bool cpu_ok = voc_hg2_model_init_from_gguf(gguf_path_in, "cpu", num_threads_in,
                                                             first_mel_frames, cpu_budget);
            if (cpu_ok) {
                warmup_slow_gpu_fallback_done_ = true;
            }
            return cpu_ok;
        }
        if (cache->slots[second_slot].gf) {
            double second_ms = 0.0;
            if (!warm_slot(second_slot, second_ms)) {
                LOG_ERROR("voc_hg2_model_init_from_gguf: Vulkan second-chunk warmup failed\n");
                voc_hg2_model_free();
                return false;
            }
        }
        if (cache->slots[keys::kFirstChunkSlot].gf) {
            double first_ms = 0.0;
            if (!warm_slot(keys::kFirstChunkSlot, first_ms)) {
                LOG_ERROR("voc_hg2_model_init_from_gguf: Vulkan first-chunk warmup failed\n");
                voc_hg2_model_free();
                return false;
            }
        }
    } else {
        if (cache->slots[keys::kSteadySlot].gf) {
            auto & steady = cache->slots[keys::kSteadySlot];
            (void) steady.binding.bind(galloc, steady.ctx, steady.gf);
        }
        if (cache->slots[second_slot].gf) {
            (void) voc_hg2_activate_slot(*this, *cache, second_slot);
        }
        if (cache->slots[keys::kFirstChunkSlot].gf) {
            (void) voc_hg2_activate_slot(*this, *cache, keys::kFirstChunkSlot);
        }
    }
    exec_cache = std::move(cache);

    return true;
}
void voc_hg2_model::voc_hg2_model_free() {
    if (cpu_pool_) {
        ggml_backend_cpu_set_threadpool(backend, nullptr);
        cpu_pool_.reset();
    }
    exec_cache.reset();
    weights_owner.reset();
    hg2.reset();
    if (galloc) {
        ggml_gallocr_free(galloc);
        galloc = nullptr;
    }
    if (backend) {
        ggml_backend_free(backend);
        backend = nullptr;
    }
    cpu_pool_pinned_               = false;
    weights_f16_                   = false;
    warmup_slow_gpu_fallback_done_ = false;
    last_compute_ms_               = 0.0;
    gguf_path.clear();
    num_threads = 1;
}
bool voc_hg2_runner::voc_hg2_runner_build_graph(ggml_context * ctx,
                                                ggml_cgraph *  gf,
                                                ggml_tensor *  speech_feat_c80_t_b,
                                                ggml_tensor *  cache_source_t1_b,
                                                ggml_tensor ** out_wave_t_b,
                                                ggml_tensor ** out_source_t1_b) const {
    if (!model || !model->hg2 || !ctx || !gf || !speech_feat_c80_t_b || !cache_source_t1_b || !out_wave_t_b ||
        !out_source_t1_b) {
        return false;
    }
    model->hg2->gen.dsp.hg_stft16_params_init(ctx);
    model->hg2->gen.source_nsf.sine_gen.sine_amp         = 0.1f;
    model->hg2->gen.source_nsf.sine_gen.noise_std        = 0.003f;
    model->hg2->gen.source_nsf.sine_gen.voiced_threshold = 10.0f;
    model->hg2->gen.source_nsf.sine_gen.flag_for_pulse   = false;
    model->hg2->gen.source_nsf.sine_gen.hg_sine_gen2_init(ctx, 8);
    ggml_tensor * wave_t_b    = nullptr;
    ggml_tensor * source_t1_b = nullptr;
    if (!model->hg2->gen.build_graph_forward(ctx, speech_feat_c80_t_b, cache_source_t1_b, &wave_t_b, &source_t1_b)) {
        return false;
    }
    wave_t_b    = ggml_cont(ctx, wave_t_b);
    source_t1_b = ggml_cont(ctx, source_t1_b);
    ggml_build_forward_expand(gf, wave_t_b);
    ggml_build_forward_expand(gf, source_t1_b);
    *out_wave_t_b    = wave_t_b;
    *out_source_t1_b = source_t1_b;
    return true;
}
bool voc_hg2_runner::voc_hg2_runner_eval(const std::vector<float> & speech_feat_bct,
                                         int64_t                    T_mel,
                                         std::vector<float> &       out_wave_bt,
                                         int64_t &                  out_T_audio) const {
    std::vector<float> out_source_dummy;
    int64_t            out_T_source_dummy = 0;
    std::vector<float> empty_cache;
    return voc_hg2_runner_eval_stream(speech_feat_bct, T_mel, empty_cache, 0, out_wave_bt, out_T_audio,
                                      out_source_dummy, out_T_source_dummy);
}
bool voc_hg2_runner::voc_hg2_runner_eval_stream(const std::vector<float> & speech_feat_bct,
                                                int64_t                    T_mel,
                                                const std::vector<float> & cache_source_bt1,
                                                int64_t                    Tc,
                                                std::vector<float> &       out_wave_bt,
                                                int64_t &                  out_T_audio,
                                                std::vector<float> &       out_source_bt1,
                                                int64_t &                  out_T_source,
                                                int64_t                    max_source_samples) const {
    out_wave_bt.clear();
    out_T_audio = 0;
    out_source_bt1.clear();
    out_T_source = 0;
    if (!model || !model->hg2 || !model->backend || !model->galloc || !model->exec_cache) {
        return false;
    }
    const int64_t B = 1;
    const int64_t C = 80;
    if (T_mel <= 0) {
        return false;
    }
    if (speech_feat_bct.size() != (size_t) (B * C * T_mel)) {
        LOG_ERROR( "voc_hg2_runner_eval_stream: invalid speech_feat_bct size\n");
        return false;
    }
    if (Tc < 0 || max_source_samples < 0) {
        return false;
    }
    if (!(Tc == 0 && cache_source_bt1.empty()) && (int64_t) cache_source_bt1.size() != Tc * B) {
        LOG_ERROR( "voc_hg2_runner_eval_stream: invalid cache_source_bt1 size\n");
        return false;
    }

    std::lock_guard<std::mutex> lock(model->exec_mutex_);
    model->last_compute_ms_ = 0.0;
    auto & cache = *model->exec_cache;
    int target_slot;
    {
        omni::flow::profile::ScopeTimer _t("voc.build_alloc");
        const auto & second = cache.slots[voc_hg2_exec_cache::kSecondChunkSlot];
        target_slot = second.T_mel == T_mel && second.Tc == Tc
            ? voc_hg2_exec_cache::kSecondChunkSlot : cache.keys.find(T_mel, Tc);
        if (target_slot < 0) {
            target_slot = cache.keys.replacement(T_mel, Tc);
            if (cache.active_slot == target_slot) {
                cache.active_slot = -1;
            }
            cache.keys.clear(target_slot);
            if (!voc_hg2_build_cached_slot(*model, *this, T_mel, Tc, cache.slots[target_slot])) {
                return false;
            }
            cache.keys.set(target_slot, T_mel, Tc);
        }
        if (!voc_hg2_activate_slot(*model, cache, target_slot)) {
            return false;
        }
    }

    const voc_hg2_cached_slot & slot = cache.slots[target_slot];
    {
        omni::flow::profile::ScopeTimer _t("voc.upload");
        hg_backend_tensor_set(model->backend, slot.speech_upload_tcb, speech_feat_bct.data(),
                              speech_feat_bct.size() * sizeof(float));
        if (Tc > 0) {
            hg_backend_tensor_set(model->backend, slot.cache_source_t1_b, cache_source_bt1.data(),
                                  cache_source_bt1.size() * sizeof(float));
        }
    }
    if (omni::flow::profile::print_graph_enabled()) {
        static std::atomic<bool> printed{ false };
        bool                     expected = false;
        if (printed.compare_exchange_strong(expected, true)) {
            std::fprintf(stderr, "[profile] ===== vocoder (HiFiGAN2) graph =====\n");
            std::fprintf(stderr, "[profile] n_nodes=%d\n", ggml_graph_n_nodes(slot.gf));
            ggml_graph_print(slot.gf);
        }
    }
    {
        omni::flow::profile::ScopeTimer _t("voc.compute");
        const auto        t_comp0 = std::chrono::steady_clock::now();
        const ggml_status st      = ggml_backend_graph_compute(model->backend, slot.gf);
        model->last_compute_ms_   = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_comp0).count();
        if (st != GGML_STATUS_SUCCESS) {
            LOG_ERROR( "voc_hg2_runner_eval_stream: ggml_backend_graph_compute failed\n");
            return false;
        }
    }

    omni::flow::profile::ScopeTimer _download_timer("voc.download");
    const int64_t wave_len = slot.wave_t_b->ne[0];
    if (B == 1 && slot.wave_t_b->type == GGML_TYPE_F32 && ggml_is_contiguous(slot.wave_t_b)) {
        out_wave_bt.resize((size_t) wave_len);
        if (wave_len > 0) {
            ggml_backend_tensor_get(slot.wave_t_b, out_wave_bt.data(), 0, (size_t) wave_len * sizeof(float));
        }
    } else {
        std::vector<float> wave_tb;
        if (!hg_read_tensor_2d_tb_f32(model->backend, slot.wave_t_b, wave_tb)) {
            out_wave_bt.clear();
            return false;
        }
        hg_tb_to_bt(wave_tb, wave_len, B, out_wave_bt);
    }

    // The graph builder materializes the mono F32 source as a contiguous tensor.
    const int64_t source_len      = slot.source_t1_b->ne[0];
    const int64_t read_source_len = std::min(source_len, max_source_samples);
    out_source_bt1.resize((size_t) read_source_len);
    if (read_source_len > 0) {
        ggml_backend_tensor_get(slot.source_t1_b, out_source_bt1.data(),
                                (size_t) (source_len - read_source_len) * sizeof(float),
                                (size_t) read_source_len * sizeof(float));
    }
    if (!ggml_backend_synchronize_status(model->backend)) {
        LOG_ERROR("voc_hg2_runner_eval_stream: backend sync failed after output readback\n");
        out_wave_bt.clear();
        out_source_bt1.clear();
        out_T_audio  = 0;
        out_T_source = 0;
        return false;
    }
    out_T_audio  = wave_len;
    out_T_source = read_source_len;
    return true;
}
}  // namespace vocoder
}  // namespace omni




namespace omni {
namespace flow {
// 用于将GGUF张量绑定到运行时模块参数
bool bind_flow_extra_weights(const flowExtraModelLoaderGGUF & loader, flowCausalMaskedDiffWithXvec & flow) {
    ggml_tensor * emb_w = loader.get_tensor("input_embedding.weight");
    ggml_tensor * spk_w = loader.get_tensor("spk_embed_affine_layer.weight");
    ggml_tensor * spk_b = loader.get_tensor("spk_embed_affine_layer.bias");
    ggml_tensor * prj_w = loader.get_tensor("encoder_proj.weight");
    ggml_tensor * prj_b = loader.get_tensor("encoder_proj.bias");
    if (!emb_w || !spk_w || !spk_b || !prj_w || !prj_b) {
        LOG_ERROR( "bind_flow_extra_weights: missing required tensors\n");
        LOG_ERROR( "  input_embedding.weight=%p\n", (void *) emb_w);
        LOG_ERROR( "  spk_embed_affine_layer.weight=%p bias=%p\n", (void *) spk_w, (void *) spk_b);
        LOG_ERROR( "  encoder_proj.weight=%p bias=%p\n", (void *) prj_w, (void *) prj_b);
        return false;
    }
    flow.set_parameters(emb_w, spk_w, spk_b, prj_w, prj_b);
    return true;
}
// 用于绑定flow_matching(DiT/CFM)权重
bool bind_flow_matching_weights(flow_matching::fmFlowMatchingModelLoaderGGUF & loader,
                                flow_matching::fmDiT &                         dit) {
    flow_matching::fmTimestepEmbedder * te = dit.timestep_embedder();
    if (!te) {
        LOG_ERROR( "bind_flow_matching_weights: timestep_embedder is null\n");
        return false;
    }
    te->set_parameters(
        loader.get_tensor("estimator.t_embedder.mlp.0.weight"), loader.get_tensor("estimator.t_embedder.mlp.0.bias"),
        loader.get_tensor("estimator.t_embedder.mlp.2.weight"), loader.get_tensor("estimator.t_embedder.mlp.2.bias"));
    dit.set_parameters(loader.get_tensor("estimator.in_proj.weight"), loader.get_tensor("estimator.in_proj.bias"));
    auto & blocks = dit.blocks();
    const int depth = (int) blocks.size();
    // Phase 2.3: env gate for fused QKV (evaluated dynamically so runtime/tests can toggle cleanly).
    const bool fused_env_on  = !omni_t2w_env_is_disabled(std::getenv("OMNI_T2W_FUSED_QKV"));
    const bool fused_enabled = fused_env_on && depth > 0 && dit.hidden_size() > 0 &&
                               loader.build_fused_qkv(depth, dit.hidden_size());
    const auto & fused_qkv = loader.fused_qkv();
    // 按block索引绑定每层注意力/卷积/MLP参数
    for (int i = 0; i < depth; ++i) {
        flow_matching::fmDiTBlock * blk = blocks[(size_t) i];
        if (!blk) {
            LOG_ERROR( "bind_flow_matching_weights: null block at %d\n", i);
            return false;
        }
        blk->set_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.weight"),
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.bias"));
        ggml_tensor * qkv_w = nullptr;
        ggml_tensor * qkv_b = nullptr;
        if (fused_enabled && (size_t) i < fused_qkv.size()) {
            qkv_w = fused_qkv[(size_t) i].weight;
            qkv_b = fused_qkv[(size_t) i].bias;
        }
        blk->set_attention_parameters(
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.proj.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.proj.bias"), qkv_w, qkv_b);
        blk->set_conv_parameters(loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.1.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.1.bias"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.6.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.6.bias"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.bias"));
        blk->set_mlp_parameters(loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc1.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc1.bias"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc2.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc2.bias"));
    }
    flow_matching::fmFinalLayer * fl = dit.final_layer();
    if (!fl) {
        LOG_ERROR( "bind_flow_matching_weights: final_layer is null\n");
        return false;
    }
    fl->set_parameters(loader.get_tensor("estimator.final_layer.adaLN_modulation.1.weight"),
                       loader.get_tensor("estimator.final_layer.adaLN_modulation.1.bias"), nullptr, nullptr,
                       loader.get_tensor("estimator.final_layer.linear.weight"),
                       loader.get_tensor("estimator.final_layer.linear.bias"));
    return true;
}
// 用于绑定upsample_encoder_v2权重
bool bind_upsample_encoder_weights(const upsample_encoder_v2::ueUpsampleEncoderModelLoaderGGUF & loader,
                                   upsample_encoder_v2::ueUpsampleConformerEncoderV2 &           encoder) {
    using namespace upsample_encoder_v2;
    {
        std::shared_ptr<ueLinearNoSubsampling> e = encoder.embed();
        if (!e) {
            LOG_ERROR( "bind_upsample_encoder_weights: embed is null\n");
            return false;
        }
        e->set_parameters(loader.get_tensor("embed.out.0.weight"), loader.get_tensor("embed.out.0.bias"),
                          loader.get_tensor("embed.out.1.weight"), loader.get_tensor("embed.out.1.bias"));
    }
    {
        std::shared_ptr<uePreLookaheadLayer> pl = encoder.pre_lookahead_layer();
        if (!pl) {
            LOG_ERROR( "bind_upsample_encoder_weights: pre_lookahead_layer is null\n");
            return false;
        }
        pl->set_parameters(
            loader.get_tensor("pre_lookahead_layer.conv1.weight"), loader.get_tensor("pre_lookahead_layer.conv1.bias"),
            loader.get_tensor("pre_lookahead_layer.conv2.weight"), loader.get_tensor("pre_lookahead_layer.conv2.bias"));
    }
    {
        auto & layers = encoder.encoders();
        // encoder主干层参数绑定
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> & layer = layers[(size_t) i];
            if (!layer) {
                LOG_ERROR( "bind_upsample_encoder_weights: null encoder layer %d\n", (int) i);
                return false;
            }
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn = layer->feed_forward();
            if (!att || !ffn) {
                LOG_ERROR( "bind_upsample_encoder_weights: null submodule in encoders.%d\n", (int) i);
                return false;
            }
            layer->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    {
        std::shared_ptr<ueUpsample1D> up = encoder.up_layer();
        if (!up) {
            LOG_ERROR( "bind_upsample_encoder_weights: up_layer is null\n");
            return false;
        }
        up->set_parameters(loader.get_tensor("up_layer.conv.weight"), loader.get_tensor("up_layer.conv.bias"));
    }
    {
        std::shared_ptr<ueLinearNoSubsampling> ue = encoder.up_embed();
        if (!ue) {
            LOG_ERROR( "bind_upsample_encoder_weights: up_embed is null\n");
            return false;
        }
        ue->set_parameters(loader.get_tensor("up_embed.out.0.weight"), loader.get_tensor("up_embed.out.0.bias"),
                           loader.get_tensor("up_embed.out.1.weight"), loader.get_tensor("up_embed.out.1.bias"));
    }
    {
        auto & layers = encoder.up_encoders();
        // up_encoder层参数绑定
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> & layer = layers[(size_t) i];
            if (!layer) {
                LOG_ERROR( "bind_upsample_encoder_weights: null up_encoder layer %d\n", (int) i);
                return false;
            }
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn = layer->feed_forward();
            if (!att || !ffn) {
                LOG_ERROR( "bind_upsample_encoder_weights: null submodule in up_encoders.%d\n", (int) i);
                return false;
            }
            layer->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    encoder.set_after_norm_parameters(loader.get_tensor("after_norm.weight"), loader.get_tensor("after_norm.bias"));
    return true;
}
}  // namespace flow
}  // namespace omni
namespace omni {
namespace flow {
namespace {
static void flow_extra_gguf_free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
static void flow_extra_gguf_free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
static void flow_extra_gguf_free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
}  // namespace
flowExtraModelLoaderGGUF::flowExtraModelLoaderGGUF() = default;
flowExtraModelLoaderGGUF::~flowExtraModelLoaderGGUF() {
    reset();
}
void flowExtraModelLoaderGGUF::reset() {
    tensors_.clear();
    flow_extra_gguf_free_backend_buffer(buf_weights_);
    buf_weights_ = nullptr;
    flow_extra_gguf_free_ggml_context(ctx_data_);
    ctx_data_ = nullptr;
    flow_extra_gguf_free_ggml_context(ctx_meta_);
    ctx_meta_ = nullptr;
    flow_extra_gguf_free_gguf_context(ctx_gguf_);
    ctx_gguf_ = nullptr;
    backend_ = nullptr;
    path_.clear();
}
bool flowExtraModelLoaderGGUF::load_from_file(const std::string & gguf_path, ggml_backend_t backend) {
    reset();
    if (!backend) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: backend is null\n");
        return false;
    }
    backend_ = backend;
    path_    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf_ = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta_ = meta;
    if (!ctx_meta_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: gguf meta ctx is null: %s\n", gguf_path.c_str());
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf_);
    if (n_tensors <= 0) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf_) + gguf_get_tensor_offset(ctx_gguf_, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = (size_t) (n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data_              = ggml_init(data_params);
    if (!ctx_data_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: failed to init ctx_data\n");
        return false;
    }
    tensors_.reserve((size_t) n_tensors);
    std::vector<ggml_tensor *> to_load;
    to_load.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta_, name);
        if (!meta_tensor) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: missing meta tensor: %s\n", name);
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data_, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors_.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    buf_weights_                    = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data_, buft);
    if (!buf_weights_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: failed to open file stream: %s\n", gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    for (ggml_tensor * t : to_load) {
        if (!t || !t->name) {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), (std::streamsize) nbytes);
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), (std::streamsize) nbytes);
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
        if (!fin) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: read failed for tensor: %s\n", t->name);
            return false;
        }
    }
    return true;
}
ggml_tensor * flowExtraModelLoaderGGUF::get_tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace flow
}  // namespace omni
namespace omni {
namespace flow {
flowGGUFModelLoader::flowGGUFModelLoader() = default;
flowGGUFModelLoader::~flowGGUFModelLoader() {
    reset();
}
void flowGGUFModelLoader::reset() {
    flow_.reset();
    decoder_.reset();
    estimator_.reset();
    encoder_model_.reset();
    encoder_weights_.reset();
    flow_matching_.reset();
    flow_extra_.reset();
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    encoder_pre_lookahead_len_ = 3;
}
bool flowGGUFModelLoader::init_backend(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_t2w_init_backend(device, /*allow_vulkan=*/true, backend_name_, "flowGGUFModelLoader");
    if (!backend_) {
        LOG_ERROR( "flowGGUFModelLoader: failed to init backend\n");
        return false;
    }
    return true;
}
bool flowGGUFModelLoader::bind_all() {
    if (!flow_extra_ || !flow_matching_ || !encoder_weights_) {
        return false;
    }
    if (!encoder_model_ || !estimator_ || !decoder_ || !flow_) {
        return false;
    }
    if (!bind_upsample_encoder_weights(*encoder_weights_, *encoder_model_)) {
        LOG_ERROR( "flowGGUFModelLoader: bind_upsample_encoder_weights failed\n");
        return false;
    }
    if (!bind_flow_matching_weights(*flow_matching_, *estimator_)) {
        LOG_ERROR( "flowGGUFModelLoader: bind_flow_matching_weights failed\n");
        return false;
    }
    if (!bind_flow_extra_weights(*flow_extra_, *flow_)) {
        LOG_ERROR( "flowGGUFModelLoader: bind_flow_extra_weights failed\n");
        return false;
    }
    return true;
}
bool flowGGUFModelLoader::load_from_gguf(const std::string & encoder_gguf_path,
                                         const std::string & flow_matching_gguf_path,
                                         const std::string & flow_extra_gguf_path,
                                         const std::string & device) {
    reset();
    if (!init_backend(device)) {
        return false;
    }
    encoder_weights_ = std::make_unique<upsample_encoder_v2::ueUpsampleEncoderModelLoaderGGUF>();
    if (!encoder_weights_->load_from_file(encoder_gguf_path, backend_)) {
        LOG_ERROR( "flowGGUFModelLoader: failed to load encoder gguf: %s\n", encoder_gguf_path.c_str());
        reset();
        return false;
    }
    flow_matching_ = std::make_unique<flow_matching::fmFlowMatchingModelLoaderGGUF>();
    if (!flow_matching_->load_from_file(flow_matching_gguf_path, backend_)) {
        LOG_ERROR( "flowGGUFModelLoader: failed to load flow_matching gguf: %s\n",
                     flow_matching_gguf_path.c_str());
        reset();
        return false;
    }
    flow_extra_ = std::make_unique<flowExtraModelLoaderGGUF>();
    if (!flow_extra_->load_from_file(flow_extra_gguf_path, backend_)) {
        LOG_ERROR( "flowGGUFModelLoader: failed to load flow_extra gguf: %s\n", flow_extra_gguf_path.c_str());
        reset();
        return false;
    }
    encoder_pre_lookahead_len_ = 3;
    if (ggml_tensor * pl_w = encoder_weights_->get_tensor("pre_lookahead_layer.conv1.weight")) {
        const int64_t K = pl_w->ne[0];
        if (K >= 1) {
            encoder_pre_lookahead_len_ = (int32_t) (K - 1);
        }
    }
    encoder_model_ = std::make_shared<upsample_encoder_v2::ueUpsampleConformerEncoderV2>(
        512, 512, encoder_pre_lookahead_len_, 6, 4, 2, 2.0f, 8, true, 2048, 0.0f, 0.0f, 0.0f, true);
    estimator_ = std::make_shared<flow_matching::fmDiT>(320, 80, 4.0f, 16, 8, 64, 512);
    decoder_ = std::make_shared<flow_matching::fmCausalConditionalCFM>(estimator_, 0.7f);
    flow_ = std::make_shared<flowCausalMaskedDiffWithXvec>(512, 80, 192, 6561, encoder_model_, decoder_);
    if (!bind_all()) {
        LOG_ERROR( "flowGGUFModelLoader: bind_all failed\n");
        reset();
        return false;
    }
    decoder_->reset_stream_state();
    return true;
}
}  // namespace flow
}  // namespace omni


namespace omni {
namespace flow {
namespace {
// 用于统一后端张量写入策略(CPU/GPU)
bool runner_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
void backend_tensor_set(ggml_backend_t backend,
                                      ggml_tensor *  tensor,
                                      const void *   data,
                                      size_t         size_bytes) {
    if (!backend || !tensor || !data) {
        return;
    }
    if (runner_backend_is_device(backend)) {
        ggml_backend_tensor_set_async(backend, tensor, data, 0, size_bytes);
    } else {
        ggml_backend_tensor_set(tensor, data, 0, size_bytes);
    }
}
bool runner_read_tensor_bytes(ggml_backend_t backend, ggml_tensor * t, std::vector<uint8_t> & out) {
    out.clear();
    if (!backend || !t) {
        return false;
    }
    const size_t n = ggml_nbytes(t);
    out.resize(n);
    ggml_backend_tensor_get(t, out.data(), 0, n);
    if (!ggml_backend_synchronize_status(backend)) {
        out.clear();
        return false;
    }
    return true;
}
void runner_bc_to_cb(const float * bc, int64_t B, int64_t C, std::vector<float> & cb_out) {
    cb_out.resize((size_t) B * (size_t) C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            cb_out[(size_t) c + (size_t) C * (size_t) b] = bc[(size_t) b * (size_t) C + (size_t) c];
        }
    }
}
void runner_bt_to_tb(const int32_t * bt, int64_t B, int64_t T, std::vector<int32_t> & tb_out) {
    tb_out.resize((size_t) B * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            tb_out[(size_t) t + (size_t) T * (size_t) b] = bt[(size_t) b * (size_t) T + (size_t) t];
        }
    }
}
void runner_btc_to_ctb(const float * btc, int64_t B, int64_t T, int64_t C, std::vector<float> & ctb_out) {
    ctb_out.resize((size_t) B * (size_t) T * (size_t) C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < C; ++c) {
                const size_t idx_btc = (size_t) b * (size_t) T * (size_t) C + (size_t) t * (size_t) C + (size_t) c;
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                ctb_out[idx_ctb]     = btc[idx_btc];
            }
        }
    }
}
void runner_ctb_to_bct(const std::vector<float> & ctb, int64_t C, int64_t T, int64_t B, std::vector<float> & bct_out) {
    bct_out.resize((size_t) B * (size_t) C * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                const size_t idx_bct = (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T + (size_t) t;
                bct_out[idx_bct]     = ctb[idx_ctb];
            }
        }
    }
}
void runner_build_cosine_t_span(int n_timesteps, std::vector<float> & t_span_out) {
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    t_span_out.resize((size_t) steps + 1);
    constexpr float kPi = 3.14159265358979323846f;
    for (int i = 0; i <= steps; ++i) {
        const float u          = (float) i / (float) steps;
        t_span_out[(size_t) i] = 1.0f - std::cos(u * 0.5f * kPi);
    }
}
void runner_fill_noise_ctb(std::mt19937 &       gen,
                    std::vector<float> & noise_ctb,
                    int64_t              C,
                    int64_t              T,
                    int64_t              B,
                    float                temperature) {
    noise_ctb.resize((size_t) C * (size_t) T * (size_t) B);
    const int64_t total = C * T * B;
    // Per-session std::mt19937(42): deterministic across runs and 100% thread-safe across instances.
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < total; ++i) {
        noise_ctb[(size_t) i] = temperature * dist(gen);
    }
}
struct runner_constant_input {
    ggml_tensor * tensor;
    std::vector<float> host_data;
};

void runner_collect_enc_stream_pos(ggml_context *                                                             ctx,
                                   const std::shared_ptr<upsample_encoder_v2::ueUpsampleConformerEncoderV2> & enc,
                                   std::vector<runner_constant_input> &                                       out) {
    if (!ctx || !enc) {
        return;
    }
    std::shared_ptr<upsample_encoder_v2::ueLinearNoSubsampling> embed = enc->embed();
    if (!embed || !embed->pos_enc()) {
        return;
    }
    std::shared_ptr<upsample_encoder_v2::ueEspnetRelPositionalEncoding> pe = embed->pos_enc();
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const char * name = t->name;
        if (!name) {
            continue;
        }
        if (std::strcmp(name, "ue_uce_pos_stream1") != 0 && std::strcmp(name, "ue_uce_pos_stream2") != 0) {
            continue;
        }
        runner_constant_input entry;
        entry.tensor       = t;
        const int32_t size = (int32_t) ((t->ne[1] + 1) / 2);
        pe->position_encoding_host(size, entry.host_data);
        out.push_back(std::move(entry));
    }
}
// Give immutable leaves a dedicated arena range across all graphs in the
// session. INPUT allocates them before scratch, and OUTPUT prevents reuse.
bool runner_bind_stream_graphs(ggml_backend_t backend, ggml_gallocr_t arena, ggml_cgraph * graph,
                               const std::vector<runner_constant_input> & constants) {
    for (const auto & input : constants) {
        ggml_set_input(input.tensor);
        ggml_set_output(input.tensor);
    }
    if (!ggml_gallocr_alloc_graph(arena, graph)) {
        return false;
    }
    for (const auto & input : constants) {
        if (input.tensor->buffer) {
            ggml_backend_tensor_set(input.tensor, input.host_data.data(), 0, input.host_data.size() * sizeof(float));
        }
    }
    return !backend || ggml_backend_synchronize_status(backend);
}

ggml_tensor * runner_collect_cfm_inputs(ggml_context * ctx, int call_id, int n_timesteps,
                                        std::vector<runner_constant_input> & constants) {
    char noise_name[64];
    std::snprintf(noise_name, sizeof(noise_name), "fm_cfm_noise_chunk%d", call_id);

    std::vector<float> t_span;
    runner_build_cosine_t_span(n_timesteps, t_span);
    for (size_t step = 0; step + 1 < t_span.size(); ++step) {
        char name[80];
        std::snprintf(name, sizeof(name), "fm_cfm_t_in_chunk%d_step%zu", call_id, step);
        if (auto * t = ggml_get_tensor(ctx, name)) {
            constants.push_back({t, std::vector<float>(ggml_nelements(t), t_span[step])});
        }
    }
    return ggml_get_tensor(ctx, noise_name);
}

void runner_feed_cfm_noise(ggml_backend_t backend, ggml_tensor * noise, std::mt19937 & gen,
                           float temperature, std::vector<float> & buffer) {
    if (noise) {
        runner_fill_noise_ctb(gen, buffer, noise->ne[0], noise->ne[1], noise->ne[2], temperature);
        backend_tensor_set(backend, noise, buffer.data(), buffer.size() * sizeof(float));
    }
}
int64_t runner_n_elements_approx(const ggml_tensor * t) {
    if (!t) {
        return 0;
    }
    const int nd = ggml_n_dims(t);
    int64_t   n  = t->ne[0];
    if (nd > 1) {
        n *= t->ne[1];
    }
    if (nd > 2) {
        n *= t->ne[2];
    }
    if (nd > 3) {
        n *= t->ne[3];
    }
    return n;
}
ggml_tensor * runner_slice_time_dim1_4d(ggml_context * ctx, ggml_tensor * x, int64_t t0, int64_t tlen) {
    const size_t  off = x->nb[1] * (size_t) t0;
    ggml_tensor * v   = ggml_view_4d(ctx, x, x->ne[0], tlen, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], off);
    return ggml_cont(ctx, v);
}
}  // namespace
// 用于上下文/计算图与流式缓存张量
// 提前定义 streamSessionEncOnly，让 reset()/reset_stream() 能引用其 clear()。
// 实现细节（build graph / 字段语义）在 inference_chunk_encoder_only 处一并说明。
struct flowGGUFModelRunner::streamSessionEncOnly {
    ggml_context *  ctx     = nullptr;
    ggml_gallocr_t  galloc  = nullptr;
    int64_t         B               = 0;
    int64_t         T_chunk_token   = 0;
    ggml_tensor *   spk_cb              = nullptr;
    ggml_tensor *   chunk_token_ids_tb  = nullptr;
    ggml_tensor *   conf_cnn_cache      = nullptr;
    ggml_tensor *   conf_att_cache      = nullptr;
    ggml_tensor *   out_mu_ctb_nonlast  = nullptr;
    ggml_tensor *   out_mu_ctb_last     = nullptr;
    ggml_tensor *   out_spk_proj_cb     = nullptr;
    ggml_cgraph *   gf_nonlast = nullptr;
    ggml_cgraph *   gf_last    = nullptr;
    void clear() {
        if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
        if (ctx)    { ggml_free(ctx);    ctx    = nullptr; }
        *this = streamSessionEncOnly();
    }
};
bool flowStreamCacheHost::upload(ggml_backend_t backend, ggml_tensor * conf_cnn, ggml_tensor * conf_att,
                                 ggml_tensor * est_cnn, ggml_tensor * est_att) const {
    backend_tensor_set(backend, conf_cnn, conformer_cnn_cache.data(), conformer_cnn_cache.size());
    backend_tensor_set(backend, conf_att, conformer_att_cache.data(), conformer_att_cache.size());
    backend_tensor_set(backend, est_cnn, estimator_cnn_cache.data(), estimator_cnn_cache.size());
    backend_tensor_set(backend, est_att, estimator_att_cache.data(), estimator_att_cache.size());
    return ggml_backend_synchronize_status(backend);
}

static bool runner_use_staged_ode(ggml_backend_t backend) {
    const char * env = std::getenv("OMNI_T2W_STAGED_ODE");
    if (omni_t2w_env_is_disabled(env)) {
        return false;
    }
    if (omni_t2w_env_is_enabled(env)) {
        return true;
    }
    // Staged per-ODE-step execution enables fine-grained vulkan_mtx yielding on Vulkan
    // and keeps CPU parity testable, while preserving CUDA's single-slot CUDA graph cache.
    return backend != nullptr && !omni_t2w_backend_is_cuda(backend);
}

bool runner_precompute_dit_ada(ggml_backend_t                                     backend,
                               const std::shared_ptr<flow_matching::fmDiT> &      estimator,
                               int64_t                                            B_total,
                               int                                                n_timesteps,
                               ggml_context * &                                   out_ada_ctx,
                               ggml_backend_buffer_t &                            out_ada_buf,
                               std::vector<flow_matching::fmPrecomputedStepAda> & out_ada) {
    out_ada.clear();
    if (out_ada_buf) {
        ggml_backend_buffer_free(out_ada_buf);
        out_ada_buf = nullptr;
    }
    if (out_ada_ctx) {
        ggml_free(out_ada_ctx);
        out_ada_ctx = nullptr;
    }
    if (omni_t2w_env_is_disabled(std::getenv("OMNI_T2W_PRECOMPUTE_ADA"))) {
        return false;
    }
    if (!backend || !estimator || B_total <= 0 || n_timesteps <= 0) {
        return false;
    }
    const auto & blocks      = estimator->blocks();
    auto *       t_embedder  = estimator->timestep_embedder();
    auto *       final_layer = estimator->final_layer();
    const int    depth       = static_cast<int>(blocks.size());
    if (!t_embedder || !final_layer || depth <= 0) {
        return false;
    }

    const size_t n_nodes_est = static_cast<size_t>(n_timesteps) * static_cast<size_t>(depth * 16 + 64);
    ggml_init_params p{};
    p.mem_size   = omni_t2w_ctx_mem_size(n_nodes_est, 1, n_nodes_est);
    p.mem_buffer = nullptr;
    p.no_alloc   = true;
    ggml_context * tmp_ctx = ggml_init(p);
    if (!tmp_ctx) {
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(tmp_ctx, n_nodes_est, false);
    if (!gf) {
        ggml_free(tmp_ctx);
        return false;
    }

    std::vector<float> t_span;
    runner_build_cosine_t_span(n_timesteps, t_span);

    std::vector<ggml_tensor *> t_inputs(static_cast<size_t>(n_timesteps), nullptr);
    struct step_outputs {
        std::vector<ggml_tensor *> blocks;
        ggml_tensor *              final_ada = nullptr;
    };
    std::vector<step_outputs> tmp_outs(static_cast<size_t>(n_timesteps));

    for (int s = 0; s < n_timesteps; ++s) {
        ggml_tensor * t_in = ggml_new_tensor_1d(tmp_ctx, GGML_TYPE_F32, B_total);
        if (!t_in) {
            ggml_free(tmp_ctx);
            return false;
        }
        ggml_set_input(t_in);
        t_inputs[static_cast<size_t>(s)] = t_in;

        ggml_tensor * t_emb = t_embedder->build_forward_graph(tmp_ctx, t_in);
        if (!t_emb) {
            ggml_free(tmp_ctx);
            return false;
        }
        ggml_tensor * t_emb_3d = ggml_reshape_3d(tmp_ctx, t_emb, estimator->hidden_size(), 1, t_emb->ne[1]);
        tmp_outs[static_cast<size_t>(s)].blocks.resize(static_cast<size_t>(depth), nullptr);
        for (int bi = 0; bi < depth; ++bi) {
            ggml_tensor * ada = blocks[static_cast<size_t>(bi)]->build_ada_graph(tmp_ctx, t_emb_3d);
            if (!ada) {
                ggml_free(tmp_ctx);
                return false;
            }
            ggml_set_output(ada);
            ggml_build_forward_expand(gf, ada);
            tmp_outs[static_cast<size_t>(s)].blocks[static_cast<size_t>(bi)] = ada;
        }
        ggml_tensor * f_ada = final_layer->build_ada_graph(tmp_ctx, t_emb_3d);
        if (!f_ada) {
            ggml_free(tmp_ctx);
            return false;
        }
        ggml_set_output(f_ada);
        ggml_build_forward_expand(gf, f_ada);
        tmp_outs[static_cast<size_t>(s)].final_ada = f_ada;
    }

    ggml_gallocr_t tmp_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!tmp_galloc || !ggml_gallocr_alloc_graph(tmp_galloc, gf)) {
        if (tmp_galloc) {
            ggml_gallocr_free(tmp_galloc);
        }
        ggml_free(tmp_ctx);
        return false;
    }

    for (int s = 0; s < n_timesteps; ++s) {
        std::vector<float> t_vals(static_cast<size_t>(B_total), t_span[static_cast<size_t>(s)]);
        ggml_backend_tensor_set(t_inputs[static_cast<size_t>(s)], t_vals.data(), 0, t_vals.size() * sizeof(float));
    }
    if (!ggml_backend_synchronize_status(backend)) {
        ggml_gallocr_free(tmp_galloc);
        ggml_free(tmp_ctx);
        return false;
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(tmp_galloc);
        ggml_free(tmp_ctx);
        return false;
    }

    // Store precomputed adaLN tensors in a dedicated immutable backend buffer
    // outside the session graph scratch arena so ggml_gallocr treats them as
    // read-only weight buffers and can never alias or overwrite them across chunks.
    const size_t n_ada_tensors = static_cast<size_t>(n_timesteps) * static_cast<size_t>(depth + 1);
    ggml_init_params ada_p{};
    ada_p.mem_size   = (n_ada_tensors + 8) * ggml_tensor_overhead();
    ada_p.mem_buffer = nullptr;
    ada_p.no_alloc   = true;
    ggml_context * local_ctx = ggml_init(ada_p);
    if (!local_ctx) {
        ggml_gallocr_free(tmp_galloc);
        ggml_free(tmp_ctx);
        return false;
    }

    std::vector<flow_matching::fmPrecomputedStepAda> local_ada(static_cast<size_t>(n_timesteps));
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> uploads;
    uploads.reserve(n_ada_tensors);

    auto capture_tensor = [&](ggml_tensor * src) -> ggml_tensor * {
        ggml_tensor * dst = ggml_new_tensor_3d(local_ctx, GGML_TYPE_F32, src->ne[0], src->ne[1], src->ne[2]);
        if (!dst) {
            return nullptr;
        }
        std::vector<float> host(static_cast<size_t>(ggml_nelements(src)));
        ggml_backend_tensor_get(src, host.data(), 0, host.size() * sizeof(float));
        uploads.push_back({ dst, std::move(host) });
        return dst;
    };

    bool ok = true;
    for (int s = 0; s < n_timesteps && ok; ++s) {
        local_ada[static_cast<size_t>(s)].blocks.resize(static_cast<size_t>(depth), nullptr);
        for (int bi = 0; bi < depth; ++bi) {
            ggml_tensor * dst = capture_tensor(tmp_outs[static_cast<size_t>(s)].blocks[static_cast<size_t>(bi)]);
            if (!dst) {
                ok = false;
                break;
            }
            local_ada[static_cast<size_t>(s)].blocks[static_cast<size_t>(bi)] = dst;
        }
        if (ok) {
            ggml_tensor * f_dst = capture_tensor(tmp_outs[static_cast<size_t>(s)].final_ada);
            if (!f_dst) {
                ok = false;
            } else {
                local_ada[static_cast<size_t>(s)].final_ada = f_dst;
            }
        }
    }

    if (ok && !ggml_backend_synchronize_status(backend)) {
        ok = false;
    }

    ggml_gallocr_free(tmp_galloc);
    ggml_free(tmp_ctx);
    if (!ok) {
        ggml_free(local_ctx);
        return false;
    }

    ggml_backend_buffer_t local_buf = ggml_backend_alloc_ctx_tensors(local_ctx, backend);
    if (!local_buf) {
        ggml_free(local_ctx);
        return false;
    }
    for (const auto & item : uploads) {
        ggml_backend_tensor_set(item.first, item.second.data(), 0, item.second.size() * sizeof(float));
    }
    if (!ggml_backend_synchronize_status(backend)) {
        ggml_backend_buffer_free(local_buf);
        ggml_free(local_ctx);
        return false;
    }

    out_ada_ctx = local_ctx;
    out_ada_buf = local_buf;
    out_ada     = std::move(local_ada);
    return true;
}

struct flowGGUFModelRunner::streamSession {
    struct ChunkPlan {
        ggml_tensor * token_ids_tb    = nullptr;
        ggml_tensor * noise_ctb       = nullptr;
        ggml_tensor * out_feat_ctb    = nullptr;
        // Monolithic mode:
        ggml_cgraph * gf_mono         = nullptr;
        int           call_id_mono    = -1;
        // Staged mode (gf_enc -> gf_ode[0] -> ... -> gf_ode[n_timesteps-1]):
        ggml_cgraph *              gf_enc          = nullptr;
        std::vector<ggml_cgraph *> gf_ode;
        ggml_tensor *              staged_cond_cat = nullptr;
        ggml_tensor *              x_state[2]      = { nullptr, nullptr };

        bool ready(bool staged) const {
            if (!token_ids_tb || !noise_ctb || !out_feat_ctb) {
                return false;
            }
            if (!staged) {
                return gf_mono != nullptr;
            }
            if (!gf_enc || gf_ode.empty()) {
                return false;
            }
            for (ggml_cgraph * g : gf_ode) {
                if (!g) {
                    return false;
                }
            }
            return true;
        }
    };

    ggml_context *        ctx     = nullptr;
    ggml_gallocr_t        galloc  = nullptr;
    ggml_context *        ada_ctx = nullptr;
    ggml_backend_buffer_t ada_buf = nullptr;
    int64_t B              = 0;
    int64_t T_prompt_token = 0;
    int64_t T_prompt_mel   = 0;
    int64_t T_chunk_token  = 0;
    int     n_timesteps    = 0;
    float   temperature    = 1.0f;
    bool    staged_mode    = false;
    bool    use_flash_attn = false;
    ggml_tensor * prompt_token_ids_tb = nullptr;
    ggml_tensor * prompt_mel_ctb      = nullptr;
    ggml_tensor * spk_cb              = nullptr;
    ggml_tensor * chunk_token_ids_tb  = nullptr;
    ggml_tensor * first_token_ids_tb  = nullptr;
    ggml_tensor * conf_cnn_cache      = nullptr;
    ggml_tensor * conf_att_cache      = nullptr;
    ggml_tensor * est_cnn_cache       = nullptr;
    ggml_tensor * est_att_cache       = nullptr;
    // Shared staging buffers for transactional staged ODE execution:
    ggml_tensor *              staged_conf_cnn = nullptr;
    ggml_tensor *              staged_conf_att = nullptr;
    std::vector<ggml_tensor *> staged_est_cnn_steps;  // size = max(0, n_timesteps - 1)
    std::vector<flow_matching::fmPrecomputedStepAda> precomputed_ada;

    ggml_cgraph * gf_setup    = nullptr;
    int           call_id_setup = -1;
    ggml_tensor * noise_setup = nullptr;

    ChunkPlan plan_nonlast;
    ChunkPlan plan_last;
    ChunkPlan plan_first;

    std::mt19937         noise_gen{ 42 };
    std::vector<int32_t> token_tb_buf;
    std::vector<float>   spk_cb_buf;
    std::vector<float>   noise_ctb_buf;
    std::vector<float>   feat_ctb_buf;

    bool init_staging_tensors(int depth) {
        staged_conf_cnn = ggml_dup_tensor(ctx, conf_cnn_cache);
        staged_conf_att = ggml_dup_tensor(ctx, conf_att_cache);
        if (!staged_conf_cnn || !staged_conf_att) {
            return false;
        }
        ggml_set_output(staged_conf_cnn);
        ggml_set_output(staged_conf_att);

        const int n_stage_steps = std::max(0, n_timesteps - 1);
        staged_est_cnn_steps.assign(static_cast<size_t>(n_stage_steps), nullptr);
        for (int s = 0; s < n_stage_steps; ++s) {
            ggml_tensor * sc = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
                                                  est_cnn_cache->ne[0], est_cnn_cache->ne[1],
                                                  depth, est_cnn_cache->ne[3]);
            if (!sc) {
                return false;
            }
            ggml_set_output(sc);
            staged_est_cnn_steps[static_cast<size_t>(s)] = sc;
        }
        return true;
    }

    bool build_chunk_plan(const std::shared_ptr<flowCausalMaskedDiffWithXvec> &           model,
                          const std::shared_ptr<flow_matching::fmCausalConditionalCFM> &  decoder,
                          ggml_tensor *                                                   token_ids,
                          bool                                                            final,
                          ggml_cgraph *                                                   gf_alloc,
                          size_t                                                          mono_graph_nodes,
                          size_t                                                          stage_graph_nodes,
                          int                                                             mono_call_id,
                          std::vector<runner_constant_input> &                            constants,
                          ChunkPlan &                                                     plan) {
        plan = ChunkPlan();
        plan.token_ids_tb = token_ids;
        flow_matching::fmCFMCache est_in;
        est_in.clear();
        est_in.cnn_cache = est_cnn_cache;
        est_in.att_cache = est_att_cache;

        const bool has_ada = static_cast<int>(precomputed_ada.size()) == n_timesteps;
        const auto trim_cache = [&](ggml_tensor * src, const ggml_tensor * dst) {
            const int64_t len = dst->ne[1];
            return src->ne[1] > len ? runner_slice_time_dim1_4d(ctx, src, src->ne[1] - len, len) : src;
        };

        if (!staged_mode) {
            flow_matching::fmCFMCache est_out;
            est_out.clear();
            auto out = model->build_inference_chunk_graph(
                ctx, token_ids, spk_cb, final, conf_cnn_cache, conf_att_cache, &est_in,
                n_timesteps, temperature, &est_out, /*reuse_trimmed_att_cache=*/true,
                has_ada ? &precomputed_ada : nullptr, use_flash_attn);
            if (!out.feat_ctb || !out.conformer_cnn_cache || !out.conformer_att_cache ||
                !est_out.cnn_cache || !est_out.att_cache) {
                return false;
            }
            const std::pair<ggml_tensor *, ggml_tensor *> caches[] = {
                { out.conformer_cnn_cache, conf_cnn_cache },
                { trim_cache(out.conformer_att_cache, conf_att_cache), conf_att_cache },
                { est_out.cnn_cache, est_cnn_cache },
                { trim_cache(est_out.att_cache, est_att_cache), est_att_cache },
            };
            plan.out_feat_ctb = out.feat_ctb;
            plan.call_id_mono = mono_call_id;
            plan.gf_mono      = ggml_new_graph_custom(ctx, mono_graph_nodes, false);
            if (!plan.gf_mono) {
                return false;
            }
            ggml_build_forward_expand(plan.gf_mono, plan.out_feat_ctb);
            ggml_build_forward_expand(gf_alloc, plan.out_feat_ctb);
            for (const auto & [src, dst] : caches) {
                if (src == dst) {
                    continue;
                }
                if (!ggml_are_same_shape(src, dst)) {
                    return false;
                }
                ggml_tensor * update = ggml_cpy(ctx, src, dst);
                ggml_build_forward_expand(plan.gf_mono, update);
                ggml_build_forward_expand(gf_alloc, update);
            }
            plan.noise_ctb = runner_collect_cfm_inputs(ctx, mono_call_id, n_timesteps, constants);
            return plan.ready(false);
        }

        // Staged mode: Stage 0 = encoder + cond_cat; Stages 1..n_timesteps = per-ODE-step subgraphs.
        // Persistent caches (conf_*, est_*) are mutated ONLY in the final ODE stage so mid-chunk
        // failures leave stream state completely intact.
        auto enc_out = model->build_inference_chunk_encoder_only_graph(
            ctx, token_ids, spk_cb, final, conf_cnn_cache, conf_att_cache);
        if (!enc_out.mu_ctb || !enc_out.spk_proj_cb || !enc_out.conformer_cnn_cache || !enc_out.conformer_att_cache) {
            return false;
        }
        ggml_tensor * cond_ctb = ggml_scale(ctx, enc_out.mu_ctb, 0.0f);
        ggml_tensor * cond_cat = decoder->build_chunk_cond_cat(ctx, enc_out.mu_ctb, enc_out.spk_proj_cb, cond_ctb);
        if (!cond_cat) {
            return false;
        }
        ggml_tensor * conf_att_trim = trim_cache(enc_out.conformer_att_cache, conf_att_cache);
        if (!ggml_are_same_shape(enc_out.conformer_cnn_cache, staged_conf_cnn) ||
            !ggml_are_same_shape(conf_att_trim, staged_conf_att)) {
            return false;
        }

        const int64_t C_mel = enc_out.mu_ctb->ne[0];
        const int64_t T_mel = enc_out.mu_ctb->ne[1];
        plan.staged_cond_cat = ggml_dup_tensor(ctx, cond_cat);
        plan.x_state[0]      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C_mel, T_mel, B);
        plan.x_state[1]      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C_mel, T_mel, B);
        if (!plan.staged_cond_cat || !plan.x_state[0] || !plan.x_state[1]) {
            return false;
        }
        ggml_set_output(plan.staged_cond_cat);
        ggml_set_input(plan.x_state[0]);
        ggml_set_output(plan.x_state[0]);
        ggml_set_output(plan.x_state[1]);
        plan.noise_ctb    = plan.x_state[0];
        plan.out_feat_ctb = plan.x_state[n_timesteps % 2];

        plan.gf_enc = ggml_new_graph_custom(ctx, stage_graph_nodes, false);
        if (!plan.gf_enc) {
            return false;
        }
        ggml_tensor * cpy_cond = ggml_cpy(ctx, cond_cat, plan.staged_cond_cat);
        ggml_tensor * cpy_ccnn = ggml_cpy(ctx, enc_out.conformer_cnn_cache, staged_conf_cnn);
        ggml_tensor * cpy_catt = ggml_cpy(ctx, conf_att_trim, staged_conf_att);
        for (ggml_tensor * node : { cpy_cond, cpy_ccnn, cpy_catt }) {
            ggml_build_forward_expand(plan.gf_enc, node);
            ggml_build_forward_expand(gf_alloc, node);
        }

        const int64_t att_cap       = omni_t2w_fm_att_cache_max_t();
        const int64_t last_att_len  = est_att_cache->ne[1];
        const bool    keep_att_cache = last_att_len > 0 &&
            (att_cap == last_att_len || att_cap - last_att_len >= T_mel);

        std::vector<float> t_span;
        runner_build_cosine_t_span(n_timesteps, t_span);
        plan.gf_ode.assign(static_cast<size_t>(n_timesteps), nullptr);
        std::vector<ggml_tensor *> staged_att_steps;

        for (int step = 0; step < n_timesteps; ++step) {
            const float dt = t_span[static_cast<size_t>(step + 1)] - t_span[static_cast<size_t>(step)];
            const flow_matching::fmPrecomputedStepAda * step_ada =
                has_ada ? &precomputed_ada[static_cast<size_t>(step)] : nullptr;
            ggml_tensor * t_in = nullptr;
            if (!step_ada) {
                t_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * B);
                if (!t_in) {
                    return false;
                }
                constants.push_back({ t_in, std::vector<float>(static_cast<size_t>(2 * B), t_span[static_cast<size_t>(step)]) });
            }
            ggml_tensor * step_cnn = nullptr;
            ggml_tensor * step_att = nullptr;
            ggml_tensor * x_next   = decoder->build_ode_step_graph(
                ctx, plan.x_state[step % 2], plan.staged_cond_cat, t_in, step, dt,
                &est_in, keep_att_cache, step_ada, use_flash_attn,
                &step_cnn, keep_att_cache ? nullptr : &step_att);
            if (!x_next || !step_cnn || (!keep_att_cache && !step_att)) {
                return false;
            }
            ggml_cgraph * gf_step = ggml_new_graph_custom(ctx, stage_graph_nodes, false);
            if (!gf_step) {
                return false;
            }
            plan.gf_ode[static_cast<size_t>(step)] = gf_step;
            ggml_tensor * cpy_x = ggml_cpy(ctx, x_next, plan.x_state[(step + 1) % 2]);
            ggml_build_forward_expand(gf_step, cpy_x);
            ggml_build_forward_expand(gf_alloc, cpy_x);

            if (step < n_timesteps - 1) {
                if (!ggml_are_same_shape(step_cnn, staged_est_cnn_steps[static_cast<size_t>(step)])) {
                    return false;
                }
                ggml_tensor * cpy_scnn = ggml_cpy(ctx, step_cnn, staged_est_cnn_steps[static_cast<size_t>(step)]);
                ggml_build_forward_expand(gf_step, cpy_scnn);
                ggml_build_forward_expand(gf_alloc, cpy_scnn);
                if (!keep_att_cache) {
                    ggml_tensor * s_att = ggml_dup_tensor(ctx, step_att);
                    if (!s_att) {
                        return false;
                    }
                    ggml_set_output(s_att);
                    staged_att_steps.push_back(s_att);
                    ggml_tensor * cpy_satt = ggml_cpy(ctx, step_att, s_att);
                    ggml_build_forward_expand(gf_step, cpy_satt);
                    ggml_build_forward_expand(gf_alloc, cpy_satt);
                }
            } else {
                // Final ODE stage: atomically commit staged conformer caches and all per-step estimator caches.
                // Pass final step_cnn (and step_att when !keep_att_cache) directly so tree_concat has a
                // direct graph dependency edge on this stage's outputs.
                ggml_tensor * cpy_commit_ccnn = ggml_cpy(ctx, staged_conf_cnn, conf_cnn_cache);
                ggml_tensor * cpy_commit_catt = ggml_cpy(ctx, staged_conf_att, conf_att_cache);
                std::vector<ggml_tensor *> cnn_parts = staged_est_cnn_steps;
                cnn_parts.push_back(step_cnn);
                ggml_tensor * full_ecnn = flow_matching::fmCausalConditionalCFM::tree_concat_tensors(
                    ctx, std::move(cnn_parts), 2);
                if (!full_ecnn || !ggml_are_same_shape(full_ecnn, est_cnn_cache)) {
                    return false;
                }
                ggml_tensor * cpy_commit_ecnn = ggml_cpy(ctx, full_ecnn, est_cnn_cache);
                for (ggml_tensor * node : { cpy_commit_ccnn, cpy_commit_catt, cpy_commit_ecnn }) {
                    ggml_build_forward_expand(gf_step, node);
                    ggml_build_forward_expand(gf_alloc, node);
                }
                if (!keep_att_cache) {
                    std::vector<ggml_tensor *> att_parts = staged_att_steps;
                    att_parts.push_back(step_att);
                    ggml_tensor * full_eatt = flow_matching::fmCausalConditionalCFM::tree_concat_tensors(
                        ctx, std::move(att_parts), 2);
                    ggml_tensor * eatt_trim = trim_cache(full_eatt, est_att_cache);
                    if (!eatt_trim || !ggml_are_same_shape(eatt_trim, est_att_cache)) {
                        return false;
                    }
                    ggml_tensor * cpy_commit_eatt = ggml_cpy(ctx, eatt_trim, est_att_cache);
                    ggml_build_forward_expand(gf_step, cpy_commit_eatt);
                    ggml_build_forward_expand(gf_alloc, cpy_commit_eatt);
                }
            }
        }
        return plan.ready(true);
    }

    bool exec_chunk_plan(ggml_backend_t                 backend,
                         const ChunkPlan &              plan,
                         bool                           disable_cuda_graph,
                         std::unique_lock<std::mutex> * vulkan_lock,
                         double &                       compute_ms_out) const {
        compute_ms_out = 0.0;
        using clock = std::chrono::steady_clock;
        if (!staged_mode) {
            if (disable_cuda_graph) {
                omni_set_cuda_disable_graph(backend, /*disable=*/true);
            }
            const auto        t0 = clock::now();
            const ggml_status st = ggml_backend_graph_compute(backend, plan.gf_mono);
            compute_ms_out       = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            if (disable_cuda_graph) {
                omni_set_cuda_disable_graph(backend, /*disable=*/false);
            }
            return st == GGML_STATUS_SUCCESS;
        }

        const bool is_vulkan = omni_t2w_backend_is_vulkan(backend);
        const int  yield_us  = Token2Mel::resolve_step_yield_us(
            std::getenv("OMNI_T2W_STEP_YIELD"), std::getenv("OMNI_T2W_STEP_YIELD_US"));
        auto yield_vulkan_lock = [&]() -> bool {
            if (!is_vulkan || !vulkan_lock || !vulkan_lock->owns_lock() || yield_us < 0) {
                return true;
            }
            if (!ggml_backend_synchronize_status(backend)) {
                return false;
            }
            vulkan_lock->unlock();
            if (yield_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(yield_us));
            } else {
                std::this_thread::yield();
            }
            vulkan_lock->lock();
            return true;
        };

        {
            const auto        t0 = clock::now();
            const ggml_status st = ggml_backend_graph_compute(backend, plan.gf_enc);
            compute_ms_out += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            if (st != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        for (size_t step = 0; step < plan.gf_ode.size(); ++step) {
            if (!yield_vulkan_lock()) {
                return false;
            }
            const auto        t0 = clock::now();
            const ggml_status st = ggml_backend_graph_compute(backend, plan.gf_ode[step]);
            compute_ms_out += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            if (st != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        return true;
    }

    bool matches_host_caches(const flowStreamCacheHost & host) const {
        const auto matches = [](const ggml_tensor * t, const std::vector<int64_t> & ne,
                                const std::vector<uint8_t> & bytes) {
            return t && ne.size() <= GGML_MAX_DIMS && std::equal(ne.begin(), ne.end(), t->ne) &&
                std::all_of(t->ne + ne.size(), t->ne + GGML_MAX_DIMS, [](int64_t dim) { return dim == 1; }) &&
                ggml_nbytes(t) == bytes.size();
        };
        return matches(conf_cnn_cache, host.conformer_cnn_ne, host.conformer_cnn_cache) &&
            matches(conf_att_cache, host.conformer_att_ne, host.conformer_att_cache) &&
            matches(est_cnn_cache, host.estimator_cnn_ne, host.estimator_cnn_cache) &&
            matches(est_att_cache, host.estimator_att_ne, host.estimator_att_cache);
    }

    bool upload_host_caches(ggml_backend_t backend, const flowStreamCacheHost & host) {
        backend_tensor_set(backend, spk_cb, spk_cb_buf.data(), spk_cb_buf.size() * sizeof(float));
        if (!host.upload(backend, conf_cnn_cache, conf_att_cache, est_cnn_cache, est_att_cache)) {
            LOG_ERROR("%s: failed to upload Token2Mel prompt caches\n", __func__);
            clear();
            return false;
        }
        return true;
    }

    void clear() {
        if (galloc) {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        if (ada_buf) {
            ggml_backend_buffer_free(ada_buf);
            ada_buf = nullptr;
        }
        if (ada_ctx) {
            ggml_free(ada_ctx);
            ada_ctx = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        *this = streamSession();
    }
};
flowGGUFModelRunner::flowGGUFModelRunner() = default;
flowGGUFModelRunner::~flowGGUFModelRunner() {
    reset();
}
bool flowGGUFModelRunner::uses_vulkan() const {
    return omni_t2w_backend_is_vulkan(loader_.backend());
}
bool flowGGUFModelRunner::uses_staged_ode() const {
    return sess_ && sess_->staged_mode;
}
bool flowGGUFModelRunner::uses_flash_attn() const {
    return sess_ && sess_->use_flash_attn;
}
bool flowGGUFModelRunner::export_live_caches(flowStreamCacheHost & cache_out) const {
    cache_out.clear();
    if (!loader_.backend() || !sess_ || !sess_->ctx ||
        !sess_->conf_cnn_cache || !sess_->conf_att_cache ||
        !sess_->est_cnn_cache || !sess_->est_att_cache) {
        return false;
    }
    if (!ggml_backend_synchronize_status(loader_.backend())) {
        return false;
    }
    cache_out.n_timesteps      = sess_->n_timesteps;
    cache_out.conformer_cnn_ne = { sess_->conf_cnn_cache->ne[0], sess_->conf_cnn_cache->ne[1],
                                   sess_->conf_cnn_cache->ne[2] };
    cache_out.conformer_att_ne = { sess_->conf_att_cache->ne[0], sess_->conf_att_cache->ne[1],
                                   sess_->conf_att_cache->ne[2], sess_->conf_att_cache->ne[3] };
    cache_out.estimator_cnn_ne = { sess_->est_cnn_cache->ne[0], sess_->est_cnn_cache->ne[1],
                                   sess_->est_cnn_cache->ne[2], sess_->est_cnn_cache->ne[3] };
    cache_out.estimator_att_ne = { sess_->est_att_cache->ne[0], sess_->est_att_cache->ne[1],
                                   sess_->est_att_cache->ne[2], sess_->est_att_cache->ne[3] };
    if (!runner_read_tensor_bytes(loader_.backend(), sess_->conf_cnn_cache, cache_out.conformer_cnn_cache) ||
        !runner_read_tensor_bytes(loader_.backend(), sess_->conf_att_cache, cache_out.conformer_att_cache) ||
        !runner_read_tensor_bytes(loader_.backend(), sess_->est_cnn_cache, cache_out.estimator_cnn_cache) ||
        !runner_read_tensor_bytes(loader_.backend(), sess_->est_att_cache, cache_out.estimator_att_cache) ||
        !ggml_backend_synchronize_status(loader_.backend())) {
        cache_out.clear();
        return false;
    }
    return true;
}
bool flowGGUFModelRunner::export_rng_state(std::string & state_out) const {
    state_out.clear();
    if (!sess_) {
        return false;
    }
    std::ostringstream oss;
    oss << sess_->noise_gen;
    if (!oss) {
        return false;
    }
    state_out = oss.str();
    return true;
}
bool flowGGUFModelRunner::import_rng_state(const std::string & state_in) {
    if (!sess_ || state_in.empty()) {
        return false;
    }
    std::istringstream iss(state_in);
    std::mt19937       tmp;
    iss >> tmp;
    if (iss.fail()) {
        return false;
    }
    sess_->noise_gen = tmp;
    return true;
}
void flowGGUFModelRunner::reset() {
    if (sess_) {
        sess_->clear();
        sess_.reset();
    }
    if (sess_enc_only_) {
        sess_enc_only_->clear();
        sess_enc_only_.reset();
    }
    loader_.~flowGGUFModelLoader();
    new (&loader_) flowGGUFModelLoader();
    num_threads_           = 1;
    export_caches_to_host_ = true;
    last_compute_ms_       = 0.0;
}
bool flowGGUFModelRunner::load_from_gguf(const std::string & encoder_gguf_path,
                                         const std::string & flow_matching_gguf_path,
                                         const std::string & flow_extra_gguf_path,
                                         const std::string & device) {
    const int saved_threads = num_threads_;
    reset();
    num_threads_ = saved_threads;
    if (!loader_.load_from_gguf(encoder_gguf_path, flow_matching_gguf_path, flow_extra_gguf_path, device)) {
        return false;
    }
    set_num_threads(num_threads_);
    reset_stream();
    return true;
}
void flowGGUFModelRunner::set_num_threads(int n_threads) {
    num_threads_ = n_threads > 0 ? n_threads : 1;
    if (loader_.backend() && !runner_backend_is_device(loader_.backend())) {
        ggml_backend_cpu_set_n_threads(loader_.backend(), num_threads_);
    }
}
void flowGGUFModelRunner::reset_stream() {
    if (sess_) {
        sess_->clear();
        sess_.reset();
    }
    if (sess_enc_only_) {
        sess_enc_only_->clear();
        sess_enc_only_.reset();
    }
    if (std::shared_ptr<flow_matching::fmCausalConditionalCFM> dec = loader_.decoder()) {
        dec->reset_stream_state();
    }
}
bool flowGGUFModelRunner::setup_cache(const int32_t *       token_bt,
                                      int64_t               B,
                                      int64_t               T_token,
                                      const float *         mel_btc,
                                      int64_t               T_mel,
                                      int64_t               C_mel,
                                      const float *         spk_bc,
                                      int64_t               C_spk,
                                      int                   n_timesteps,
                                      float                 temperature,
                                      flowStreamCacheHost & cache_out) {
    cache_out.clear();
    if (!token_bt || !mel_btc || !spk_bc || B <= 0 || T_token <= 0 || T_mel <= 0) {
        return false;
    }
    if (C_mel != 80) {
        LOG_ERROR( "flowGGUFModelRunner.setup_cache: expected C_mel=80, got %lld\n", (long long) C_mel);
        return false;
    }
    if (C_spk != 192) {
        LOG_ERROR( "flowGGUFModelRunner.setup_cache: expected C_spk=192, got %lld\n", (long long) C_spk);
        return false;
    }
    if (!loader_.backend() || !loader_.model()) {
        return false;
    }
    const int64_t T_chunk_token = 28;
    if (!sess_) {
        sess_ = std::make_unique<streamSession>();
    }
    const bool need_rebuild = sess_->ctx == nullptr || sess_->B != B || sess_->T_prompt_token != T_token ||
                              sess_->T_prompt_mel != T_mel || sess_->T_chunk_token != T_chunk_token ||
                              sess_->n_timesteps != n_timesteps;
    // 需要时重建图与持久化cache张量
    if (need_rebuild) {
        sess_->clear();
        sess_->B              = B;
        sess_->T_prompt_token = T_token;
        sess_->T_prompt_mel   = T_mel;
        sess_->T_chunk_token  = T_chunk_token;
        sess_->n_timesteps    = n_timesteps;
        sess_->temperature    = temperature;
        sess_->staged_mode    = runner_use_staged_ode(loader_.backend());
        sess_->use_flash_attn = loader_.estimator() &&
                                omni_t2w_backend_supports_flash_attn(loader_.backend(), loader_.estimator()->head_dim());
        if (std::shared_ptr<flow_matching::fmCausalConditionalCFM> dec = loader_.decoder()) {
            dec->reset_stream_state();
        }
        const size_t graph_nodes       = std::max<size_t>(32768, (size_t) std::max(n_timesteps, 1) * 4096ull);
        const size_t stage_graph_nodes = 16384;
        const size_t subgraphs_total   = sess_->staged_mode ? (1 + 2 * static_cast<size_t>(n_timesteps + 1)) : 3;
        const size_t alloc_nodes       = graph_nodes * 3;
        ggml_init_params p{};
        p.mem_size   = omni_t2w_ctx_mem_size(alloc_nodes, subgraphs_total,
                                             sess_->staged_mode ? stage_graph_nodes : graph_nodes, alloc_nodes) +
                       ggml_graph_overhead_custom(graph_nodes, false);
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        sess_->ctx   = ggml_init(p);
        if (!sess_->ctx) {
            sess_->clear();
            return false;
        }
        sess_->prompt_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, T_token, B);
        ggml_set_input(sess_->prompt_token_ids_tb);
        sess_->prompt_mel_ctb = ggml_new_tensor_3d(sess_->ctx, GGML_TYPE_F32, C_mel, T_mel, B);
        ggml_set_input(sess_->prompt_mel_ctb);
        sess_->spk_cb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_F32, C_spk, B);
        ggml_set_input(sess_->spk_cb);
        ggml_set_output(sess_->spk_cb);
        sess_->chunk_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, T_chunk_token, B);
        ggml_set_input(sess_->chunk_token_ids_tb);
        flow_matching::fmCFMCache est_cache_setup_out;
        est_cache_setup_out.clear();
        auto out0 =
            loader_.model()->build_setup_cache_graph(sess_->ctx, sess_->prompt_token_ids_tb, sess_->prompt_mel_ctb,
                                                     sess_->spk_cb, n_timesteps, temperature, &est_cache_setup_out);
        if (!out0.conformer_cnn_cache || !out0.conformer_att_cache || !est_cache_setup_out.cnn_cache ||
            !est_cache_setup_out.att_cache) {
            sess_->clear();
            return false;
        }
        sess_->call_id_setup = 0;
        sess_->conf_cnn_cache = ggml_dup_tensor(sess_->ctx, out0.conformer_cnn_cache);
        sess_->conf_att_cache = ggml_dup_tensor(sess_->ctx, out0.conformer_att_cache);
        sess_->est_cnn_cache  = ggml_dup_tensor(sess_->ctx, est_cache_setup_out.cnn_cache);
        sess_->est_att_cache  = ggml_dup_tensor(sess_->ctx, est_cache_setup_out.att_cache);
        if (!sess_->conf_cnn_cache || !sess_->conf_att_cache || !sess_->est_cnn_cache || !sess_->est_att_cache) {
            sess_->clear();
            return false;
        }
        // Persistent state: do not let the graph allocator overwrite these buffers.
        ggml_set_output(sess_->conf_cnn_cache);
        ggml_set_output(sess_->conf_att_cache);
        ggml_set_output(sess_->est_cnn_cache);
        ggml_set_output(sess_->est_att_cache);
        if (runner_n_elements_approx(out0.conformer_cnn_cache) != runner_n_elements_approx(sess_->conf_cnn_cache) ||
            runner_n_elements_approx(out0.conformer_att_cache) != runner_n_elements_approx(sess_->conf_att_cache) ||
            runner_n_elements_approx(est_cache_setup_out.cnn_cache) != runner_n_elements_approx(sess_->est_cnn_cache) ||
            runner_n_elements_approx(est_cache_setup_out.att_cache) != runner_n_elements_approx(sess_->est_att_cache)) {
            LOG_ERROR(
                "flowGGUFModelRunner.setup_cache: cache tensor shape mismatch when initializing persistent session\n");
            sess_->clear();
            return false;
        }
        ggml_tensor * cpy_conf_cnn = ggml_cpy(sess_->ctx, out0.conformer_cnn_cache, sess_->conf_cnn_cache);
        ggml_tensor * cpy_conf_att = ggml_cpy(sess_->ctx, out0.conformer_att_cache, sess_->conf_att_cache);
        ggml_tensor * cpy_est_cnn  = ggml_cpy(sess_->ctx, est_cache_setup_out.cnn_cache, sess_->est_cnn_cache);
        ggml_tensor * cpy_est_att  = ggml_cpy(sess_->ctx, est_cache_setup_out.att_cache, sess_->est_att_cache);
        sess_->gf_setup = ggml_new_graph_custom(sess_->ctx, graph_nodes, false);
        ggml_build_forward_expand(sess_->gf_setup, cpy_conf_cnn);
        ggml_build_forward_expand(sess_->gf_setup, cpy_conf_att);
        ggml_build_forward_expand(sess_->gf_setup, cpy_est_cnn);
        ggml_build_forward_expand(sess_->gf_setup, cpy_est_att);

        ggml_cgraph * gf_alloc = ggml_new_graph_custom(sess_->ctx, alloc_nodes, false);
        ggml_build_forward_expand(gf_alloc, cpy_conf_cnn);
        ggml_build_forward_expand(gf_alloc, cpy_conf_att);
        ggml_build_forward_expand(gf_alloc, cpy_est_cnn);
        ggml_build_forward_expand(gf_alloc, cpy_est_att);

        std::vector<runner_constant_input> constants;
        runner_precompute_dit_ada(loader_.backend(), loader_.estimator(), 2 * B, n_timesteps,
                                  sess_->ada_ctx, sess_->ada_buf, sess_->precomputed_ada);
        if (sess_->staged_mode && !sess_->init_staging_tensors(loader_.estimator()->depth())) {
            sess_->clear();
            return false;
        }
        if (!sess_->build_chunk_plan(loader_.model(), loader_.decoder(), sess_->chunk_token_ids_tb, false,
                                     gf_alloc, graph_nodes, stage_graph_nodes, 1, constants, sess_->plan_nonlast) ||
            !sess_->build_chunk_plan(loader_.model(), loader_.decoder(), sess_->chunk_token_ids_tb, true,
                                     gf_alloc, graph_nodes, stage_graph_nodes, 2, constants, sess_->plan_last)) {
            sess_->clear();
            return false;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(loader_.backend());
        sess_->galloc = ggml_gallocr_new(buft);
        if (!sess_->galloc) {
            sess_->clear();
            return false;
        }
        runner_collect_enc_stream_pos(sess_->ctx, loader_.encoder(), constants);
        sess_->noise_setup = runner_collect_cfm_inputs(sess_->ctx, sess_->call_id_setup, n_timesteps, constants);
        if (!runner_bind_stream_graphs(loader_.backend(), sess_->galloc, gf_alloc, constants)) {
            sess_->clear();
            return false;
        }
    }
    sess_->noise_gen.seed(42);
    runner_bt_to_tb(token_bt, B, T_token, sess_->token_tb_buf);
    runner_bc_to_cb(spk_bc, B, C_spk, sess_->spk_cb_buf);
    std::vector<float> mel_ctb;
    runner_btc_to_ctb(mel_btc, B, T_mel, C_mel, mel_ctb);
    backend_tensor_set(loader_.backend(), sess_->prompt_token_ids_tb, sess_->token_tb_buf.data(),
                                     sess_->token_tb_buf.size() * sizeof(int32_t));
    backend_tensor_set(loader_.backend(), sess_->spk_cb, sess_->spk_cb_buf.data(),
                                     sess_->spk_cb_buf.size() * sizeof(float));
    backend_tensor_set(loader_.backend(), sess_->prompt_mel_ctb, mel_ctb.data(),
                                     mel_ctb.size() * sizeof(float));
    runner_feed_cfm_noise(loader_.backend(), sess_->noise_setup, sess_->noise_gen, temperature, sess_->noise_ctb_buf);
    const ggml_status st = ggml_backend_graph_compute(loader_.backend(), sess_->gf_setup);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    cache_out.n_timesteps = n_timesteps;
    if (export_caches_to_host_) {
        if (!export_live_caches(cache_out)) {
            return false;
        }
    }
    return true;
}
bool flowGGUFModelRunner::inference_chunk(const int32_t *                token_bt,
                                          int64_t                        B,
                                          int64_t                        T_token,
                                          const float *                  spk_bc,
                                          int64_t                        C_spk,
                                          bool                           last_chunk,
                                          const flowStreamCacheHost &    cache_in,
                                          int                            n_timesteps,
                                          float                          temperature,
                                          std::vector<float> &           mel_bct_out,
                                          flowStreamCacheHost &          cache_out,
                                          std::unique_lock<std::mutex> * vulkan_lock) {
    mel_bct_out.clear();
    cache_out.clear();
    last_compute_ms_ = 0.0;
    if (!token_bt || !spk_bc || B <= 0 || T_token <= 0) {
        return false;
    }
    if (C_spk != 192) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: expected C_spk=192, got %lld\n", (long long) C_spk);
        return false;
    }
    if (!loader_.backend() || !loader_.model()) {
        return false;
    }
    (void) cache_in;
    if (!sess_ || !sess_->ctx ||
        !sess_->plan_nonlast.ready(sess_->staged_mode) ||
        !sess_->plan_last.ready(sess_->staged_mode)) {
        LOG_ERROR(
                     "flowGGUFModelRunner.inference_chunk: stream session not initialized (call setup_cache first)\n");
        return false;
    }
    if (sess_->B != B) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: B mismatch (sess=%lld, got=%lld)\n",
                     (long long) sess_->B, (long long) B);
        return false;
    }
    const bool fast_start = !last_chunk && sess_->first_token_ids_tb && T_token == sess_->first_token_ids_tb->ne[0] &&
                            sess_->plan_first.ready(sess_->staged_mode);
    if (!fast_start && sess_->T_chunk_token != T_token) {
        LOG_ERROR("flowGGUFModelRunner.inference_chunk: unexpected T_token=%lld\n", (long long) T_token);
        return false;
    }
    if (sess_->n_timesteps != n_timesteps) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: n_timesteps mismatch (sess=%d, got=%d)\n",
                     sess_->n_timesteps, n_timesteps);
        return false;
    }
    const auto & plan = fast_start ? sess_->plan_first : (last_chunk ? sess_->plan_last : sess_->plan_nonlast);
    ggml_tensor * token_ids = plan.token_ids_tb;
    ggml_tensor * feat      = plan.out_feat_ctb;

    const std::mt19937 saved_noise_gen = sess_->noise_gen;

    runner_bt_to_tb(token_bt, B, T_token, sess_->token_tb_buf);
    {
        omni::flow::profile::ScopeTimer _t("t2m.upload");
        backend_tensor_set(loader_.backend(), token_ids, sess_->token_tb_buf.data(),
                           sess_->token_tb_buf.size() * sizeof(int32_t));
        const size_t speaker_bytes = ggml_nbytes(sess_->spk_cb);
        if (std::memcmp(spk_bc, sess_->spk_cb_buf.data(), speaker_bytes) != 0) {
            runner_bc_to_cb(spk_bc, B, C_spk, sess_->spk_cb_buf);
            backend_tensor_set(loader_.backend(), sess_->spk_cb, sess_->spk_cb_buf.data(), speaker_bytes);
        }
    }
    const int64_t C = feat->ne[0];
    const int64_t T = feat->ne[1];
    {
        omni::flow::profile::ScopeTimer _t("t2m.feed_noise");
        runner_feed_cfm_noise(loader_.backend(), plan.noise_ctb, sess_->noise_gen, temperature, sess_->noise_ctb_buf);
    }
    if (omni::flow::profile::print_graph_enabled()) {
        static std::atomic<bool> printed_nonlast{ false };
        static std::atomic<bool> printed_last{ false };
        std::atomic<bool> &      flag     = last_chunk ? printed_last : printed_nonlast;
        bool                     expected = false;
        if (flag.compare_exchange_strong(expected, true)) {
            if (!sess_->staged_mode) {
                std::fprintf(stderr,
                             "[profile] ===== token2mel graph (%s, monolithic) =====\n",
                             last_chunk ? "gf_last" : "gf_nonlast");
                std::fprintf(stderr, "[profile] n_nodes=%d n_timesteps=%d T_chunk_token=%lld B=%lld\n",
                             ggml_graph_n_nodes(plan.gf_mono), n_timesteps, (long long) sess_->T_chunk_token, (long long) B);
                ggml_graph_print(plan.gf_mono);
            } else {
                int total_nodes = ggml_graph_n_nodes(plan.gf_enc);
                for (ggml_cgraph * g : plan.gf_ode) {
                    total_nodes += ggml_graph_n_nodes(g);
                }
                std::fprintf(stderr,
                             "[profile] ===== token2mel graph (%s, staged enc=%d ode=%zu total=%d fa=%d ada=%zu) =====\n",
                             last_chunk ? "gf_last" : "gf_nonlast",
                             ggml_graph_n_nodes(plan.gf_enc), plan.gf_ode.size(), total_nodes,
                             (int) sess_->use_flash_attn, sess_->precomputed_ada.size());
                ggml_graph_print(plan.gf_enc);
                if (!plan.gf_ode.empty()) {
                    ggml_graph_print(plan.gf_ode[0]);
                }
            }
        }
    }
    {
        omni::flow::profile::ScopeTimer _t("t2m.compute");
        const bool disable_graph = fast_start || (last_chunk && !omni_t2w_env_is_disabled(std::getenv("OMNI_T2W_DISABLE_LAST_GRAPH")));
        double compute_ms = 0.0;
        if (!sess_->exec_chunk_plan(loader_.backend(), plan, disable_graph, vulkan_lock, compute_ms)) {
            sess_->noise_gen = saved_noise_gen;
            return false;
        }
        last_compute_ms_ = compute_ms;
    }
    {
        omni::flow::profile::ScopeTimer _t("t2m.download");
        const int64_t Bb = feat->ne[2];
        sess_->feat_ctb_buf.resize((size_t) C * (size_t) T * (size_t) Bb);
        ggml_backend_tensor_get(feat, sess_->feat_ctb_buf.data(), 0, sess_->feat_ctb_buf.size() * sizeof(float));
        if (!ggml_backend_synchronize_status(loader_.backend())) {
            mel_bct_out.clear();
            sess_->noise_gen = saved_noise_gen;
            return false;
        }
        runner_ctb_to_bct(sess_->feat_ctb_buf, C, T, Bb, mel_bct_out);
    }
    cache_out.n_timesteps = n_timesteps;
    if (export_caches_to_host_) {
        if (!export_live_caches(cache_out)) {
            mel_bct_out.clear();
            return false;
        }
    }
    return true;
}
// ============================================================================
// ANE 路径：encoder-only inference 子图 + cache fold 工具
// streamSessionEncOnly 已经提前定义在 streamSession 旁边，让 reset()/reset_stream()
// 能引用其 clear()。这里只放函数实现。
// ============================================================================
// 把 (C, B) row-major 转 (B, C) row-major
static void runner_cb_to_bc(const std::vector<float> & cb, int64_t C, int64_t B, std::vector<float> & bc_out) {
    bc_out.assign((size_t) C * (size_t) B, 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            bc_out[(size_t) b * (size_t) C + (size_t) c] = cb[(size_t) c * (size_t) B + (size_t) b];
        }
    }
}
bool flowGGUFModelRunner::inference_chunk_encoder_only(const int32_t *             token_bt,
                                                       int64_t                     B,
                                                       int64_t                     T_token,
                                                       const float *               spk_bc,
                                                       int64_t                     C_spk,
                                                       bool                        last_chunk,
                                                       const flowStreamCacheHost & cache_in_conformer,
                                                       std::vector<float> &        mu_bct_out,
                                                       std::vector<float> &        spk_proj_b80_out,
                                                       flowStreamCacheHost &       cache_out_conformer) {
    mu_bct_out.clear();
    spk_proj_b80_out.clear();
    cache_out_conformer.clear();
    if (!token_bt || !spk_bc || B <= 0 || T_token <= 0) {
        return false;
    }
    if (C_spk != 192) {
        LOG_ERROR("inference_chunk_encoder_only: expected C_spk=192, got %lld\n", (long long) C_spk);
        return false;
    }
    if (!loader_.backend() || !loader_.model()) {
        return false;
    }
    if (cache_in_conformer.conformer_cnn_ne.size() != 3 || cache_in_conformer.conformer_att_ne.size() != 4) {
        LOG_ERROR("inference_chunk_encoder_only: bad cache_in conformer ne (need cnn=3D, att=4D)\n");
        return false;
    }
    const int64_t T_chunk_token = T_token;
    if (!sess_enc_only_) {
        sess_enc_only_ = std::make_unique<streamSessionEncOnly>();
    }
    auto & s = *sess_enc_only_;
    const bool need_rebuild = s.ctx == nullptr || s.B != B || s.T_chunk_token != T_chunk_token;
    if (need_rebuild) {
        s.clear();
        s.B             = B;
        s.T_chunk_token = T_chunk_token;
        const size_t graph_nodes = 16384;
        const size_t alloc_nodes = graph_nodes * 2;
        ggml_init_params p{};
        p.mem_size   = omni_t2w_ctx_mem_size(alloc_nodes, 2, graph_nodes, alloc_nodes);
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        s.ctx        = ggml_init(p);
        if (!s.ctx) {
            s.clear();
            return false;
        }
        // 输入张量
        s.spk_cb = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, C_spk, B);
        ggml_set_input(s.spk_cb);
        ggml_set_output(s.spk_cb);
        s.chunk_token_ids_tb = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, T_chunk_token, B);
        ggml_set_input(s.chunk_token_ids_tb);
        // 持久 conformer cache（按 cache_in 的 ne）
        s.conf_cnn_cache = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F32,
            cache_in_conformer.conformer_cnn_ne[0],
            cache_in_conformer.conformer_cnn_ne[1],
            cache_in_conformer.conformer_cnn_ne[2]);
        s.conf_att_cache = ggml_new_tensor_4d(s.ctx, GGML_TYPE_F32,
            cache_in_conformer.conformer_att_ne[0],
            cache_in_conformer.conformer_att_ne[1],
            cache_in_conformer.conformer_att_ne[2],
            cache_in_conformer.conformer_att_ne[3]);
        if (!s.conf_cnn_cache || !s.conf_att_cache) {
            s.clear();
            return false;
        }
        ggml_set_output(s.conf_cnn_cache);
        ggml_set_output(s.conf_att_cache);
        // build nonlast graph
        auto out_n = loader_.model()->build_inference_chunk_encoder_only_graph(
            s.ctx, s.chunk_token_ids_tb, s.spk_cb, /*last_chunk=*/false,
            s.conf_cnn_cache, s.conf_att_cache);
        if (!out_n.mu_ctb || !out_n.spk_proj_cb) {
            s.clear();
            return false;
        }
        s.out_mu_ctb_nonlast = out_n.mu_ctb;
        s.out_spk_proj_cb    = out_n.spk_proj_cb;
        // build last graph
        auto out_l = loader_.model()->build_inference_chunk_encoder_only_graph(
            s.ctx, s.chunk_token_ids_tb, s.spk_cb, /*last_chunk=*/true,
            s.conf_cnn_cache, s.conf_att_cache);
        if (!out_l.mu_ctb) {
            s.clear();
            return false;
        }
        s.out_mu_ctb_last = out_l.mu_ctb;
        // 把新 conformer cache 写回持久 cache（last 路径 att 长度可能 > 持久 ne[1]，trim 之）
        const int64_t L_conf_att = s.conf_att_cache->ne[1];
        ggml_tensor * out_n_att_trim = out_n.conformer_att_cache;
        if (out_n.conformer_att_cache->ne[1] > L_conf_att) {
            const int64_t delta = out_n.conformer_att_cache->ne[1] - L_conf_att;
            out_n_att_trim = runner_slice_time_dim1_4d(s.ctx, out_n.conformer_att_cache, delta, L_conf_att);
        }
        ggml_tensor * out_l_att_trim = out_l.conformer_att_cache;
        if (out_l.conformer_att_cache->ne[1] > L_conf_att) {
            const int64_t delta = out_l.conformer_att_cache->ne[1] - L_conf_att;
            out_l_att_trim = runner_slice_time_dim1_4d(s.ctx, out_l.conformer_att_cache, delta, L_conf_att);
        }
        ggml_tensor * cpy_cnn_n = ggml_cpy(s.ctx, out_n.conformer_cnn_cache, s.conf_cnn_cache);
        ggml_tensor * cpy_att_n = ggml_cpy(s.ctx, out_n_att_trim,            s.conf_att_cache);
        ggml_tensor * cpy_cnn_l = ggml_cpy(s.ctx, out_l.conformer_cnn_cache, s.conf_cnn_cache);
        ggml_tensor * cpy_att_l = ggml_cpy(s.ctx, out_l_att_trim,            s.conf_att_cache);
        // 两个独立 graph
        s.gf_nonlast = ggml_new_graph_custom(s.ctx, graph_nodes, false);
        ggml_build_forward_expand(s.gf_nonlast, s.out_mu_ctb_nonlast);
        ggml_build_forward_expand(s.gf_nonlast, s.out_spk_proj_cb);
        ggml_build_forward_expand(s.gf_nonlast, cpy_cnn_n);
        ggml_build_forward_expand(s.gf_nonlast, cpy_att_n);
        s.gf_last = ggml_new_graph_custom(s.ctx, graph_nodes, false);
        ggml_build_forward_expand(s.gf_last, s.out_mu_ctb_last);
        ggml_build_forward_expand(s.gf_last, s.out_spk_proj_cb);
        ggml_build_forward_expand(s.gf_last, cpy_cnn_l);
        ggml_build_forward_expand(s.gf_last, cpy_att_l);
        // 单图 alloc 让 galloc 算出最大内存预算
        ggml_cgraph * gf_alloc = ggml_new_graph_custom(s.ctx, alloc_nodes, false);
        ggml_build_forward_expand(gf_alloc, s.out_mu_ctb_nonlast);
        ggml_build_forward_expand(gf_alloc, s.out_spk_proj_cb);
        ggml_build_forward_expand(gf_alloc, cpy_cnn_n);
        ggml_build_forward_expand(gf_alloc, cpy_att_n);
        ggml_build_forward_expand(gf_alloc, s.out_mu_ctb_last);
        ggml_build_forward_expand(gf_alloc, cpy_cnn_l);
        ggml_build_forward_expand(gf_alloc, cpy_att_l);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(loader_.backend());
        s.galloc                        = ggml_gallocr_new(buft);
        if (!s.galloc) {
            s.clear();
            return false;
        }
        std::vector<runner_constant_input> constants;
        runner_collect_enc_stream_pos(s.ctx, loader_.encoder(), constants);
        if (!runner_bind_stream_graphs(loader_.backend(), s.galloc, gf_alloc, constants)) {
            s.clear();
            return false;
        }
        // 把 cache_in 的 conformer cache 字节写入持久 tensor
        backend_tensor_set(loader_.backend(), s.conf_cnn_cache,
                           cache_in_conformer.conformer_cnn_cache.data(),
                           cache_in_conformer.conformer_cnn_cache.size());
        backend_tensor_set(loader_.backend(), s.conf_att_cache,
                           cache_in_conformer.conformer_att_cache.data(),
                           cache_in_conformer.conformer_att_cache.size());
    }
    // 上传输入
    std::vector<int32_t> token_tb;
    runner_bt_to_tb(token_bt, B, T_token, token_tb);
    std::vector<float> spk_cb_v;
    runner_bc_to_cb(spk_bc, B, C_spk, spk_cb_v);
    backend_tensor_set(loader_.backend(), s.chunk_token_ids_tb, token_tb.data(),
                       token_tb.size() * sizeof(int32_t));
    backend_tensor_set(loader_.backend(), s.spk_cb, spk_cb_v.data(), spk_cb_v.size() * sizeof(float));
    // 运行
    ggml_cgraph *        gf = last_chunk ? s.gf_last : s.gf_nonlast;
    const ggml_status    st = ggml_backend_graph_compute(loader_.backend(), gf);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    // 下载 mu (B, 80, T_mel)
    ggml_tensor * mu_t = last_chunk ? s.out_mu_ctb_last : s.out_mu_ctb_nonlast;
    {
        const int64_t      C   = mu_t->ne[0];
        const int64_t      T   = mu_t->ne[1];
        const int64_t      Bb  = mu_t->ne[2];
        std::vector<float> mu_ctb((size_t) C * (size_t) T * (size_t) Bb);
        ggml_backend_tensor_get(mu_t, mu_ctb.data(), 0, mu_ctb.size() * sizeof(float));
        if (!ggml_backend_synchronize_status(loader_.backend())) {
            mu_bct_out.clear();
            return false;
        }
        runner_ctb_to_bct(mu_ctb, C, T, Bb, mu_bct_out);
    }
    // 下载 spk_proj (C=80, B) → (B, C=80)
    {
        const int64_t      C  = s.out_spk_proj_cb->ne[0];
        const int64_t      Bb = s.out_spk_proj_cb->ne[1];
        std::vector<float> cb_v((size_t) C * (size_t) Bb);
        ggml_backend_tensor_get(s.out_spk_proj_cb, cb_v.data(), 0, cb_v.size() * sizeof(float));
        if (!ggml_backend_synchronize_status(loader_.backend())) {
            mu_bct_out.clear();
            spk_proj_b80_out.clear();
            return false;
        }
        runner_cb_to_bc(cb_v, C, Bb, spk_proj_b80_out);
    }
    // export 新 conformer cache
    if (export_caches_to_host_) {
        cache_out_conformer.conformer_cnn_ne = { s.conf_cnn_cache->ne[0], s.conf_cnn_cache->ne[1],
                                                 s.conf_cnn_cache->ne[2] };
        cache_out_conformer.conformer_att_ne = { s.conf_att_cache->ne[0], s.conf_att_cache->ne[1],
                                                 s.conf_att_cache->ne[2], s.conf_att_cache->ne[3] };
        if (!runner_read_tensor_bytes(loader_.backend(), s.conf_cnn_cache, cache_out_conformer.conformer_cnn_cache) ||
            !runner_read_tensor_bytes(loader_.backend(), s.conf_att_cache, cache_out_conformer.conformer_att_cache)) {
            mu_bct_out.clear();
            spk_proj_b80_out.clear();
            cache_out_conformer.clear();
            return false;
        }
    }
    return true;
}
// 把 setup_cache 输出的 5D estimator cache (row-major bytes, 来自
// flowStreamCacheHost) fold 成 ANE 期望的 4D 格式（按 timestep 拆开）。
//
// 5D layout (row-major)：
//   cnn: estimator_cnn_ne = [t1, t2, t3, n_step, depth]  -- 实际 ne 是 ggml 反向
//        我们跟随 setup_cache 现有 ne 顺序（dim0=最快变维度，dim4=最慢）：
//          ne0=2, ne1=1024, ne2=B(=2), ne3=depth(=16), ne4=n_step
//   att: ne0=128, ne1=T_real, ne2=num_heads(=8), ne3=B(=2), ne4=depth(=16)
//        actually setup_cache 的 ne 顺序是 (head_dim*2, T, num_heads, B, depth, n_step)?
//        实际从 build_setup_cache_graph 推导：每层 cache 维度由 fmCFMCache::cnn_cache/att_cache 决定。
// 这里我们只做 byte-level 切片（按 n_step 切 n 段），剩余维序不变，让 ANE 端按 4D
// (depth*B, ...) 读取。
//
// 结论（与 omni.cpp 跑出来的实测一致）：
//   estimator_cnn_ne = {2, 1024, B=2*n_step}   ← n_step × depth × B 摊在一起，3D
//   estimator_att_ne = {128, T, num_heads, B=2*n_step}   ← n_step × depth × B 摊在 dim3
// 实际 ne 大小由 token2wav-impl 设置；我们按下面的 _bytes_per_step 切片即可。
bool flowGGUFModelRunner::fold_estimator_cache_5d_to_4d(
    const flowStreamCacheHost & host,
    int64_t                      depth,
    int64_t                      B_internal_2,
    std::vector<std::vector<float>> & cnn_per_step_4d,
    std::vector<std::vector<float>> & att_per_step_4d,
    int64_t &                          out_T_real_att) {
    cnn_per_step_4d.clear();
    att_per_step_4d.clear();
    out_T_real_att = 0;
    if (host.n_timesteps <= 0) {
        return false;
    }
    if (host.estimator_cnn_ne.size() != 4 || host.estimator_att_ne.size() != 4) {
        LOG_ERROR("fold_estimator_cache: expected 4D estimator ne, got cnn=%zu att=%zu\n",
                  host.estimator_cnn_ne.size(), host.estimator_att_ne.size());
        return false;
    }
    const int64_t n_step      = host.n_timesteps;
    const int64_t cnn_ne0     = host.estimator_cnn_ne[0]; // 2
    const int64_t cnn_ne1     = host.estimator_cnn_ne[1]; // 1024
    const int64_t cnn_ne2     = host.estimator_cnn_ne[2]; // B_internal=2
    const int64_t cnn_ne3     = host.estimator_cnn_ne[3]; // depth*n_step or n_step*depth
    const int64_t att_ne0     = host.estimator_att_ne[0]; // head_dim*2 = 128
    const int64_t att_ne1     = host.estimator_att_ne[1]; // T_real
    const int64_t att_ne2     = host.estimator_att_ne[2]; // num_heads = 8
    const int64_t att_ne3     = host.estimator_att_ne[3]; // B_internal*depth*n_step (or 类似)
    // 期望：ne3 = n_step * depth * B_internal_2
    const int64_t expect_ne3  = n_step * depth * B_internal_2;
    if (cnn_ne2 != B_internal_2 || cnn_ne3 != expect_ne3 || att_ne3 != expect_ne3) {
        LOG_ERROR("fold_estimator_cache: ne mismatch cnn={%lld,%lld,%lld,%lld} "
                  "att={%lld,%lld,%lld,%lld} depth=%lld B=%lld n_step=%lld expect_ne3=%lld\n",
                  (long long) cnn_ne0, (long long) cnn_ne1, (long long) cnn_ne2, (long long) cnn_ne3,
                  (long long) att_ne0, (long long) att_ne1, (long long) att_ne2, (long long) att_ne3,
                  (long long) depth, (long long) B_internal_2, (long long) n_step,
                  (long long) expect_ne3);
        return false;
    }
    out_T_real_att = att_ne1;
    // bytes-per-step
    const size_t cnn_per_step_elems = (size_t) cnn_ne0 * (size_t) cnn_ne1 * (size_t) cnn_ne2 * (size_t) (depth * B_internal_2);
    const size_t att_per_step_elems = (size_t) att_ne0 * (size_t) att_ne1 * (size_t) att_ne2 * (size_t) (depth * B_internal_2);
    const size_t cnn_total_bytes    = cnn_per_step_elems * (size_t) n_step * sizeof(float);
    const size_t att_total_bytes    = att_per_step_elems * (size_t) n_step * sizeof(float);
    if (host.estimator_cnn_cache.size() != cnn_total_bytes ||
        host.estimator_att_cache.size() != att_total_bytes) {
        LOG_ERROR("fold_estimator_cache: byte size mismatch cnn=%zu vs %zu, att=%zu vs %zu\n",
                  host.estimator_cnn_cache.size(), cnn_total_bytes,
                  host.estimator_att_cache.size(), att_total_bytes);
        return false;
    }
    // 切片：按 n_step 拆 host bytes 成 n_step 份。每份的 4D shape 是
    //   cnn: (depth*B_internal_2, 1024, 2)         — fold 后维度顺序为 (D*B, c1, c2)
    //   att: (depth*B_internal_2, num_heads, T, hd*2)
    // 注意原 5D bytes 在 dim3=depth*B 上是 contiguous 的（因为 ggml row-major），
    // 所以同一 step 的 cnn/att 在 host bytes 中是连续的一段。
    cnn_per_step_4d.resize(n_step);
    att_per_step_4d.resize(n_step);
    const float * cnn_src = reinterpret_cast<const float *>(host.estimator_cnn_cache.data());
    const float * att_src = reinterpret_cast<const float *>(host.estimator_att_cache.data());
    for (int64_t s = 0; s < n_step; ++s) {
        cnn_per_step_4d[s].assign(cnn_src + (size_t) s * cnn_per_step_elems,
                                  cnn_src + (size_t) (s + 1) * cnn_per_step_elems);
        att_per_step_4d[s].assign(att_src + (size_t) s * att_per_step_elems,
                                  att_src + (size_t) (s + 1) * att_per_step_elems);
    }
    return true;
}
bool flowGGUFModelRunner::init_from_host_caches(const flowStreamCacheHost & cache_host,
                                                const float *               spk_bc,
                                                int64_t                     B,
                                                int                         n_timesteps,
                                                float                       temperature,
                                                int64_t                     first_chunk_tokens) {
    if (!loader_.backend() || !loader_.model()) {
        return false;
    }
    if (!spk_bc || B <= 0) {
        return false;
    }
    if (cache_host.empty()) {
        LOG_ERROR( "flowGGUFModelRunner.init_from_host_caches: cache_host is empty\n");
        return false;
    }
    if (cache_host.n_timesteps != 0 && cache_host.n_timesteps != n_timesteps) {
        LOG_ERROR( "flowGGUFModelRunner.init_from_host_caches: n_timesteps mismatch (cache=%d, got=%d)\n",
                     cache_host.n_timesteps, n_timesteps);
        return false;
    }
    if (cache_host.conformer_cnn_ne.size() != 3 || cache_host.conformer_att_ne.size() != 4 ||
        cache_host.estimator_cnn_ne.size() != 4 || cache_host.estimator_att_ne.size() != 4) {
        LOG_ERROR( "flowGGUFModelRunner.init_from_host_caches: bad cache ne vectors\n");
        return false;
    }
    const auto & encoder = loader_.encoder();
    const auto & estimator = loader_.estimator();
    const auto & encoder_att = encoder->encoders().front()->self_attn();
    const int64_t upsample = encoder->up_layer()->stride();
    const int64_t prompt_frames = cache_host.conformer_att_ne[1];
    const int64_t ode_slots = static_cast<int64_t>(estimator->depth()) * n_timesteps;
    if (cache_host.conformer_cnn_ne[0] != encoder->output_size() ||
        cache_host.conformer_cnn_ne[1] != encoder->pre_lookahead_layer()->cache_t() + encoder->up_layer()->cache_t() ||
        cache_host.conformer_cnn_ne[2] != B ||
        cache_host.conformer_att_ne[0] != 2 * encoder_att->head_dim() ||
        prompt_frames <= 0 || prompt_frames % upsample != 0 ||
        cache_host.conformer_att_ne[2] != encoder_att->n_head() ||
        cache_host.conformer_att_ne[3] != static_cast<int64_t>(encoder->encoders().size() + encoder->up_encoders().size()) * B ||
        cache_host.estimator_cnn_ne[0] != 2 * estimator->hidden_size() ||
        cache_host.estimator_cnn_ne[1] != 2 || // DiT causal convolutions use a 3-frame kernel.
        cache_host.estimator_cnn_ne[2] != ode_slots || cache_host.estimator_cnn_ne[3] != 2 * B ||
        cache_host.estimator_att_ne[0] != 2 * estimator->head_dim() ||
        cache_host.estimator_att_ne[1] <= 0 || cache_host.estimator_att_ne[1] > prompt_frames ||
        cache_host.estimator_att_ne[2] != ode_slots * estimator->num_heads() ||
        cache_host.estimator_att_ne[3] != 2 * B) {
        LOG_ERROR("flowGGUFModelRunner.init_from_host_caches: prompt cache shape does not match the model or ODE profile\n");
        return false;
    }
    const int64_t T_chunk_token = Token2Mel::kDt;
    const bool use_fast_start = first_chunk_tokens < T_chunk_token;
    if (!sess_) {
        sess_ = std::make_unique<streamSession>();
    }
    const bool need_rebuild = sess_->ctx == nullptr || sess_->B != B || sess_->T_chunk_token != T_chunk_token ||
                              sess_->n_timesteps != n_timesteps || !sess_->matches_host_caches(cache_host) ||
                              (sess_->first_token_ids_tb ? sess_->first_token_ids_tb->ne[0] : T_chunk_token) != first_chunk_tokens;
    if (need_rebuild) {
        sess_->clear();
        sess_->B              = B;
        sess_->T_prompt_token = 0;
        sess_->T_prompt_mel   = 0;
        sess_->T_chunk_token  = T_chunk_token;
        sess_->n_timesteps    = n_timesteps;
        sess_->temperature    = temperature;
        sess_->staged_mode    = runner_use_staged_ode(loader_.backend());
        sess_->use_flash_attn = omni_t2w_backend_supports_flash_attn(loader_.backend(), estimator->head_dim());
        if (std::shared_ptr<flow_matching::fmCausalConditionalCFM> dec = loader_.decoder()) {
            dec->reset_stream_state();
        }
        const size_t graph_nodes       = std::max<size_t>(32768, (size_t) std::max(n_timesteps, 1) * 4096ull);
        const size_t stage_graph_nodes = 16384;
        const size_t graph_count       = use_fast_start ? 3 : 2;
        const size_t subgraphs_total   = sess_->staged_mode ? (graph_count * static_cast<size_t>(n_timesteps + 1)) : graph_count;
        const size_t alloc_nodes       = graph_nodes * graph_count;
        ggml_init_params p{};
        p.mem_size   = omni_t2w_ctx_mem_size(alloc_nodes, subgraphs_total,
                                             sess_->staged_mode ? stage_graph_nodes : graph_nodes, alloc_nodes);
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        sess_->ctx   = ggml_init(p);
        if (!sess_->ctx) {
            sess_->clear();
            return false;
        }
        sess_->spk_cb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_F32, 192, B);
        ggml_set_input(sess_->spk_cb);
        ggml_set_output(sess_->spk_cb);
        sess_->chunk_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, T_chunk_token, B);
        ggml_set_input(sess_->chunk_token_ids_tb);
        sess_->conf_cnn_cache = ggml_new_tensor_3d(sess_->ctx, GGML_TYPE_F32, cache_host.conformer_cnn_ne[0],
                                                   cache_host.conformer_cnn_ne[1], cache_host.conformer_cnn_ne[2]);
        sess_->conf_att_cache = ggml_new_tensor_4d(sess_->ctx, GGML_TYPE_F32, cache_host.conformer_att_ne[0],
                                                   cache_host.conformer_att_ne[1], cache_host.conformer_att_ne[2],
                                                   cache_host.conformer_att_ne[3]);
        sess_->est_cnn_cache  = ggml_new_tensor_4d(sess_->ctx, GGML_TYPE_F32, cache_host.estimator_cnn_ne[0],
                                                   cache_host.estimator_cnn_ne[1], cache_host.estimator_cnn_ne[2],
                                                   cache_host.estimator_cnn_ne[3]);
        sess_->est_att_cache  = ggml_new_tensor_4d(sess_->ctx, GGML_TYPE_F32, cache_host.estimator_att_ne[0],
                                                   cache_host.estimator_att_ne[1], cache_host.estimator_att_ne[2],
                                                   cache_host.estimator_att_ne[3]);
        if (!sess_->matches_host_caches(cache_host)) {
            sess_->clear();
            return false;
        }
        // Persistent state: do not let the graph allocator overwrite these buffers.
        ggml_set_output(sess_->conf_cnn_cache);
        ggml_set_output(sess_->conf_att_cache);
        ggml_set_output(sess_->est_cnn_cache);
        ggml_set_output(sess_->est_att_cache);

        ggml_cgraph * gf_alloc = ggml_new_graph_custom(sess_->ctx, alloc_nodes, false);
        std::vector<runner_constant_input> constants;
        runner_precompute_dit_ada(loader_.backend(), estimator, 2 * B, n_timesteps,
                                  sess_->ada_ctx, sess_->ada_buf, sess_->precomputed_ada);
        if (sess_->staged_mode && !sess_->init_staging_tensors(estimator->depth())) {
            sess_->clear();
            return false;
        }
        if (!sess_->build_chunk_plan(loader_.model(), loader_.decoder(), sess_->chunk_token_ids_tb, false,
                                     gf_alloc, graph_nodes, stage_graph_nodes, 0, constants, sess_->plan_nonlast) ||
            !sess_->build_chunk_plan(loader_.model(), loader_.decoder(), sess_->chunk_token_ids_tb, true,
                                     gf_alloc, graph_nodes, stage_graph_nodes, 1, constants, sess_->plan_last)) {
            sess_->clear();
            return false;
        }
        if (use_fast_start) {
            sess_->first_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, first_chunk_tokens, B);
            ggml_set_input(sess_->first_token_ids_tb);
            if (!sess_->build_chunk_plan(loader_.model(), loader_.decoder(), sess_->first_token_ids_tb, false,
                                         gf_alloc, graph_nodes, stage_graph_nodes, 2, constants, sess_->plan_first)) {
                sess_->clear();
                return false;
            }
        }

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(loader_.backend());
        sess_->galloc = ggml_gallocr_new(buft);
        if (!sess_->galloc) {
            sess_->clear();
            return false;
        }
        runner_collect_enc_stream_pos(sess_->ctx, loader_.encoder(), constants);
        if (!runner_bind_stream_graphs(loader_.backend(), sess_->galloc, gf_alloc, constants)) {
            sess_->clear();
            return false;
        }
    }
    runner_bc_to_cb(spk_bc, B, 192, sess_->spk_cb_buf);
    if (!sess_->upload_host_caches(loader_.backend(), cache_host)) {
        return false;
    }
    if (runner_backend_is_device(loader_.backend())) {
        const int32_t pad_token = 4218;
        sess_->token_tb_buf.assign((size_t) T_chunk_token * (size_t) B, pad_token);
        backend_tensor_set(loader_.backend(), sess_->chunk_token_ids_tb, sess_->token_tb_buf.data(),
                           sess_->token_tb_buf.size() * sizeof(int32_t));
        runner_feed_cfm_noise(loader_.backend(), sess_->plan_nonlast.noise_ctb, sess_->noise_gen, temperature,
                              sess_->noise_ctb_buf);
        double warmup_ms = 0.0;
        if (!sess_->exec_chunk_plan(loader_.backend(), sess_->plan_nonlast, /*disable_cuda_graph=*/false,
                                    /*vulkan_lock=*/nullptr, warmup_ms)) {
            sess_->clear();
            return false;
        }
        // On Vulkan with FlashAttention, different chunk shapes (plan_last / plan_first)
        // can flip KV % block_cols == 0 and trigger a one-time SPIR-V pipeline JIT compile
        // (~200 ms on Adreno) if first executed during live speech. Warm them once here.
        if (sess_->use_flash_attn && omni_t2w_backend_is_vulkan(loader_.backend())) {
            runner_feed_cfm_noise(loader_.backend(), sess_->plan_last.noise_ctb, sess_->noise_gen, temperature,
                                  sess_->noise_ctb_buf);
            if (!sess_->exec_chunk_plan(loader_.backend(), sess_->plan_last, /*disable_cuda_graph=*/false,
                                        /*vulkan_lock=*/nullptr, warmup_ms)) {
                sess_->clear();
                return false;
            }
            if (use_fast_start && sess_->first_token_ids_tb && sess_->plan_first.ready(sess_->staged_mode)) {
                std::vector<int32_t> first_pad(static_cast<size_t>(first_chunk_tokens) * static_cast<size_t>(B), pad_token);
                backend_tensor_set(loader_.backend(), sess_->first_token_ids_tb, first_pad.data(),
                                   first_pad.size() * sizeof(int32_t));
                runner_feed_cfm_noise(loader_.backend(), sess_->plan_first.noise_ctb, sess_->noise_gen, temperature,
                                      sess_->noise_ctb_buf);
                if (!sess_->exec_chunk_plan(loader_.backend(), sess_->plan_first, /*disable_cuda_graph=*/false,
                                            /*vulkan_lock=*/nullptr, warmup_ms)) {
                    sess_->clear();
                    return false;
                }
            }
        }
        if (!sess_->upload_host_caches(loader_.backend(), cache_host)) {
            return false;
        }
    }
    sess_->noise_gen.seed(42);
    return true;
}

bool flowGGUFModelRunner::restore_host_caches(const flowStreamCacheHost & cache_host,
                                              const float *               spk_bc,
                                              int64_t                     B,
                                              int                         n_timesteps,
                                              float                       temperature,
                                              int64_t                     first_chunk_tokens) {
    if (!loader_.backend() || !loader_.model() || !spk_bc || B <= 0 || cache_host.empty()) {
        return false;
    }
    const bool can_fast_restore =
        sess_ && sess_->ctx && sess_->galloc && sess_->B == B && sess_->n_timesteps == n_timesteps &&
        (sess_->first_token_ids_tb ? sess_->first_token_ids_tb->ne[0] : Token2Mel::kDt) == first_chunk_tokens &&
        sess_->matches_host_caches(cache_host);
    if (!can_fast_restore) {
        return init_from_host_caches(cache_host, spk_bc, B, n_timesteps, temperature, first_chunk_tokens);
    }
    sess_->temperature = temperature;
    runner_bc_to_cb(spk_bc, B, 192, sess_->spk_cb_buf);
    return sess_->upload_host_caches(loader_.backend(), cache_host);
}

}  // namespace flow
}  // namespace omni

namespace omni {
namespace flow {

namespace {

bool t2m_read_bin(const std::string & path, std::vector<uint8_t> & out) {
    out.clear();
    std::ifstream ifs(path, std::ios::binary);
    if (ifs.peek() == std::char_traits<char>::eof()) {
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff n = ifs.tellg();
    if (n <= 0) {
        return false;
    }
    out.resize((size_t) n);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char *>(out.data()), n)) {
        return false;
    }
    return true;
}

bool t2m_read_gguf_tensor_bytes(const std::string &                             gguf_path,
                            const std::unordered_map<std::string, size_t> & offsets,
                            const std::string &                             name,
                            size_t                                          nbytes,
                            std::vector<uint8_t> &                          out) {
    out.clear();
    const auto it = offsets.find(name);
    if (it == offsets.end()) {
        return false;
    }
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        return false;
    }
    out.resize(nbytes);
    fin.seekg((std::streamoff) it->second, std::ios::beg);
    if (!fin.read(reinterpret_cast<char *>(out.data()), (std::streamsize) nbytes)) {
        out.clear();
        return false;
    }
    return true;
}

bool t2m_load_prompt_cache_gguf(const std::string &               gguf_path,
                            omni::flow::flowStreamCacheHost & cache_out,
                            std::vector<float> &              spk_bc_out,
                            int64_t &                         B_out,
                            int &                             n_timesteps_out,
                            float &                           temperature_out) {
    // 用于从prompt_cache.gguf加载spk与流式缓存张量
    cache_out.clear();
    spk_bc_out.clear();
    B_out           = 0;
    n_timesteps_out = 0;
    temperature_out = 1.0f;

    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf || !meta) {
        if (ctx_gguf) {
            gguf_free(ctx_gguf);
        }
        if (meta) {
            ggml_free(meta);
        }
        return false;
    }

    {  // 读取gguf中的n_timesteps/temperature元信息
        const int64_t k_nt = gguf_find_key(ctx_gguf, "mtmd.prompt_cache.n_timesteps");
        if (k_nt >= 0 && gguf_get_kv_type(ctx_gguf, k_nt) == GGUF_TYPE_INT32) {
            n_timesteps_out = (int) gguf_get_val_i32(ctx_gguf, k_nt);
        }
        const int64_t k_tmp = gguf_find_key(ctx_gguf, "mtmd.prompt_cache.temperature");
        if (k_tmp >= 0 && gguf_get_kv_type(ctx_gguf, k_tmp) == GGUF_TYPE_FLOAT32) {
            temperature_out = gguf_get_val_f32(ctx_gguf, k_tmp);
        }
    }

    // 构建张量名到文件偏移的索引表
    const int64_t                           n_tensors = gguf_get_n_tensors(ctx_gguf);
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i);
        offsets.emplace(std::string(name), off);
    }

    auto load_tensor = [&](const char * name, std::vector<uint8_t> & bytes_out, std::vector<int64_t> & ne_out) -> bool {
        ggml_tensor * meta_t = ggml_get_tensor(meta, name);
        if (!meta_t || meta_t->type != GGML_TYPE_F32) {
            return false;
        }
        const size_t nbytes = ggml_nbytes(meta_t);
        if (!t2m_read_gguf_tensor_bytes(gguf_path, offsets, std::string(name), nbytes, bytes_out)) {
            return false;
        }
        ne_out.clear();

        for (int i = 0; i < 4; ++i) {
            ne_out.push_back(meta_t->ne[i]);
        }
        return true;
    };

    {  // 加载spk向量(gguf内为CB布局)
        std::vector<uint8_t> spk_bytes;
        std::vector<int64_t> spk_ne;
        if (!load_tensor("prompt_cache.spk_cb", spk_bytes, spk_ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        if (spk_ne[0] != 192 || spk_ne[1] != 1 || spk_bytes.size() != 192 * sizeof(float)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        const int64_t B = spk_ne[1];
        B_out           = B;
        spk_bc_out.resize((size_t) B * (size_t) 192);
        std::memcpy(spk_bc_out.data(), spk_bytes.data(), spk_bytes.size());
    }

    {  // 加载conformer/estimator缓存张量
        std::vector<uint8_t> bytes;
        std::vector<int64_t> ne;

        if (!load_tensor("prompt_cache.conformer_cnn_cache", cache_out.conformer_cnn_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.conformer_cnn_ne = { ne[0], ne[1], ne[2] };

        if (!load_tensor("prompt_cache.conformer_att_cache", cache_out.conformer_att_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.conformer_att_ne = { ne[0], ne[1], ne[2], ne[3] };

        if (!load_tensor("prompt_cache.estimator_cnn_cache", cache_out.estimator_cnn_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.estimator_cnn_ne = { ne[0], ne[1], ne[2], ne[3] };

        if (!load_tensor("prompt_cache.estimator_att_cache", cache_out.estimator_att_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.estimator_att_ne = { ne[0], ne[1], ne[2], ne[3] };
    }

    cache_out.n_timesteps = n_timesteps_out;

    gguf_free(ctx_gguf);
    ggml_free(meta);
    return true;
}

}  // namespace

Token2Mel::Token2Mel() : runner_(std::make_unique<flowGGUFModelRunner>()) {}

Token2Mel::~Token2Mel() {
#if defined(ENABLE_COREML) && defined(__APPLE__)
    if (ane_handle_) {
        t2w_dit_free((t2w_dit_handle_t) ane_handle_);
        ane_handle_ = nullptr;
    }
#endif
}

bool Token2Mel::uses_vulkan() const {
    return backend_kind_ == Backend::GGUF && runner_ && runner_->uses_vulkan();
}

double Token2Mel::resolve_slow_gpu_fallback_ms(const char * env_val, double chunk_audio_ms) {
    if (env_val && env_val[0] != '\0') {
        if (omni_t2w_env_is_disabled(env_val)) {
            return 0.0;
        }
        errno = 0;
        char *       end = nullptr;
        const double v   = std::strtod(env_val, &end);
        if (errno == 0 && end != env_val && std::isfinite(v)) {
            while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
                ++end;
            }
            if (*end == '\0') {
                if (v <= 0.0) {
                    return 0.0;
                }
                return std::min(v, 600000.0);
            }
        }
    }
    // Dynamically derive default threshold from chunk audio duration (1.0x real-time for Token2Mel alone,
    // which guarantees total Token2Wav RTF > 1.3x and slower than 4T CPU when exceeded).
    if (chunk_audio_ms > 0.0 && std::isfinite(chunk_audio_ms)) {
        return chunk_audio_ms;
    }
    return 0.0;
}

int Token2Mel::resolve_step_yield_us(const char * env_enable, const char * env_us) {
    if (omni_t2w_env_is_disabled(env_enable)) {
        return -1;
    }
    if (env_us && env_us[0] != '\0') {
        errno = 0;
        char *     end = nullptr;
        const long v   = std::strtol(env_us, &end, 10);
        if (errno == 0 && end != env_us) {
            while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
                ++end;
            }
            if (*end == '\0' && v >= 0) {
                return static_cast<int>(std::min<long>(v, 10000L));
            }
        }
    }
    // Default 250us pause per ODE step boundary lets futex waiters (e.g. Vulkan APM) acquire
    // vulkan_mtx reliably on Android Bionic without starving Token2Mel (<0.8ms per 1s chunk).
    return 250;
}

bool Token2Mel::load_model(const std::string & encoder_gguf,
                           const std::string & flow_matching_gguf,
                           const std::string & flow_extra_gguf,
                           const std::string & device,
                           int                 threads,
                           const std::string & coreml_model_path) {
    // 用于加载三段GGUF并初始化runner(失败时回退到cpu)
    if (!runner_) {
        runner_ = std::make_unique<flowGGUFModelRunner>();
    }
    clear_stream_state_();
    encoder_gguf_path_           = encoder_gguf;
    flow_matching_gguf_path_     = flow_matching_gguf;
    flow_extra_gguf_path_        = flow_extra_gguf;
    loaded_threads_              = threads > 0 ? threads : omni_t2w_default_threads();
    steady_chunk_count_          = 0;
    slow_gpu_streak_             = 0;
    slow_gpu_fallback_attempted_ = false;
    slow_gpu_fallback_done_      = false;

    runner_->set_num_threads(loaded_threads_);
    if (!runner_->load_from_gguf(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device)) {
        if (device != "cpu") {
            LOG_ERROR( "Token2Mel.load_model: load_from_gguf(%s) failed, fallback to cpu\n", device.c_str());
            if (!runner_->load_from_gguf(encoder_gguf, flow_matching_gguf, flow_extra_gguf, "cpu")) {
                LOG_ERROR( "Token2Mel.load_model: fallback cpu failed\n");
                model_loaded_ = false;
                return false;
            }
        } else {
            model_loaded_ = false;
            return false;
        }
    }
    runner_->set_num_threads(loaded_threads_);

    runner_->set_export_caches_to_host(false);

    // CoreML 后端：加载 CoreML 模型
    backend_kind_       = Backend::GGUF;
    ane_handle_         = nullptr;
    coreml_model_path_.clear();
    if (!coreml_model_path.empty()) {
#if defined(ENABLE_COREML) && defined(__APPLE__)
        std::fprintf(stderr,
                     "[Token2Mel] CoreML backend requested, loading model: %s\n",
                     coreml_model_path.c_str());
        ane_handle_ = (void *) t2w_dit_load(coreml_model_path.c_str());
        if (!ane_handle_) {
            LOG_ERROR("Token2Mel.load_model: t2w_dit_load failed for %s; "
                      "falling back to GGUF DiT\n",
                      coreml_model_path.c_str());
        } else {
            coreml_model_path_ = coreml_model_path;
            backend_kind_       = Backend::ANE;
            std::fprintf(stderr, "[Token2Mel] CoreML backend ready (DiT on CoreML, encoder on %s)\n",
                         device.c_str());
            // 启用 cache 导出：encoder-only 路径需要 host conformer cache 流转
            runner_->set_export_caches_to_host(true);
            // 设置 export_caches_to_host=true 后，inference_chunk 会比平时多
            // download conformer + estimator cache，但 CoreML 模式下我们不会调
            // inference_chunk（只调 inference_chunk_encoder_only），所以只影响
            // setup_cache 阶段的一次性导出。
        }
#else
        LOG_ERROR("Token2Mel.load_model: CoreML model requested but ENABLE_COREML not set; "
                  "falling back to GGUF DiT\n");
#endif
    }

    model_loaded_   = true;
    stream_started_ = false;
    return true;
}

bool Token2Mel::load_prompt_bundle_dir(const std::string & dir, PromptBundle & out) {
    out   = PromptBundle();
    out.B = 1;

    std::vector<uint8_t> buf;

    if (!t2m_read_bin(dir + "/spk_f32.bin", buf) || buf.size() != (size_t) kSpkDim * sizeof(float)) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: failed to read spk_f32.bin from %s\n", dir.c_str());
        return false;
    }
    out.spk_bc.resize((size_t) kSpkDim);
    std::memcpy(out.spk_bc.data(), buf.data(), buf.size());

    std::vector<uint8_t> mel;
    const auto read_prompt_pair = [&](const char * tokens_name, const char * mel_name) {
        return t2m_read_bin(dir + tokens_name, buf) && buf.size() % sizeof(int32_t) == 0 &&
               t2m_read_bin(dir + mel_name, mel) && mel.size() % sizeof(float) == 0;
    };
    if (!read_prompt_pair("/prompt_tokens_i32.bin", "/prompt_mel_btc_f32.bin") &&
        !read_prompt_pair("/prompt_token_i32.bin", "/prompt_feat_f32.bin")) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: failed to read prompt tokens and mel from %s\n", dir.c_str());
        return false;
    }
    out.prompt_tokens_bt.resize(buf.size() / sizeof(int32_t));
    std::memcpy(out.prompt_tokens_bt.data(), buf.data(), buf.size());
    out.T_prompt_token = (int64_t) out.prompt_tokens_bt.size();

    const size_t n_f32 = mel.size() / sizeof(float);
    if (n_f32 % (size_t) kMelChannels != 0) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: prompt mel size not divisible by 80\n");
        return false;
    }
    out.prompt_mel_btc.resize(n_f32);
    std::memcpy(out.prompt_mel_btc.data(), mel.data(), mel.size());
    out.T_prompt_mel = (int64_t) (n_f32 / (size_t) kMelChannels);

    constexpr int32_t up_rate = 2;
    if (out.T_prompt_token <= kPreLookahead) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: prompt token length too small\n");
        return false;
    }
    const int64_t expect_T_mel = (out.T_prompt_token - (int64_t) kPreLookahead) * (int64_t) up_rate;
    if (out.T_prompt_mel != expect_T_mel) {
        LOG_ERROR(
                     "Token2Mel.load_prompt_bundle_dir: prompt bundle shape mismatch: "
                     "T_token=%lld T_mel=%lld expect_T_mel=%lld\n",
                     (long long) out.T_prompt_token, (long long) out.T_prompt_mel, (long long) expect_T_mel);
        return false;
    }

    return true;
}

bool Token2Mel::start_stream_with_prompt(const PromptBundle & prompt, int n_timesteps, float temperature) {
    clear_stream_state_();

    // 用于执行setup_cache并开始流式推理
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: model not loaded\n");
        return false;
    }
    if (prompt.B != 1) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: only B=1 is supported (got %lld)\n",
                     (long long) prompt.B);
        return false;
    }
    if ((int64_t) prompt.spk_bc.size() != (int64_t) kSpkDim) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: bad spk size\n");
        return false;
    }
    if (prompt.T_prompt_token <= 0 || (int64_t) prompt.prompt_tokens_bt.size() != prompt.T_prompt_token) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: bad prompt token size\n");
        return false;
    }
    if (prompt.T_prompt_mel <= 0 ||
        (int64_t) prompt.prompt_mel_btc.size() != prompt.T_prompt_mel * (int64_t) kMelChannels) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: bad prompt mel size\n");
        return false;
    }

    const int   use_nt   = (n_timesteps > 0) ? n_timesteps : 10;
    const float use_temp = (temperature > 0.0f) ? temperature : 1.0f;

    n_timesteps_ = use_nt;
    temperature_ = use_temp;
    spk_bc_      = prompt.spk_bc;

    // 临时开启 cache 导出以获取 host 数据
    runner_->set_export_caches_to_host(true);
    flowStreamCacheHost cache0;
    if (!runner_->setup_cache(prompt.prompt_tokens_bt.data(), 1, prompt.T_prompt_token, prompt.prompt_mel_btc.data(),
                              prompt.T_prompt_mel, kMelChannels, spk_bc_.data(), kSpkDim, n_timesteps_, temperature_,
                              cache0)) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: runner.setup_cache failed\n");
        runner_->set_export_caches_to_host(false);
        return false;
    }
    runner_->set_export_caches_to_host(false);

    if (first_chunk_tokens() < kDt &&
        !runner_->init_from_host_caches(cache0, spk_bc_.data(), 1, use_nt, use_temp, first_chunk_tokens_)) {
        return false;
    }

    cache_in_              = cache0;
    prompt_cache_base_     = cache0;
    spk_bc_base_           = spk_bc_;
    n_timesteps_base_      = n_timesteps_;
    temperature_base_      = temperature_;
    has_prompt_cache_base_ = !prompt_cache_base_.empty();
    stream_started_        = true;

    // 自动导出 prompt_cache.gguf (如果 cache 有效且同目录没有新版 GGUF)
    // 这样下次启动可以直接用 init_from_host_caches 加载，省去 setup_cache 实时计算
    if (!cache0.empty()) {
        // 导出 prompt_cache.gguf 到指定目录
        // 设置环境变量 T2W_EXPORT_CACHE_DIR 触发导出
        const char * export_dir = ::getenv("T2W_EXPORT_CACHE_DIR");
        if (export_dir && export_dir[0] != '\0') {
            std::string out_path = std::string(export_dir) + "/prompt_cache.gguf";
            std::ifstream probe(out_path);
            if (!probe.good()) {
                // 写 GGUF
                gguf_context * guf = gguf_init_empty();
                if (guf) {
                    gguf_set_val_i32(guf, "mtmd.prompt_cache.version", 2);
                    gguf_set_val_i32(guf, "mtmd.prompt_cache.n_timesteps", n_timesteps);
                    gguf_set_val_f32(guf, "mtmd.prompt_cache.temperature", temperature);
                    gguf_set_val_i32(guf, "mtmd.prompt_cache.pre_lookahead", kPreLookahead);
                    gguf_set_val_i32(guf, "mtmd.prompt_cache.chunk_main", kChunkMain);
                    gguf_set_val_i32(guf, "mtmd.prompt_cache.chunk_total", kDt);
                    gguf_set_val_i32(guf, "mtmd.prompt_cache.up_rate", 2);

                    // spk_cb: 直接用 BC layout (就是 spk_bc_ 的数据)
                    ggml_init_params p = { 256 * 1024, nullptr, true };
                    ggml_context * tmp = ggml_init(p);
                    if (tmp) {
                        ggml_tensor * spk = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, kSpkDim);
                        ggml_set_name(spk, "prompt_cache.spk_cb");
                        spk->data = (void *) spk_bc_.data();
                        gguf_add_tensor(guf, spk);

                        auto add_cache = [&](const char * name, const std::vector<uint8_t> & bytes,
                                             const std::vector<int64_t> & ne) {
                            int ndims = (int) ne.size();
                            ggml_tensor * t = nullptr;
                            if (ndims == 3)
                                t = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
                            else if (ndims == 4)
                                t = ggml_new_tensor_4d(tmp, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
                            else
                                return;
                            ggml_set_name(t, name);
                            t->data = (void *) bytes.data();
                            gguf_add_tensor(guf, t);
                        };
                        add_cache("prompt_cache.conformer_cnn_cache", cache0.conformer_cnn_cache, cache0.conformer_cnn_ne);
                        add_cache("prompt_cache.conformer_att_cache", cache0.conformer_att_cache, cache0.conformer_att_ne);
                        add_cache("prompt_cache.estimator_cnn_cache", cache0.estimator_cnn_cache, cache0.estimator_cnn_ne);
                        add_cache("prompt_cache.estimator_att_cache", cache0.estimator_att_cache, cache0.estimator_att_ne);

                        if (gguf_write_to_file(guf, out_path.c_str(), false)) {
                            std::fprintf(stderr, "[Token2Mel] exported prompt_cache.gguf: %s\n", out_path.c_str());
                        }
                        ggml_free(tmp);
                    }
                    gguf_free(guf);
                }
            }
        }
    }

    return true;
}

bool Token2Mel::start_stream_with_prompt_cache_gguf(const std::string & prompt_cache_gguf_path,
                                                    int                 n_timesteps,
                                                    float               temperature) {
    // 用于从prompt_cache.gguf恢复缓存并初始化runner状态
    clear_stream_state_();
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: model not loaded\n");
        return false;
    }

    flowStreamCacheHost cache_host;
    std::vector<float>  spk_bc;
    int64_t             B         = 0;
    int                 n_ts_file = 0;
    float               temp_file = 1.0f;
    if (!t2m_load_prompt_cache_gguf(prompt_cache_gguf_path, cache_host, spk_bc, B, n_ts_file, temp_file)) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: failed to load cache gguf: %s\n",
                     prompt_cache_gguf_path.c_str());
        return false;
    }
    if (B != 1) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: only B=1 is supported (got %lld)\n",
                     (long long) B);
        return false;
    }

    // Dynamic n_timesteps: if caller passes <= 0, use mtmd.prompt_cache.n_timesteps (default 10).
    const int   use_nt   = (n_timesteps > 0) ? n_timesteps : (n_ts_file > 0 ? n_ts_file : 10);
    const float use_temp = (temperature > 0.0f) ? temperature : (temp_file > 0.0f ? temp_file : 1.0f);

    n_timesteps_ = use_nt;
    temperature_ = use_temp;
    spk_bc_      = spk_bc;

    if (backend_kind_ == Backend::ANE) {
        // ANE 路径：encoder-only graph 走 GGUF；DiT × n_timesteps 走 ANE。
        // 不调用 init_from_host_caches（那会建 GGUF inference graph 占内存却用不上），
        // 直接把 cache_host 的 conformer 部分塞给 cache_in_ 给后续 encoder-only 用。
        cache_in_.clear();
        cache_in_.conformer_cnn_cache = cache_host.conformer_cnn_cache;
        cache_in_.conformer_cnn_ne    = cache_host.conformer_cnn_ne;
        cache_in_.conformer_att_cache = cache_host.conformer_att_cache;
        cache_in_.conformer_att_ne    = cache_host.conformer_att_ne;
        cache_in_.n_timesteps         = use_nt;
        if (!start_stream_ane_(cache_host)) {
            LOG_ERROR("Token2Mel.start_stream_with_prompt_cache_gguf: start_stream_ane_ failed\n");
            clear_stream_state_();
            return false;
        }
    } else if (!runner_->init_from_host_caches(cache_host, spk_bc.data(), B, use_nt, use_temp, first_chunk_tokens_)) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: runner.init_from_host_caches failed\n");
        clear_stream_state_();
        return false;
    }

    // The runner and ANE upload/copy their working state before returning.
    // Keep the loaded host storage as the immutable baseline for reset_stream().
    prompt_cache_base_     = std::move(cache_host);
    spk_bc_base_           = std::move(spk_bc);
    n_timesteps_base_      = use_nt;
    temperature_base_      = use_temp;
    has_prompt_cache_base_ = !prompt_cache_base_.empty();
    stream_started_        = true;
    return true;
}

bool Token2Mel::ensure_ready_for_infer() const {
    // 用于检查模型与stream状态是否就绪
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel: model not loaded\n");
        return false;
    }
    if (!stream_started_) {
        LOG_ERROR( "Token2Mel: stream not started (call start_stream_with_prompt)\n");
        return false;
    }
    if ((int64_t) spk_bc_.size() != (int64_t) kSpkDim) {
        LOG_ERROR( "Token2Mel: missing speaker embedding\n");
        return false;
    }
    return true;
}

bool Token2Mel::transition_vulkan_to_cpu_locked(std::unique_lock<std::mutex> * vulkan_lock,
                                                const std::function<bool()> &  build_cpu_unlocked,
                                                const std::function<void()> &  commit_and_destroy_vulkan_locked) {
    const bool had_lock = vulkan_lock && vulkan_lock->owns_lock();
    // Release vulkan_lock while loading CPU weights from storage so Vulkan APM is not stalled.
    if (had_lock) {
        vulkan_lock->unlock();
    }
    const bool ready = build_cpu_unlocked ? build_cpu_unlocked() : false;
    if (!ready) {
        if (had_lock) {
            vulkan_lock->lock();
        }
        return false;
    }
    // Serialize Vulkan runner teardown under vulkan_lock so ggml_vk_cleanup never races
    // with concurrent Vulkan APM execution, then release the lock for the CPU stream.
    if (had_lock) {
        vulkan_lock->lock();
        if (commit_and_destroy_vulkan_locked) {
            commit_and_destroy_vulkan_locked();
        }
        vulkan_lock->unlock();
    } else if (commit_and_destroy_vulkan_locked) {
        commit_and_destroy_vulkan_locked();
    }
    return true;
}

bool Token2Mel::try_fallback_slow_gpu_to_cpu_(std::unique_lock<std::mutex> * vulkan_lock) {
    if (slow_gpu_fallback_attempted_ || !runner_ || !uses_vulkan()) {
        return false;
    }
    if (encoder_gguf_path_.empty() || flow_matching_gguf_path_.empty() || flow_extra_gguf_path_.empty()) {
        slow_gpu_fallback_attempted_ = true;
        return false;
    }

    flowStreamCacheHost live_cache;
    std::string         rng_state;
    if (!runner_->export_live_caches(live_cache) || !runner_->export_rng_state(rng_state)) {
        slow_gpu_fallback_attempted_ = true;
        return false;
    }

    auto         cpu_runner = std::make_unique<flowGGUFModelRunner>();
    const double slow_ms    = runner_->last_compute_ms();
    const bool   switched   = transition_vulkan_to_cpu_locked(
        vulkan_lock,
        [&]() -> bool {
            cpu_runner->set_num_threads(loaded_threads_);
            const bool loaded =
                cpu_runner->load_from_gguf(encoder_gguf_path_, flow_matching_gguf_path_, flow_extra_gguf_path_, "cpu");
            if (loaded) {
                cpu_runner->set_num_threads(loaded_threads_);
                cpu_runner->set_export_caches_to_host(false);
            }
            return loaded &&
                   cpu_runner->init_from_host_caches(live_cache, spk_bc_.data(), 1, n_timesteps_, temperature_,
                                                     first_chunk_tokens_) &&
                   cpu_runner->import_rng_state(rng_state);
        },
        [&]() {
            auto old_runner         = std::move(runner_);
            runner_                 = std::move(cpu_runner);
            slow_gpu_fallback_done_ = true;
            old_runner.reset();
        });
    slow_gpu_fallback_attempted_ = true;
    if (!switched) {
        LOG_ERROR("Token2Mel: slow-GPU CPU fallback failed; keeping Vulkan runner intact\n");
        return false;
    }

    std::fprintf(stderr,
                 "[Token2Mel] slow Vulkan GPU detected (%.1f ms/chunk); switched live stream to CPU (%d threads)\n",
                 slow_ms, loaded_threads_);
    return true;
}

bool Token2Mel::infer_one_chunk(const std::vector<int32_t> &   chunk_bt,
                                bool                           last_chunk,
                                std::vector<float> &           mel_bct,
                                std::unique_lock<std::mutex> * vulkan_lock) {
    mel_bct.clear();
    if (!ensure_ready_for_infer() || !runner_) {
        return false;
    }
    flowStreamCacheHost cache_out;
    if (!runner_->inference_chunk(chunk_bt.data(), 1, static_cast<int64_t>(chunk_bt.size()), spk_bc_.data(), kSpkDim,
                                  last_chunk, cache_in_, n_timesteps_, temperature_, mel_bct, cache_out,
                                  vulkan_lock)) {
        LOG_ERROR( "Token2Mel.infer_one_chunk: runner.inference_chunk failed\n");
        return false;
    }

    cache_in_ = cache_out;

    if (!last_chunk && uses_vulkan() && !slow_gpu_fallback_attempted_) {
        const int64_t chunk_idx = steady_chunk_count_++;
        if (chunk_idx >= 1) {
            const int64_t mel_frames     = static_cast<int64_t>(mel_bct.size()) / kMelChannels;
            const double  chunk_audio_ms = static_cast<double>(mel_frames * Token2Wav::kSamplesPerMel) * 1000.0 /
                                           static_cast<double>(Token2Wav::kSampleRate);
            const double  threshold_ms =
                resolve_slow_gpu_fallback_ms(std::getenv("OMNI_T2W_SLOW_GPU_FALLBACK_MS"), chunk_audio_ms);
            if (threshold_ms > 0.0 && runner_->last_compute_ms() > threshold_ms) {
                ++slow_gpu_streak_;
                if (slow_gpu_streak_ >= 2) {
                    try_fallback_slow_gpu_to_cpu_(vulkan_lock);
                }
            } else {
                slow_gpu_streak_ = 0;
            }
        }
    }
    return true;
}

// ===========================================================================
// CoreML 路径：encoder 走 GGUF Metal，DiT 走 CoreML
// ===========================================================================

bool Token2Mel::start_stream_ane_(const flowStreamCacheHost & host_cache) {
    // 复用 GGUF prompt setup_cache 输出的 5D estimator cache 做 voice cloning 起点。
    // GGUF 实测 ne layout（ggml ne 顺序：ne0=fastest, ne3=slowest）:
    //   cnn: (1024, 2,           depth*n_step=80, B=2)
    //        row-major mem: cnn5d[b][d*n_step+s][c2][c1]，元素总数=B*depth*n_step*2*1024
    //   att: (128, T_real=302,   num_heads*depth*n_step=640, B=2)
    //        row-major mem: att5d[b][h*depth*n_step+...][T][hd2]
    //
    // 实际 5D 内存语义（验证：B=2 在 ne3 最慢；depth*n_step 是把 (depth, n_step) 摊成 1D，
    // 顺序需要进一步细究——这里假定 ne2 内层是按 [d=0..D-1, s=0..n-1] 排，即慢轴 d 快轴 s）：
    //   cnn5d[b, d, s, c, t]  →  mem[((b*D + d)*n_step + s) * 2*1024 + c*2 + t]   注意 c 慢 t 快
    //                          但 ne0=1024=c, ne1=2=t，所以 c 是 ne1 慢，t 是 ne0 快，看代码:
    //   实际 ggml row-major: mem[ne3*ne2*ne1*ne0 idx] = idx0*1 + idx1*ne0 + idx2*ne0*ne1 + idx3*ne0*ne1*ne2
    //   所以 cnn 索引 (idx3=b, idx2=ds, idx1=t, idx0=c) → mem[b][ds][t][c]
    //
    // 目标 ANE 4D（每 timestep 一份）：
    //   cnn4d[d*B + b, c1+c2=1024, t=2]  row-major  → cnn[idxB*1024*2 + c*2 + t]
    //   att4d[d*B + b, num_heads=8, T_pad=600, hd2=128] row-major
    //        其中 prompt setup 输出 T_real=302，pad 到 max_cache_len=600（前 valid，后 0）
    if (!ane_handle_) {
        return false;
    }
    const size_t one_cnn_elems = (size_t) kAneDepth * kAneB * 1024 * 2;
    const size_t one_att_elems = (size_t) kAneDepth * kAneB * kAneNumHeads
                                  * kAneMaxCacheLen * (2 * kAneHeadDim);
    ane_cnn_caches_.assign((size_t) n_timesteps_, std::vector<float>(one_cnn_elems, 0.0f));
    ane_att_caches_.assign((size_t) n_timesteps_, std::vector<float>(one_att_elems, 0.0f));
    ane_valid_cache_len_ = 0;
    ane_spk_proj_b2_80_.clear();

    // 把 GGUF setup_cache 输出的 packed estimator cache fold 成 ANE 期望的
    // per-timestep 4D layout，让 ANE 起步就有 prompt 的 voice-cloning state。
    //
    // GGUF packed layout（依据 fm_cfm_view_*_packed 实现 + 实测 ne 反推）:
    //   slot = step * depth + block_idx        (n_step 在外慢，depth 在内快)
    //   cnn ne = (C=1024, pad=2,    total_slots=n_step*depth, B=2)
    //            row-major mem:   mem[b][slot][t][c]     ← c 最快
    //   att ne = (D2=128, T_real,   num_heads*total_slots, B=2)
    //            row-major mem:   mem[b][slot*nh+h][t][c] ← c 最快
    //
    // ANE per-step 期望（与 ane_export_dit.py + verify_dit_ane.py 一致）:
    //   cnn (depth*B=32, 1024, 2)         row-major mem[d*B+b][c][t] ← t 最快
    //   att (depth*B=32, 8, T_pad=600, 128) row-major mem[d*B+b][h][t][c] ← c 最快
    //
    // 重要：cnn 最后两维 (c,t) 在 GGUF 是 c 最快、ANE 是 t 最快 → 需要 transpose
    //       att 最后两维 (t,c) 两边都是 c 最快 → 直接 memcpy 一行 D2 即可
    if (host_cache.n_timesteps != n_timesteps_ ||
        host_cache.estimator_cnn_ne.size() != 4 ||
        host_cache.estimator_att_ne.size() != 4) {
        std::fprintf(stderr, "[t2w-ane] cache fold skipped (n_step or ne mismatch); cold-start\n");
        return true;
    }

    const int64_t depth_i      = (int64_t) kAneDepth;
    const int64_t B_i          = (int64_t) kAneB;
    const int64_t H_i          = (int64_t) kAneNumHeads;
    const int64_t D2_i         = (int64_t) 2 * kAneHeadDim;
    const int64_t total_slots  = (int64_t) n_timesteps_ * depth_i;

    // -- cnn validate --
    const int64_t cnn_C   = host_cache.estimator_cnn_ne[0];
    const int64_t cnn_pad = host_cache.estimator_cnn_ne[1];
    if (cnn_C != 1024 || cnn_pad != 2 ||
        host_cache.estimator_cnn_ne[2] != total_slots ||
        host_cache.estimator_cnn_ne[3] != B_i) {
        std::fprintf(stderr,
                     "[t2w-ane] cnn cache ne unexpected ([%lld,%lld,%lld,%lld]); cold-start\n",
                     (long long) host_cache.estimator_cnn_ne[0],
                     (long long) host_cache.estimator_cnn_ne[1],
                     (long long) host_cache.estimator_cnn_ne[2],
                     (long long) host_cache.estimator_cnn_ne[3]);
        return true;
    }
    const size_t cnn_bytes_expect =
        (size_t) cnn_C * cnn_pad * total_slots * B_i * sizeof(float);
    if (host_cache.estimator_cnn_cache.size() != cnn_bytes_expect) {
        std::fprintf(stderr,
                     "[t2w-ane] cnn cache size mismatch (got %zu expect %zu); cold-start\n",
                     host_cache.estimator_cnn_cache.size(), cnn_bytes_expect);
        return true;
    }

    // -- att validate --
    const int64_t att_D2 = host_cache.estimator_att_ne[0];
    const int64_t T_real = host_cache.estimator_att_ne[1];
    if (att_D2 != D2_i ||
        host_cache.estimator_att_ne[2] != H_i * total_slots ||
        host_cache.estimator_att_ne[3] != B_i) {
        std::fprintf(stderr,
                     "[t2w-ane] att cache ne unexpected ([%lld,%lld,%lld,%lld]); cold-start\n",
                     (long long) host_cache.estimator_att_ne[0],
                     (long long) host_cache.estimator_att_ne[1],
                     (long long) host_cache.estimator_att_ne[2],
                     (long long) host_cache.estimator_att_ne[3]);
        return true;
    }
    const size_t att_bytes_expect =
        (size_t) att_D2 * T_real * H_i * total_slots * B_i * sizeof(float);
    if (host_cache.estimator_att_cache.size() != att_bytes_expect) {
        std::fprintf(stderr,
                     "[t2w-ane] att cache size mismatch (got %zu expect %zu); cold-start\n",
                     host_cache.estimator_att_cache.size(), att_bytes_expect);
        return true;
    }

    const int64_t T_pad = (int64_t) kAneMaxCacheLen;
    const float * cnn_src = reinterpret_cast<const float *>(host_cache.estimator_cnn_cache.data());
    const float * att_src = reinterpret_cast<const float *>(host_cache.estimator_att_cache.data());

    // ---- CNN fold（含 (c,t) transpose）----
    // src per (b, slot): C * pad floats，contiguous，row-major mem[t][c] (c 最快)
    // dst per (s, d, b): C * pad floats，row-major mem[c][t] (t 最快)
    const size_t cnn_per_slot   = (size_t) cnn_C * (size_t) cnn_pad;       // C*T = 2048
    const size_t cnn_per_step_dB = (size_t) (depth_i * B_i) * cnn_per_slot;
    for (int s = 0; s < n_timesteps_; ++s) {
        for (int d = 0; d < kAneDepth; ++d) {
            for (int b = 0; b < kAneB; ++b) {
                const int64_t slot     = (int64_t) s * depth_i + d;
                // src 偏移：b*(C*pad*total_slots) + slot*(C*pad)
                const float * src      = cnn_src
                                       + (size_t) b * cnn_per_slot * (size_t) total_slots
                                       + (size_t) slot * cnn_per_slot;
                // dst 偏移：(d*B + b)*(C*pad)
                float * dst            = ane_cnn_caches_[(size_t) s].data()
                                       + (size_t) (d * kAneB + b) * cnn_per_slot;
                // 转置：src[t*C + c] → dst[c*T + t]
                for (int64_t c = 0; c < cnn_C; ++c) {
                    for (int64_t t = 0; t < cnn_pad; ++t) {
                        dst[c * cnn_pad + t] = src[t * cnn_C + c];
                    }
                }
            }
        }
    }

    // ---- ATT fold（不需要 transpose，按 head 拷贝一段 T_real*D2 bytes）----
    // src per (b, slot, h): T_real * D2 floats，contiguous, row-major mem[t][c]
    // dst per (s, d, b, h): T_pad * D2 floats，前 T_real*D2 是真值，后段 0
    const size_t att_per_slot_h    = (size_t) T_real * (size_t) D2_i;          // T_real * D2 = 38656
    const size_t att_per_slot      = (size_t) H_i * att_per_slot_h;            // H * T_real * D2
    const size_t att_per_b         = (size_t) total_slots * att_per_slot;      // total_slots * H * T_real * D2
    const size_t att_dst_per_h     = (size_t) T_pad * (size_t) D2_i;
    const size_t att_dst_per_dB    = (size_t) H_i * att_dst_per_h;
    for (int s = 0; s < n_timesteps_; ++s) {
        for (int d = 0; d < kAneDepth; ++d) {
            for (int b = 0; b < kAneB; ++b) {
                const int64_t slot   = (int64_t) s * depth_i + d;
                const float * src_b_slot = att_src + (size_t) b * att_per_b + (size_t) slot * att_per_slot;
                float * dst_dB           = ane_att_caches_[(size_t) s].data()
                                         + (size_t) (d * kAneB + b) * att_dst_per_dB;
                for (int h = 0; h < kAneNumHeads; ++h) {
                    const float * src_h = src_b_slot + (size_t) h * att_per_slot_h;
                    float *       dst_h = dst_dB + (size_t) h * att_dst_per_h;
                    std::memcpy(dst_h, src_h, att_per_slot_h * sizeof(float));
                    // 后 (T_pad - T_real) * D2 个 float 已经在 assign 时初始化成 0
                }
            }
        }
    }

    ane_valid_cache_len_ = (int) std::min<int64_t>(T_real, kAneMaxCacheLen);
    std::fprintf(stderr,
                 "[t2w-ane] folded prompt estimator cache: T_real=%lld T_pad=%lld valid=%d\n",
                 (long long) T_real, (long long) T_pad, ane_valid_cache_len_);
    return true;
}

bool Token2Mel::infer_one_chunk_ane_(const std::vector<int32_t> & chunk_bt, bool last_chunk,
                                     std::vector<float> & mel_bct) {
    mel_bct.clear();
#if !(defined(ENABLE_COREML) && defined(__APPLE__))
    (void) chunk_bt; (void) last_chunk;
    LOG_ERROR("Token2Mel.infer_one_chunk_ane_: built without ENABLE_COREML\n");
    return false;
#else
    if (!ensure_ready_for_infer() || !ane_handle_) {
        return false;
    }
    if ((int64_t) chunk_bt.size() != (int64_t) kDt) {
        LOG_ERROR("Token2Mel.infer_one_chunk_ane_: expected dt=%d tokens, got %lld\n",
                  (int) kDt, (long long) chunk_bt.size());
        return false;
    }

    // ---- Step 1: GGUF encoder-only -> mu (1, 80, 56), spk_proj (1, 80) ----
    // CoreML 模型的 chunk_size 写死 56 = kDt(28) * up_rate(2)。
    // GGUF encoder 默认 last_chunk=False 时只输出 kChunkMain*2=50 mel（剥掉 lookahead），
    // 形状跟 ANE 静态形状对不上。这里**对 encoder 永远走 last_chunk=true**，让它输出 56 mel
    // 喂给 ANE。**但 DiT 输出的 56 mel 中末尾 6 个对应 lookahead，跟下一个 chunk 开头 6 个
    // 重叠**——如果原样吐给 vocoder，**听起来就是"重音节/卡字"**（每帧多 0.12s 重复的音）。
    //
    // 处理方式（与 baseline GGUF inference_chunk 输出语义对齐）:
    //   非 stream-end 帧：取前 kChunkMain*2 = 50 mel
    //   真正 stream-end 帧：取全部 56 mel（最后一段含 lookahead 的 0.12s 也吐出来）
    std::vector<float>  mu_bct;
    std::vector<float>  spk_proj_b80;
    flowStreamCacheHost cache_out;
    {
        omni::flow::profile::ScopeTimer _t("t2m.ane.encoder");
        if (!runner_->inference_chunk_encoder_only(
                chunk_bt.data(), 1, kDt, spk_bc_.data(), kSpkDim,
                /*last_chunk=*/true, cache_in_, mu_bct, spk_proj_b80, cache_out)) {
            LOG_ERROR("Token2Mel.infer_one_chunk_ane_: encoder_only failed\n");
            return false;
        }
    }
    cache_in_ = cache_out;

    const size_t one_xmcf  = (size_t) kMelChannels * (size_t) kAneChunkSize;  // 80 * 56 = 4480
    const size_t batch_xmcf = (size_t) kAneB * one_xmcf;                       // 8960

    if (mu_bct.size() != one_xmcf) {
        LOG_ERROR("Token2Mel.infer_one_chunk_ane_: mu shape mismatch (got %zu expect %zu)\n",
                  mu_bct.size(), one_xmcf);
        return false;
    }
    if (spk_proj_b80.size() != (size_t) kMelChannels) {
        LOG_ERROR("Token2Mel.infer_one_chunk_ane_: spk_proj shape mismatch (got %zu expect %d)\n",
                  spk_proj_b80.size(), (int) kMelChannels);
        return false;
    }

    // ---- Step 2: 准备 batch=2 (CFG cond+uncond) 输入 ----
    // mu_b2: [mu; 0]   spks_b2: [spk_proj; 0]   cond_b2: 全 0 (与 inference_chunk 内 ggml_scale(mu,0) 一致)
    std::vector<float> mu_b2(batch_xmcf, 0.0f);
    std::memcpy(mu_b2.data(), mu_bct.data(), one_xmcf * sizeof(float));
    std::vector<float> spks_b2((size_t) kAneB * (size_t) kMelChannels, 0.0f);
    std::memcpy(spks_b2.data(), spk_proj_b80.data(), (size_t) kMelChannels * sizeof(float));
    const std::vector<float> cond_b2(batch_xmcf, 0.0f);

    // ---- Step 3: attn_mask (B=2, T=56, T+max_cache=656)  fp32 additive ----
    const int chunk_T = kAneChunkSize;
    const int total_K = kAneChunkSize + kAneMaxCacheLen;
    std::vector<float> mask_b2((size_t) kAneB * (size_t) chunk_T * (size_t) total_K, kAneAttnMaskBigNeg);
    const int valid = std::min(ane_valid_cache_len_, (int) kAneMaxCacheLen);
    for (int b = 0; b < kAneB; ++b) {
        for (int t = 0; t < chunk_T; ++t) {
            float * row = mask_b2.data() + ((size_t) b * (size_t) chunk_T + (size_t) t) * (size_t) total_K;
            for (int k = 0; k < chunk_T + valid; ++k) {
                row[k] = 0.0f;
            }
        }
    }

    // ---- Step 4: x_init = z (跨 chunk 顺序消费 noise) ----
    // 与 baseline GGUF 路径 fmCausalConditionalCFM::deterministic_noise 对齐：
    //   后者用 `static std::mt19937 gen(42)`，所有 chunk 共享一个 generator 顺序消费。
    // 这里同样 process 范围 static，**不要在每个 chunk 重置 seed**，否则每帧 x_init
    // 都是同一组随机数，TTS 输出会出现"重音节/卡字"（每帧像新句子起头）。
    std::vector<float> x_b1(one_xmcf);
    {
        static std::mt19937             ane_noise_gen(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < one_xmcf; ++i) {
            x_b1[i] = temperature_ * dist(ane_noise_gen);
        }
    }

    // ---- Step 5: cosine t_span ----
    std::vector<float> t_span((size_t) n_timesteps_ + 1);
    for (int i = 0; i <= n_timesteps_; ++i) {
        const double u = (double) i / (double) n_timesteps_;
        t_span[(size_t) i] = (float) (1.0 - std::cos(u * 0.5 * M_PI));
    }

    // ---- Step 6: Euler ODE × n_timesteps，每步调一次 ANE ----
    std::vector<float> x_b2(batch_xmcf);
    std::vector<float> t_b2((size_t) kAneB);
    std::vector<float> feat_b2(batch_xmcf);
    const size_t cnn_elems = (size_t) kAneDepth * (size_t) kAneB * 1024ull * 2ull;
    const size_t att_elems = (size_t) kAneDepth * (size_t) kAneB * (size_t) kAneNumHeads
                            * (size_t) kAneMaxCacheLen * (2ull * (size_t) kAneHeadDim);
    std::vector<float> cnn_out(cnn_elems);
    std::vector<float> att_out(att_elems);

    float t_scalar = t_span[0];
    float dt       = t_span[1] - t_span[0];

    {
        omni::flow::profile::ScopeTimer _t("t2m.ane.dit");
        for (int step = 1; step <= n_timesteps_; ++step) {
            std::memcpy(x_b2.data(),             x_b1.data(), one_xmcf * sizeof(float));
            std::memcpy(x_b2.data() + one_xmcf,  x_b1.data(), one_xmcf * sizeof(float));
            t_b2[0] = t_scalar;
            t_b2[1] = t_scalar;

            int rc = t2w_dit_predict(
                (t2w_dit_handle_t) ane_handle_,
                x_b2.data(), mu_b2.data(), t_b2.data(), spks_b2.data(), cond_b2.data(),
                ane_cnn_caches_[(size_t) step - 1].data(),
                ane_att_caches_[(size_t) step - 1].data(),
                mask_b2.data(),
                feat_b2.data(), cnn_out.data(), att_out.data());
            if (rc != 0) {
                LOG_ERROR("Token2Mel.infer_one_chunk_ane_: t2w_dit_predict failed rc=%d at step=%d\n",
                          rc, step);
                return false;
            }

            // CFG + Euler step：dphi = (1+cfg)*cond - cfg*uncond； x = x + dt*dphi
            const float k1 = 1.0f + kAneCfgRate;
            const float k2 = kAneCfgRate;
            for (size_t i = 0; i < one_xmcf; ++i) {
                const float dphi = k1 * feat_b2[i] - k2 * feat_b2[one_xmcf + i];
                x_b1[i] = x_b1[i] + dt * dphi;
            }

            t_scalar += dt;
            if (step < n_timesteps_) {
                dt = t_span[(size_t) step + 1] - t_scalar;
            }

            std::swap(ane_cnn_caches_[(size_t) step - 1], cnn_out);
            std::swap(ane_att_caches_[(size_t) step - 1], att_out);
        }
    }

    // ---- Step 7: x_b1 (B=1, C=80, T=56) row-major mem[c][t] → mel_bct ----
    // 非 last_chunk：strip 末尾 kPreLookahead*2 = 6 mel frames（lookahead 区会跟下一个 chunk
    //                开头重复），只保留前 kChunkMain*2 = 50 frames，跟 baseline GGUF 输出语义一致。
    // last_chunk：保留全部 kAneChunkSize = 56 frames。
    constexpr int kMelMain      = kChunkMain * 2;        // 50
    constexpr int kMelLookahead = kPreLookahead * 2;     // 6
    static_assert(kMelMain + kMelLookahead == kAneChunkSize,
                  "ANE chunk size must equal main+lookahead mel frames");
    const int n_out_mel = last_chunk ? (int) kAneChunkSize : kMelMain;
    mel_bct.resize((size_t) kMelChannels * (size_t) n_out_mel);
    for (int c = 0; c < (int) kMelChannels; ++c) {
        std::memcpy(mel_bct.data() + (size_t) c * (size_t) n_out_mel,
                    x_b1.data()    + (size_t) c * (size_t) kAneChunkSize,
                    (size_t) n_out_mel * sizeof(float));
    }

    ane_valid_cache_len_ = std::min(ane_valid_cache_len_ + (int) kAneChunkSize, (int) kAneMaxCacheLen);
    return true;
#endif
}

void Token2Mel::append_bct_along_time(const std::vector<float> & src_bct,
                                      int64_t                    B,
                                      int64_t                    C,
                                      std::vector<float> &       dst_bct_inout) {
    if (B <= 0 || C <= 0) {
        return;
    }
    if (src_bct.empty()) {
        return;
    }

    const int64_t src_T = (int64_t) src_bct.size() / (B * C);
    if (src_T <= 0) {
        return;
    }

    const int64_t dst_T = dst_bct_inout.empty() ? 0 : (int64_t) dst_bct_inout.size() / (B * C);

    std::vector<float> next((size_t) (B * C * (dst_T + src_T)));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            float * dst = next.data() + (size_t) b * (size_t) C * (size_t) (dst_T + src_T) +
                          (size_t) c * (size_t) (dst_T + src_T);
            if (!dst_bct_inout.empty()) {
                const float * src0 =
                    dst_bct_inout.data() + (size_t) b * (size_t) C * (size_t) dst_T + (size_t) c * (size_t) dst_T;
                std::memcpy(dst, src0, (size_t) dst_T * sizeof(float));
            }
            const float * src1 =
                src_bct.data() + (size_t) b * (size_t) C * (size_t) src_T + (size_t) c * (size_t) src_T;
            std::memcpy(dst + (size_t) dst_T, src1, (size_t) src_T * sizeof(float));
        }
    }

    dst_bct_inout.swap(next);
}

bool Token2Mel::push_tokens(const int32_t *                tokens,
                            int64_t                        n_tokens,
                            bool                           is_final,
                            std::vector<float> &           mel_bct_out,
                            std::unique_lock<std::mutex> * vulkan_lock) {
    // 用于将tokens补齐并推理一次(必要时按n_tokens裁剪输出T)
    mel_bct_out.clear();
    if (!ensure_ready_for_infer()) {
        return false;
    }

    if (n_tokens < 0 || n_tokens > kDt) {
        LOG_ERROR( "Token2Mel.push_tokens: expected 0 < n_tokens <= %d, got %lld\n", (int) kDt,
                     (long long) n_tokens);
        return false;
    }
    if (n_tokens == 0) {
        return true;
    }

    // Only the configured full non-final window can use the short graph.
    // Final windows retain the existing pad-then-crop behavior.
    const int64_t graph_tokens = !is_final && n_tokens == first_chunk_tokens() ? n_tokens : kDt;
    chunk_bt_buf_.assign((size_t) graph_tokens, kPadToken);
    if (tokens && n_tokens > 0) {
        std::memcpy(chunk_bt_buf_.data(), tokens, (size_t) n_tokens * sizeof(int32_t));
    }

    const bool ok = (backend_kind_ == Backend::ANE)
                        ? infer_one_chunk_ane_(chunk_bt_buf_, is_final, mel_chunk_buf_)
                        : infer_one_chunk(chunk_bt_buf_, is_final, mel_chunk_buf_, vulkan_lock);
    if (!ok) {
        return false;
    }

    if (n_tokens > 0) {
        const int64_t B           = 1;
        const int64_t C           = kMelChannels;
        const int64_t T           = (int64_t) mel_chunk_buf_.size() / (B * C);
        const int64_t valid_T = valid_mel_frames(graph_tokens, n_tokens, is_final);
        if (T < valid_T) {
            LOG_ERROR("Token2Mel.push_tokens: produced fewer mel frames than expected\n");
            return false;
        }
        if (valid_T < T && valid_T > 0) {
            mel_bct_out.resize((size_t) B * (size_t) C * (size_t) valid_T);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t c = 0; c < C; ++c) {
                    const float * src =
                        mel_chunk_buf_.data() + (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T;
                    float * dst =
                        mel_bct_out.data() + (size_t) b * (size_t) C * (size_t) valid_T + (size_t) c * (size_t) valid_T;
                    std::memcpy(dst, src, (size_t) valid_T * sizeof(float));
                }
            }
            return true;
        }
    }

    mel_bct_out.swap(mel_chunk_buf_);

    return true;
}

void Token2Mel::clear_stream_state_() {
    if (runner_) {
        runner_->reset_stream();
    }
    stream_started_        = false;
    steady_chunk_count_    = 0;
    slow_gpu_streak_       = 0;
    spk_bc_.clear();
    cache_in_.clear();
    has_prompt_cache_base_ = false;
    prompt_cache_base_.clear();
    spk_bc_base_.clear();
    // ANE 模式：重置 per-timestep cache（不释放 ane_handle_，可复用）
    ane_cnn_caches_.clear();
    ane_att_caches_.clear();
    ane_spk_proj_b2_80_.clear();
    ane_valid_cache_len_ = 0;
}

bool Token2Mel::reset_stream() {
    steady_chunk_count_ = 0;
    slow_gpu_streak_    = 0;
    if (model_loaded_ && has_prompt_cache_base_ && !prompt_cache_base_.empty() &&
        (int64_t) spk_bc_base_.size() == (int64_t) kSpkDim && runner_) {
        n_timesteps_ = n_timesteps_base_;
        temperature_ = temperature_base_;
        spk_bc_      = spk_bc_base_;

        if (backend_kind_ == Backend::ANE) {
            runner_->reset_stream();
            cache_in_.clear();
            cache_in_.conformer_cnn_cache = prompt_cache_base_.conformer_cnn_cache;
            cache_in_.conformer_cnn_ne    = prompt_cache_base_.conformer_cnn_ne;
            cache_in_.conformer_att_cache = prompt_cache_base_.conformer_att_cache;
            cache_in_.conformer_att_ne    = prompt_cache_base_.conformer_att_ne;
            cache_in_.n_timesteps         = n_timesteps_base_;
            stream_started_               = start_stream_ane_(prompt_cache_base_);
            return stream_started_;
        }

        if (runner_->restore_host_caches(prompt_cache_base_, spk_bc_base_.data(), 1, n_timesteps_base_,
                                         temperature_base_, first_chunk_tokens_)) {
            cache_in_.clear();
            stream_started_ = true;
            return stream_started_;
        }
    }
    // A failed upload can be retried on the next reset using the same baseline.
    if (runner_) {
        runner_->reset_stream();
    }
    cache_in_.clear();
    spk_bc_.clear();
    stream_started_ = false;
    return false;
}

bool Token2MelSession::init_from_prompt_bundle(const std::string & encoder_gguf,
                                               const std::string & flow_matching_gguf,
                                               const std::string & flow_extra_gguf,
                                               const std::string & device,
                                               int                 threads,
                                               const std::string & prompt_bundle_dir,
                                               int                 n_timesteps,
                                               float               temperature) {
    // 初始化会话方式1：读取prompt_bundle并执行setup_cache，用于后续feed_*流式推理。
    reset();
    if (!t2m.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device, threads)) {
        return false;
    }

    Token2Mel::PromptBundle pb;
    if (!Token2Mel::load_prompt_bundle_dir(prompt_bundle_dir, pb)) {
        return false;
    }

    if (!t2m.start_stream_with_prompt(pb, n_timesteps, temperature)) {
        return false;
    }

    return true;
}

bool Token2MelSession::init_from_prompt_cache_gguf(const std::string & encoder_gguf,
                                                   const std::string & flow_matching_gguf,
                                                   const std::string & flow_extra_gguf,
                                                   const std::string & device,
                                                   int                 threads,
                                                   const std::string & prompt_cache_gguf_path,
                                                   int                 n_timesteps,
                                                   float               temperature) {
    // 初始化会话方式2（从方式1或方式2选自其中一个即可，推荐方式2直接加载gguf）：从prompt_cache.gguf恢复缓存并开始流式推理，跳过prompt_bundle与setup_cache计算。
    reset();
    if (!t2m.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device, threads)) {
        return false;
    }
    if (!t2m.start_stream_with_prompt_cache_gguf(prompt_cache_gguf_path, n_timesteps, temperature)) {
        return false;
    }
    return true;
}

bool Token2MelSession::feed_tokens(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & mel_bct_out) {
    // 流式接口（如果难以确定输入）：追加tokens并按25外加prelook-token窗口推理，输出mel为BCT(f32)且累积多段。
    mel_bct_out.clear();
    if (tokens && n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    while ((int64_t) pending_.size() >= Token2Mel::kDt) {
        std::vector<int32_t> window(pending_.begin(), pending_.begin() + Token2Mel::kDt);
        std::vector<float>   mel_call;
        if (!t2m.push_tokens(window, false, mel_call)) {
            return false;
        }
        Token2Mel::append_bct_along_time(mel_call, 1, Token2Mel::kMelChannels, mel_bct_out);

        pending_.erase(pending_.begin(), pending_.begin() + Token2Mel::kChunkMain);
    }

    if (is_final) {
        if (!pending_.empty()) {
            std::vector<float> mel_call;
            if (!t2m.push_tokens(pending_.data(), (int64_t) pending_.size(), true, mel_call)) {
                return false;
            }
            Token2Mel::append_bct_along_time(mel_call, 1, Token2Mel::kMelChannels, mel_bct_out);
            pending_.clear();
        } else {
        }
    }

    return true;
}

bool Token2MelSession::feed_window(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & mel_bct_out) {
    // 窗口接口（预期是外部输入和内部消费逻辑一致，外面传几个，内部使用几个）：外部提供<=25 tokens + prelook，每次调用只推理一次并返回该次mel（已完成读入python前转置）(BCT,f32)
    mel_bct_out.clear();

    return t2m.push_tokens(tokens, n_tokens, is_final, mel_bct_out);
}

void Token2MelSession::reset() {
    pending_.clear();
    t2m.reset_stream();
}

namespace token2wav_utils {

void append_bt_along_time_b1(const std::vector<float> & src_bt, std::vector<float> & dst_bt_inout) {
    if (src_bt.empty()) {
        return;
    }
    const size_t dst_n = dst_bt_inout.size();
    dst_bt_inout.resize(dst_n + src_bt.size());
    std::memcpy(dst_bt_inout.data() + dst_n, src_bt.data(), src_bt.size() * sizeof(float));
}

void crop_bct_tail_b1(const std::vector<float> & in_bct,
                      int64_t                    C,
                      int64_t                    T,
                      int64_t                    keep_T,
                      std::vector<float> &       out_bct) {
    out_bct.clear();
    if (C <= 0 || T <= 0 || keep_T <= 0) {
        return;
    }
    keep_T = std::min<int64_t>(keep_T, T);
    if ((int64_t) in_bct.size() != C * T) {
        return;
    }
    out_bct.resize((size_t) C * (size_t) keep_T);
    for (int64_t c = 0; c < C; ++c) {
        const float * src = in_bct.data() + (size_t) c * (size_t) T + (size_t) (T - keep_T);
        float *       dst = out_bct.data() + (size_t) c * (size_t) keep_T;
        std::memcpy(dst, src, (size_t) keep_T * sizeof(float));
    }
}

void crop_t_tail_b1(const std::vector<float> & in_bt, int64_t keep_T, std::vector<float> & out_bt) {
    out_bt.clear();
    if (keep_T <= 0 || in_bt.empty()) {
        return;
    }
    const int64_t T = (int64_t) in_bt.size();
    keep_T          = std::min<int64_t>(keep_T, T);
    out_bt.resize((size_t) keep_T);
    const float * src = in_bt.data() + (size_t) (T - keep_T);
    std::memcpy(out_bt.data(), src, (size_t) keep_T * sizeof(float));
}

void ensure_hann_crossfade_window(int64_t fade_len, std::vector<float> & window_out) {
    window_out.clear();
    if (fade_len <= 0) {
        return;
    }
    window_out.resize((size_t) fade_len);
    if (fade_len == 1) {
        window_out[0] = 0.5f;
        return;
    }
    const double pi    = std::acos(-1.0);
    const double denom = (double) (fade_len - 1);
    for (int64_t i = 0; i < fade_len; ++i) {
        window_out[(size_t) i] = (float) (0.5 * (1.0 - std::cos(pi * (double) i / denom)));
    }
    window_out[0]                       = 0.0f;
    window_out[(size_t) (fade_len - 1)] = 1.0f;
}

void ensure_hamming_window_2n(int64_t n, std::vector<float> & window_out) {
    // Centered exact-zero-edge 20 ms Hann crossfade weights [w_in(0..n-1), w_out(0..n-1)]
    // with w_in + w_out === 1.0 (eliminates both the 160 ms comb-filter zone and the
    // 0.08 Hamming endpoint amplitude step).
    window_out.clear();
    if (n <= 0) {
        return;
    }
    const int64_t fade_len = std::min<int64_t>(n, Token2Wav::kCrossfadeLen);
    const int64_t start    = (n - fade_len) / 2;
    const int64_t end      = start + fade_len;
    std::vector<float> ramp;
    ensure_hann_crossfade_window(fade_len, ramp);

    window_out.resize((size_t) (2 * n));
    for (int64_t i = 0; i < n; ++i) {
        float w_in;
        if (i < start) {
            w_in = 0.0f;
        } else if (i < end) {
            w_in = ramp[(size_t) (i - start)];
        } else {
            w_in = 1.0f;
        }
        window_out[(size_t) i]       = w_in;
        window_out[(size_t) (i + n)] = 1.0f - w_in;
    }
}

int64_t wsola_fade_in_out_b1(std::vector<float> &       wave_inout,
                             const std::vector<float> & prev_tail,
                             const std::vector<float> & fade_window,
                             std::vector<float> &       scratch_buf,
                             int64_t                    overlap_n,
                             int64_t                    max_lag) {
    if (overlap_n <= 0) {
        return 0;
    }
    const int64_t M = (int64_t) wave_inout.size();
    if ((int64_t) prev_tail.size() < overlap_n || M < overlap_n) {
        return 0;
    }
    const int64_t L = fade_window.empty()
        ? std::min<int64_t>(overlap_n, Token2Wav::kCrossfadeLen)
        : std::min<int64_t>(overlap_n, (int64_t) fade_window.size());
    if (L <= 0) {
        return 0;
    }
    const int64_t start_prev  = (overlap_n - L) / 2;
    const int64_t lag_cap     = std::max<int64_t>(0, max_lag);
    const int64_t max_neg_lag = std::min<int64_t>(lag_cap, start_prev);
    const int64_t max_pos_lag = std::max<int64_t>(
        0, std::min<int64_t>({lag_cap, overlap_n - (start_prev + L), M - overlap_n}));

    const float * a = prev_tail.data() + start_prev;
    const float * b = wave_inout.data();

    auto compute_ncc = [&](int64_t lag, int64_t stride) -> float {
        const float * cand = b + (start_prev + lag);
        double dot = 0.0;
        double ea  = 0.0;
        double eb  = 0.0;
        for (int64_t i = 0; i < L; i += stride) {
            const double av = a[i];
            const double bv = cand[i];
            dot += av * bv;
            ea  += av * av;
            eb  += bv * bv;
        }
        if (ea <= 1e-8 || eb <= 1e-8) {
            return 0.0f;
        }
        const double denom = std::sqrt(ea * eb);
        return denom > 0.0 ? (float) (dot / denom) : 0.0f;
    };

    int64_t best_lag = 0;
    if (max_neg_lag > 0 || max_pos_lag > 0) {
        const float inv_lag_cap = lag_cap > 0 ? 1.0f / (float) lag_cap : 0.0f;
        // Mild proximity bias (<=1% across +-6 ms) prefers the closest pitch period on ties.
        const auto lag_score = [&](float ncc, int64_t lag) -> float {
            return ncc - 0.01f * (float) std::llabs(lag) * inv_lag_cap;
        };

        // Stage 1: coarse search (lag step 2, sample stride 2).
        int64_t coarse_lag   = 0;
        float   coarse_score = lag_score(compute_ncc(0, 2), 0);
        for (int64_t lag = -max_neg_lag; lag <= max_pos_lag; lag += 2) {
            const float score = lag_score(compute_ncc(lag, 2), lag);
            if (score > coarse_score) {
                coarse_score = score;
                coarse_lag   = lag;
            }
        }
        // Stage 2: fine search (+-2 around coarse optimum, full sample resolution).
        const float ncc_at_0 = compute_ncc(0, 1);
        float       best_ncc = ncc_at_0;
        float       best_score = lag_score(ncc_at_0, 0);
        const int64_t fine_lo = std::max<int64_t>(-max_neg_lag, coarse_lag - 2);
        const int64_t fine_hi = std::min<int64_t>(max_pos_lag, coarse_lag + 2);
        for (int64_t lag = fine_lo; lag <= fine_hi; ++lag) {
            const float ncc   = (lag == 0) ? ncc_at_0 : compute_ncc(lag, 1);
            const float score = lag_score(ncc, lag);
            if (score > best_score) {
                best_score = score;
                best_ncc   = ncc;
                best_lag   = lag;
            }
        }
        // Keep lag=0 on unvoiced/silence or when already aligned.
        if (best_ncc <= 0.25f || best_ncc <= ncc_at_0 + 1e-4f) {
            best_lag = 0;
        }
    }

    const int64_t start_cur = start_prev + best_lag;
    const int64_t M_out     = M - best_lag;
    const bool    use_local_ramp = (int64_t) fade_window.size() != L;
    std::vector<float> local_ramp;
    const float * w_ptr = fade_window.data();
    if (use_local_ramp) {
        ensure_hann_crossfade_window(L, local_ramp);
        w_ptr = local_ramp.data();
    }

    scratch_buf.resize((size_t) M_out);
    if (start_prev > 0) {
        std::memcpy(scratch_buf.data(), prev_tail.data(), (size_t) start_prev * sizeof(float));
    }
    for (int64_t i = 0; i < L; ++i) {
        const float w = w_ptr[(size_t) i];
        scratch_buf[(size_t) (start_prev + i)] =
            prev_tail[(size_t) (start_prev + i)] * (1.0f - w) + wave_inout[(size_t) (start_cur + i)] * w;
    }
    const int64_t tail_src = start_cur + L;
    const int64_t tail_len = M - tail_src;
    if (tail_len > 0) {
        std::memcpy(scratch_buf.data() + (size_t) (start_prev + L),
                    wave_inout.data() + (size_t) tail_src,
                    (size_t) tail_len * sizeof(float));
    }
    wave_inout.swap(scratch_buf);
    return best_lag;
}

void fade_in_out_b1(std::vector<float> &       wave_inout,
                    const std::vector<float> & prev_tail,
                    const std::vector<float> & window_2n,
                    int64_t                    n) {
    if (n <= 0) {
        return;
    }
    if ((int64_t) prev_tail.size() < n || (int64_t) wave_inout.size() < n || (int64_t) window_2n.size() < 2 * n) {
        return;
    }
    std::vector<float> ramp;
    std::vector<float> scratch;
    ensure_hann_crossfade_window(std::min<int64_t>(n, Token2Wav::kCrossfadeLen), ramp);
    wsola_fade_in_out_b1(wave_inout, prev_tail, ramp, scratch, n, Token2Wav::kWsolaMaxLag);
}

void apply_dc_blocker_and_soft_clip_b1(std::vector<float> & wave_inout,
                                       float &              dc_x_prev,
                                       float &              dc_y_prev) {
    constexpr float kDcAlpha   = 0.995f;
    constexpr float kKnee      = 0.92f;
    constexpr float kHeadroom  = 0.0799f;  // C1 continuous at +-0.92, strictly bounded in (-1.0, 1.0)
    constexpr float kInvHead   = 1.0f / kHeadroom;

    float xp = std::isfinite(dc_x_prev) ? dc_x_prev : 0.0f;
    float yp = std::isfinite(dc_y_prev) ? dc_y_prev : 0.0f;
    for (float & sample : wave_inout) {
        const float x = std::isfinite(sample) ? sample : 0.0f;
        const float y = x - xp + kDcAlpha * yp;
        xp = x;
        yp = y;
        const float ay = std::fabs(y);
        if (ay <= kKnee) {
            sample = y;
        } else {
            const float clipped = kKnee + kHeadroom * std::tanh((ay - kKnee) * kInvHead);
            sample = std::copysign(clipped, y);
        }
    }
    dc_x_prev = xp;
    dc_y_prev = yp;
}

void apply_edge_fade_b1(std::vector<float> & wave_inout,
                        bool                 fade_in,
                        bool                 fade_out,
                        int64_t              fade_samples) {
    const int64_t n = (int64_t) wave_inout.size();
    if (n <= 0 || fade_samples <= 0 || (!fade_in && !fade_out)) {
        return;
    }
    const int64_t len   = std::min<int64_t>(n, fade_samples);
    const double  pi    = std::acos(-1.0);
    const double  denom = (len > 1) ? (double) (len - 1) : 1.0;

    if (fade_in) {
        for (int64_t i = 0; i < len; ++i) {
            const float g = (len > 1) ? (float) (0.5 * (1.0 - std::cos(pi * (double) i / denom))) : 0.0f;
            wave_inout[(size_t) i] *= g;
        }
        wave_inout[0] = 0.0f;
    }
    if (fade_out) {
        const int64_t base = n - len;
        for (int64_t i = 0; i < len; ++i) {
            const float g = (len > 1) ? (float) (0.5 * (1.0 + std::cos(pi * (double) i / denom))) : 0.0f;
            wave_inout[(size_t) (base + i)] *= g;
        }
        wave_inout[(size_t) (n - 1)] = 0.0f;
    }
}

}  // namespace token2wav_utils

namespace {

bool omni_t2w_default_auto_vulkan_vocoder() {
#if defined(__ANDROID__)
    return true;
#else
    return false;
#endif
}

bool omni_t2w_device_may_use_vulkan(const std::string & device) {
    const std::string d = omni_t2w_to_lower(device);
    return d.empty() || d == "gpu" || d == "auto" || d.rfind("vulkan", 0) == 0 || d == "vk" || d.rfind("vk:", 0) == 0;
}

bool omni_t2w_validate_vocoder_gguf_header(const std::string & gguf_path) {
    if (gguf_path.empty()) {
        return false;
    }
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    const bool ok = ctx_gguf != nullptr && meta != nullptr && gguf_get_n_tensors(ctx_gguf) > 0 &&
                    ggml_get_tensor(meta, "f0_predictor.condnet.0.weight") != nullptr &&
                    ggml_get_tensor(meta, "conv_pre.weight") != nullptr &&
                    ggml_get_tensor(meta, "ups.0.weight") != nullptr &&
                    ggml_get_tensor(meta, "conv_post.weight") != nullptr;
    if (ctx_gguf) {
        gguf_free(ctx_gguf);
    }
    if (meta) {
        ggml_free(meta);
    }
    return ok;
}

}  // namespace

Token2Wav::Token2Wav() : voc_model_(std::make_unique<omni::vocoder::voc_hg2_model>()) {}

bool Token2Wav::vocoder_uses_vulkan() const {
    return voc_model_ && voc_model_->uses_vulkan();
}

bool Token2Wav::did_vocoder_slow_gpu_fallback() const {
    return voc_slow_gpu_fallback_done_ || (voc_model_ && voc_model_->did_warmup_slow_gpu_fallback());
}

std::string Token2Wav::resolve_vocoder_device(const std::string & requested_device,
                                              bool                t2m_uses_vulkan,
                                              const char *        env_override,
                                              bool                default_auto_vulkan) {
    if (env_override && env_override[0] != '\0') {
        return std::string(env_override);
    }
    if (!requested_device.empty() && omni_t2w_to_lower(requested_device) != "cpu") {
        return requested_device;
    }
    if (t2m_uses_vulkan && default_auto_vulkan) {
        return "Vulkan0";
    }
    return "cpu";
}

void Token2Wav::set_num_threads(int n_threads) {
    const int eff = n_threads > 0 ? n_threads : omni_t2w_default_threads();
    voc_loaded_threads_ = eff;
    t2m_.set_num_threads(eff);
    if (voc_model_) {
        voc_model_->voc_hg2_model_set_num_threads(eff);
    }
}

bool Token2Wav::prepare_token2mel_from_cache(const std::string & encoder_gguf,
                                            const std::string & flow_matching_gguf,
                                            const std::string & flow_extra_gguf,
                                            const std::string & prompt_cache_gguf,
                                            const std::string & device) {
    token2mel_prepared_ = t2m_.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf,
                                          device, omni_t2w_default_threads()) &&
                          t2m_.start_stream_with_prompt_cache_gguf(prompt_cache_gguf, 0, 1.0f);
    return token2mel_prepared_;
}

bool Token2Wav::prepare_vocoder(const std::string & vocoder_gguf, const std::string & device, int first_window,
                                const duplex_cpu::stage & vocoder_budget) {
    if (!voc_model_) {
        voc_model_ = std::make_unique<omni::vocoder::voc_hg2_model>();
    }
    pending_vocoder_                 = {};
    voc_steady_chunk_count_          = 0;
    voc_slow_gpu_streak_             = 0;
    voc_slow_gpu_fallback_attempted_ = false;
    voc_slow_gpu_fallback_done_      = false;
    const int first_mel_frames       = (first_window - Token2Mel::kPreLookahead) * Token2Mel::kMelFramesPerToken;
    vocoder_gguf_path_               = vocoder_gguf;
    vocoder_first_mel_frames_        = first_mel_frames;
    vocoder_cpu_budget_              = vocoder_budget;
    voc_loaded_threads_              = omni_t2w_default_threads();

    // When split-init may place the vocoder on Vulkan, defer Vulkan device init/warmup to
    // finish_prepared_stream() (post-join) so the CPU/TTS lane never races with the Vulkan
    // Token2Mel lane while still failing fast on missing or incomplete GGUF files.
    const std::string candidate_dev = resolve_vocoder_device(
        device, /*t2m_uses_vulkan=*/true, std::getenv("OMNI_VOC_DEVICE"), omni_t2w_default_auto_vulkan_vocoder());
    if (omni_t2w_device_may_use_vulkan(candidate_dev)) {
        if (!omni_t2w_validate_vocoder_gguf_header(vocoder_gguf)) {
            voc_model_->voc_hg2_model_free();
            vocoder_prepared_ = false;
            return false;
        }
        pending_vocoder_.deferred         = true;
        pending_vocoder_.gguf_path        = vocoder_gguf;
        pending_vocoder_.requested_device = device;
        pending_vocoder_.first_mel_frames = first_mel_frames;
        pending_vocoder_.cpu_budget       = vocoder_budget;
        vocoder_prepared_                 = true;
        return true;
    }

    vocoder_prepared_ = voc_model_->voc_hg2_model_init_from_gguf(
        vocoder_gguf, candidate_dev, voc_loaded_threads_, first_mel_frames, vocoder_budget);
    return vocoder_prepared_;
}

bool Token2Wav::finish_prepared_stream() {
    if (!token2mel_prepared_ || !vocoder_prepared_ || !voc_model_) {
        return false;
    }
    if (pending_vocoder_.deferred) {
        const auto pending = pending_vocoder_;
        pending_vocoder_   = {};
        const std::string eff_dev = resolve_vocoder_device(
            pending.requested_device, t2m_.uses_vulkan(), std::getenv("OMNI_VOC_DEVICE"),
            omni_t2w_default_auto_vulkan_vocoder());
        bool ok = voc_model_->voc_hg2_model_init_from_gguf(
            pending.gguf_path, eff_dev, voc_loaded_threads_, pending.first_mel_frames, pending.cpu_budget);
        if (!ok && omni_t2w_to_lower(eff_dev) != "cpu") {
            LOG_ERROR("Token2Wav.finish_prepared_stream: vocoder init(%s) failed, falling back to cpu\n",
                      eff_dev.c_str());
            ok = voc_model_->voc_hg2_model_init_from_gguf(
                pending.gguf_path, "cpu", voc_loaded_threads_, pending.first_mel_frames, pending.cpu_budget);
        }
        if (!ok) {
            vocoder_prepared_ = false;
            models_loaded_    = false;
            return false;
        }
    }
    token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);
    token2wav_utils::ensure_hann_crossfade_window((int64_t) kCrossfadeLen, voc_fade_window_);
    dc_x_prev_ = 0.0f;
    dc_y_prev_ = 0.0f;
    voc_runner_.model = voc_model_.get();
    models_loaded_    = true;
    return true;
}

bool Token2Wav::load_models(const std::string & encoder_gguf,
                            const std::string & flow_matching_gguf,
                            const std::string & flow_extra_gguf,
                            const std::string & vocoder_gguf,
                            const std::string & device_token2mel,
                            const std::string & device_vocoder,
                            const std::string & coreml_model_path,
                            const duplex_cpu::stage & vocoder_budget) {
    if (!voc_model_) {
        voc_model_ = std::make_unique<omni::vocoder::voc_hg2_model>();
    }
    models_loaded_                   = false;
    token2mel_prepared_              = false;
    vocoder_prepared_                = false;
    pending_vocoder_                 = {};
    stream_call_id_                  = 0;
    voc_steady_chunk_count_          = 0;
    voc_slow_gpu_streak_             = 0;
    voc_slow_gpu_fallback_attempted_ = false;
    voc_slow_gpu_fallback_done_      = false;
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    voc_speech_window_.clear();
    voc_fade_window_.clear();
    dc_x_prev_ = 0.0f;
    dc_y_prev_ = 0.0f;

    const int n_threads = omni_t2w_default_threads();
    voc_loaded_threads_ = n_threads;
    if (!t2m_.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device_token2mel, n_threads,
                         coreml_model_path)) {
        LOG_ERROR( "Token2Wav.load_models: Token2Mel.load_model failed\n");
        models_loaded_ = false;
        return false;
    }

    const int first_mel_frames = (first_chunk_tokens() - Token2Mel::kPreLookahead) * Token2Mel::kMelFramesPerToken;
    vocoder_gguf_path_         = vocoder_gguf;
    vocoder_first_mel_frames_  = first_mel_frames;
    vocoder_cpu_budget_        = vocoder_budget;

    const std::string eff_voc_dev = resolve_vocoder_device(
        device_vocoder, t2m_.uses_vulkan(), std::getenv("OMNI_VOC_DEVICE"), omni_t2w_default_auto_vulkan_vocoder());
    bool voc_ok = voc_model_->voc_hg2_model_init_from_gguf(
        vocoder_gguf, eff_voc_dev, n_threads, first_mel_frames, vocoder_budget);
    if (!voc_ok && omni_t2w_to_lower(eff_voc_dev) != "cpu") {
        LOG_ERROR("Token2Wav.load_models: voc_hg2_model_init_from_gguf(%s) failed, fallback to cpu\n",
                  eff_voc_dev.c_str());
        voc_ok = voc_model_->voc_hg2_model_init_from_gguf(
            vocoder_gguf, "cpu", n_threads, first_mel_frames, vocoder_budget);
    }
    if (!voc_ok) {
        LOG_ERROR( "Token2Wav.load_models: voc_hg2_model_init_from_gguf failed\n");
        models_loaded_ = false;
        return false;
    }

    vocoder_prepared_ = true;
    voc_runner_.model = voc_model_.get();
    models_loaded_    = true;
    return true;
}

bool Token2Wav::try_fallback_slow_gpu_vocoder_to_cpu_(std::unique_lock<std::mutex> * vulkan_lock) {
    if (voc_slow_gpu_fallback_attempted_ || !voc_model_ || !voc_model_->uses_vulkan()) {
        return false;
    }
    if (vocoder_gguf_path_.empty()) {
        voc_slow_gpu_fallback_attempted_ = true;
        return false;
    }
    auto         cpu_model = std::make_unique<omni::vocoder::voc_hg2_model>();
    const double slow_ms   = voc_model_->last_compute_ms();
    const bool   switched  = Token2Mel::transition_vulkan_to_cpu_locked(
        vulkan_lock,
        [&]() -> bool {
            return cpu_model->voc_hg2_model_init_from_gguf(
                vocoder_gguf_path_, "cpu", voc_loaded_threads_, vocoder_first_mel_frames_, vocoder_cpu_budget_);
        },
        [&]() {
            auto old_model               = std::move(voc_model_);
            voc_model_                   = std::move(cpu_model);
            voc_runner_.model            = voc_model_.get();
            voc_slow_gpu_fallback_done_  = true;
            old_model.reset();
        });
    voc_slow_gpu_fallback_attempted_ = true;
    if (!switched) {
        LOG_ERROR("Token2Wav: slow-GPU vocoder CPU fallback failed; keeping Vulkan vocoder intact\n");
        return false;
    }
    std::fprintf(stderr,
                 "[Token2Wav] slow Vulkan GPU vocoder detected (%.1f ms/chunk); switched live stream to CPU (%d threads)\n",
                 slow_ms, voc_model_->num_threads);
    return true;
}

bool Token2Wav::start_stream_with_prompt_cache_gguf(const std::string & prompt_cache_gguf_path,
                                                    int                 n_timesteps,
                                                    float               temperature) {
    stream_call_id_ = 0;
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    dc_x_prev_ = 0.0f;
    dc_y_prev_ = 0.0f;
    token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);
    token2wav_utils::ensure_hann_crossfade_window((int64_t) kCrossfadeLen, voc_fade_window_);

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt_cache_gguf: models not loaded\n");
        return false;
    }

    if (!t2m_.start_stream_with_prompt_cache_gguf(prompt_cache_gguf_path, n_timesteps, temperature)) {
        LOG_ERROR(
            "Token2Wav.start_stream_with_prompt_cache_gguf: Token2Mel.start_stream_with_prompt_cache_gguf failed\n");
        return false;
    }
    return true;
}

bool Token2Wav::start_stream_with_prompt(const Token2Mel::PromptBundle & prompt, int n_timesteps, float temperature) {
    stream_call_id_ = 0;
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    dc_x_prev_ = 0.0f;
    dc_y_prev_ = 0.0f;
    token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);
    token2wav_utils::ensure_hann_crossfade_window((int64_t) kCrossfadeLen, voc_fade_window_);

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt: models not loaded\n");
        return false;
    }

    if (!t2m_.start_stream_with_prompt(prompt, n_timesteps, temperature)) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt: Token2Mel.start_stream_with_prompt failed\n");
        return false;
    }
    return true;
}

void Token2Wav::sync_vulkan_lock_for_stage(std::unique_lock<std::mutex> * vulkan_lock,
                                           bool                           had_vulkan_lock,
                                           bool                           stage_uses_vulkan) {
    if (!vulkan_lock) {
        return;
    }
    if (!stage_uses_vulkan) {
        if (vulkan_lock->owns_lock()) {
            vulkan_lock->unlock();
        }
    } else if (had_vulkan_lock && !vulkan_lock->owns_lock()) {
        vulkan_lock->lock();
    }
}

bool Token2Wav::push_tokens_window(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & wave_bt_out,
                                   int64_t &            out_T_audio,
                                   std::unique_lock<std::mutex> * vulkan_lock) {
    wave_bt_out.clear();
    out_T_audio = 0;

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.push_tokens_window: models not loaded\n");
        return false;
    }

    if (n_tokens < 0 || n_tokens > Token2Mel::kDt) {
        LOG_ERROR( "Token2Wav.push_tokens_window: expected 0 <= n_tokens <= %d, got %lld\n",
                     (int) Token2Mel::kDt, (long long) n_tokens);
        return false;
    }

    using clock      = std::chrono::steady_clock;
    const auto t_total0 = clock::now();
    const int64_t cid      = stream_call_id_++;
    const bool    is_first = (cid == 0);

    const bool had_vulkan_lock = vulkan_lock && vulkan_lock->owns_lock();

    // When Token2Mel does not execute on Vulkan (e.g. CPU or slow-GPU fallback), release vulkan_mtx
    // immediately so Vulkan APM does not stall behind CPU Token2Mel.
    sync_vulkan_lock_for_stage(vulkan_lock, had_vulkan_lock, t2m_.uses_vulkan());

    const auto t_t2m0 = clock::now();
    if (!t2m_.push_tokens(tokens, n_tokens, is_final, mel_bct_buf_, vulkan_lock)) {
        LOG_ERROR("Token2Wav.push_tokens_window: Token2Mel.push_tokens failed\n");
        return false;
    }
    // The CPU (or non-Vulkan) vocoder operates on completed host mel data.
    // Keep Vulkan serialized only when the vocoder itself runs on Vulkan and
    // the caller originally entered holding vulkan_lock. When both Token2Mel
    // and Vocoder use Vulkan, yield briefly at the stage boundary so waiting
    // Vulkan APM frames can interleave before CausalHiFT starts.
    const bool voc_vk = vocoder_uses_vulkan();
    if (voc_vk && vulkan_lock && vulkan_lock->owns_lock() && t2m_.uses_vulkan()) {
        const int yield_us = Token2Mel::resolve_step_yield_us(
            std::getenv("OMNI_T2W_STEP_YIELD"), std::getenv("OMNI_T2W_STEP_YIELD_US"));
        if (yield_us >= 0) {
            vulkan_lock->unlock();
            if (yield_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(yield_us));
            } else {
                std::this_thread::yield();
            }
            vulkan_lock->lock();
        }
    } else {
        sync_vulkan_lock_for_stage(vulkan_lock, had_vulkan_lock, voc_vk);
    }
    const auto   t_t2m1 = clock::now();
    const double t2m_ms = std::chrono::duration<double, std::milli>(t_t2m1 - t_t2m0).count();

    if (mel_bct_buf_.empty()) {
        const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - t_total0).count();
        omni::flow::profile::record_ms("token2mel", t2m_ms, is_first);
        omni::flow::profile::record_ms("vocoder", 0.0, is_first);
        omni::flow::profile::record_ms("total", total_ms, is_first);
        if (omni::flow::profile::verbose()) {
            std::fprintf(stderr,
                         "[timing] call=%lld%s tokens=%lld final=%d token2mel=%.3fms vocoder=%.3fms total=%.3fms\n",
                         (long long) cid, is_first ? "(first)" : "", (long long) n_tokens, (int) is_final, t2m_ms,
                         0.0, total_ms);
        }
        return true;
    }
    if (mel_bct_buf_.size() % (size_t) Token2Mel::kMelChannels != 0) {
        LOG_ERROR( "Token2Wav.push_tokens_window: invalid mel size (not divisible by 80)\n");
        return false;
    }

    const int64_t C      = Token2Mel::kMelChannels;
    const int64_t T_prev = voc_mel_cache_bct_.empty() ? 0 : (int64_t) voc_mel_cache_bct_.size() / C;
    const int64_t T_new  = (int64_t) mel_bct_buf_.size() / C;
    const int64_t T_mel  = T_prev + T_new;
    mel_in_bct_buf_.resize((size_t) C * (size_t) T_mel);
    for (int64_t c = 0; c < C; ++c) {
        float * dst = mel_in_bct_buf_.data() + (size_t) c * (size_t) T_mel;
        if (T_prev > 0) {
            std::memcpy(dst, voc_mel_cache_bct_.data() + (size_t) c * (size_t) T_prev, (size_t) T_prev * sizeof(float));
        }
        std::memcpy(dst + (size_t) T_prev, mel_bct_buf_.data() + (size_t) c * (size_t) T_new,
                    (size_t) T_new * sizeof(float));
    }

    int64_t    out_T_source = 0;
    const auto t_voc0       = clock::now();
    if (!voc_runner_.voc_hg2_runner_eval_stream(mel_in_bct_buf_, T_mel, voc_cache_source_bt1_, voc_Tc_, wave_bt_out,
                                                out_T_audio, voc_next_source_cache_buf_, out_T_source, kSourceCacheLen)) {
        LOG_ERROR( "Token2Wav.push_tokens_window: voc_hg2_runner_eval_stream failed\n");
        return false;
    }
    const auto t_voc1 = clock::now();

    if (!voc_speech_cache_bt_.empty()) {
        token2wav_utils::wsola_fade_in_out_b1(
            wave_bt_out, voc_speech_cache_bt_, voc_fade_window_, voc_splice_buf_,
            (int64_t) kSourceCacheLen, (int64_t) kWsolaMaxLag);
    }

    {
        token2wav_utils::crop_bct_tail_b1(mel_in_bct_buf_, C, T_mel, (int64_t) kMelCacheLen, voc_next_mel_cache_buf_);
        voc_mel_cache_bct_.swap(voc_next_mel_cache_buf_);
    }

    voc_cache_source_bt1_.swap(voc_next_source_cache_buf_);
    voc_Tc_ = out_T_source;

    {
        token2wav_utils::crop_t_tail_b1(wave_bt_out, (int64_t) kSourceCacheLen, voc_next_speech_cache_buf_);
        voc_speech_cache_bt_.swap(voc_next_speech_cache_buf_);
    }

    out_T_audio = emitted_samples(static_cast<int64_t>(wave_bt_out.size()), is_final);
    wave_bt_out.resize(static_cast<size_t>(out_T_audio));

    if (!wave_bt_out.empty()) {
        token2wav_utils::apply_dc_blocker_and_soft_clip_b1(wave_bt_out, dc_x_prev_, dc_y_prev_);
        token2wav_utils::apply_edge_fade_b1(wave_bt_out, is_first, is_final, (int64_t) kEdgeFadeLen);
    }

    if (!is_final && vocoder_uses_vulkan() && !voc_slow_gpu_fallback_attempted_) {
        const int64_t chunk_idx = voc_steady_chunk_count_++;
        if (chunk_idx >= 1) {
            const double chunk_audio_ms =
                1000.0 * static_cast<double>(out_T_audio) / static_cast<double>(Token2Wav::kSampleRate);
            const double threshold_ms = omni::vocoder::voc_hg2_resolve_slow_gpu_fallback_ms(
                std::getenv("OMNI_VOC_SLOW_GPU_FALLBACK_MS"), chunk_audio_ms, voc_model_->weights_are_f16());
            if (threshold_ms > 0.0 && voc_model_->last_compute_ms() > threshold_ms) {
                ++voc_slow_gpu_streak_;
                if (voc_slow_gpu_streak_ >= 2) {
                    try_fallback_slow_gpu_vocoder_to_cpu_(vulkan_lock);
                }
            } else {
                voc_slow_gpu_streak_ = 0;
            }
        }
    }

    const double voc_ms   = std::chrono::duration<double, std::milli>(t_voc1 - t_voc0).count();
    const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - t_total0).count();

    omni::flow::profile::record_ms("token2mel", t2m_ms, is_first);
    omni::flow::profile::record_ms("vocoder", voc_ms, is_first);
    omni::flow::profile::record_ms("total", total_ms, is_first);
    omni::flow::profile::record_audio_samples((int64_t) out_T_audio, (int32_t) Token2Wav::kSampleRate);

    if (omni::flow::profile::verbose()) {
        std::fprintf(
            stderr,
            "[timing] call=%lld%s tokens=%lld final=%d token2mel=%.3fms vocoder=%.3fms total=%.3fms audio=%lld\n",
            (long long) cid, is_first ? "(first)" : "", (long long) n_tokens, (int) is_final, t2m_ms, voc_ms, total_ms,
            (long long) out_T_audio);
    }

    return true;
}

bool Token2Wav::reset_stream() {
    stream_call_id_         = 0;
    voc_steady_chunk_count_ = 0;
    voc_slow_gpu_streak_    = 0;
    const bool restored     = t2m_.reset_stream();
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    dc_x_prev_ = 0.0f;
    dc_y_prev_ = 0.0f;
    if (models_loaded_) {
        token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);
        token2wav_utils::ensure_hann_crossfade_window((int64_t) kCrossfadeLen, voc_fade_window_);
    } else {
        voc_speech_window_.clear();
        voc_fade_window_.clear();
    }
    return restored;
}

}  // namespace flow
}  // namespace omni
