#define OMNI_LOGGER_STATE audition_g_logger_state
#include "omni-impl.h"
#include "audition.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <thread>
#include <set>
#include <unordered_set>
#include <vector>
#include <sstream>
#include <cinttypes>
#include <limits>
#include <array>
#include <numeric>
#include <fstream>
#include <functional>

#define MINIAUDIO_IMPLEMENTATION
#ifndef OMNI_AUDIO_DEBUG
#   define MA_NO_ENCODING
#endif
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_API static
#include "miniaudio/miniaudio.h"

struct omni_logger_state audition_g_logger_state = {GGML_LOG_LEVEL_CONT, omni_log_callback_default, NULL};

enum ffn_op_type {
    FFN_GELU,
    FFN_GELU_ERF,
    FFN_SILU,
    FFN_GELU_QUICK,
};

enum norm_type {
    NORM_TYPE_NORMAL,
    NORM_TYPE_RMS,
};


//
// audition layers
//
struct audition_hparams {
    int32_t image_size;
    int32_t patch_size;
    int32_t n_embd;
    int32_t n_ff;
    int32_t projection_dim;
    int32_t n_head;
    int32_t n_layer;
    int32_t proj_scale_factor = 0; // idefics3

    float image_mean[3];
    float image_std[3];

    // for models using dynamic image size, we need to have a smaller image size to warmup
    // otherwise, user will get OOM everytime they load the model
    int32_t warmup_image_size = 0;
    int32_t warmup_audio_size = 3000;

    ffn_op_type ffn_op = FFN_GELU;

    float eps = 1e-6;
    float rope_theta = 0.0;

    int32_t attn_window_size = 0;
    int32_t n_wa_pattern = 0;
    int32_t spatial_merge_size = 0;

    // audio
    int32_t n_mel_bins = 0; // whisper preprocessor
    int32_t n_fft = 0; // whisper n_fft parameter
    int32_t n_ctx = 0; // whisper audio context length
    int32_t audio_pool_step = 5; // whisper audio average pooling kernel/stride
    int32_t proj_stack_factor = 0; // ultravox
};

struct audition_layer {
    // attention
    ggml_tensor * k_w = nullptr;
    ggml_tensor * k_b = nullptr;
    ggml_tensor * q_w = nullptr;
    ggml_tensor * q_b = nullptr;
    ggml_tensor * v_w = nullptr;
    ggml_tensor * v_b = nullptr;

    ggml_tensor * o_w = nullptr;
    ggml_tensor * o_b = nullptr;

    ggml_tensor * k_norm = nullptr;
    ggml_tensor * q_norm = nullptr;

    // layernorm 1
    ggml_tensor * ln_1_w = nullptr;
    ggml_tensor * ln_1_b = nullptr;

    ggml_tensor * ff_up_w = nullptr;
    ggml_tensor * ff_up_b = nullptr;
    ggml_tensor * ff_gate_w = nullptr;
    ggml_tensor * ff_gate_b = nullptr;
    ggml_tensor * ff_down_w = nullptr;
    ggml_tensor * ff_down_b = nullptr;

    // layernorm 2
    ggml_tensor * ln_2_w = nullptr;
    ggml_tensor * ln_2_b = nullptr;

    // layer scale (no bias)
    ggml_tensor * ls_1_w = nullptr;
    ggml_tensor * ls_2_w = nullptr;
};

struct whisper_layer {
    ggml_tensor * attn_ln_0_w = nullptr;
    ggml_tensor * attn_ln_0_b = nullptr;
    ggml_tensor * attn_ln_1_w = nullptr;
    ggml_tensor * attn_ln_1_b = nullptr;
    ggml_tensor * attn_q_w = nullptr;
    ggml_tensor * attn_q_b = nullptr;
    ggml_tensor * attn_k_w = nullptr;
    ggml_tensor * attn_v_w = nullptr;
    ggml_tensor * attn_v_b = nullptr;
    ggml_tensor * mlp_ln_w = nullptr;
    ggml_tensor * mlp_ln_b = nullptr;
    ggml_tensor * mlp_0_w = nullptr;
    ggml_tensor * mlp_0_b = nullptr;
    ggml_tensor * mlp_1_w = nullptr;
    ggml_tensor * mlp_1_b = nullptr;
};

// Mel projection sums groups of four F32 products into an F64 accumulator.
struct mel_filter_range {
    int begin;
    int end;
};

static std::vector<mel_filter_range> find_mel_filter_ranges(const float * weights, int n_mel, int n_fft) {
    std::vector<mel_filter_range> ranges;
    ranges.reserve(n_mel);
    for (int row = 0; row < n_mel; ++row, weights += n_fft) {
        int begin = 0;
        int end = n_fft;
        while (begin < end && weights[begin] == 0.0f) {
            ++begin;
        }
        while (end > begin && weights[end - 1] == 0.0f) {
            --end;
        }
        // Retain the original groups, including any zero weights at their edges.
        ranges.push_back({begin / 4 * 4, std::min((end + 3) / 4 * 4, n_fft)});
    }
    return ranges;
}

struct audition_model {
    omni_model_type model_type = MiniCPM_o;
    audition_hparams hparams;

    // whisper encoder
    ggml_tensor * whisper_e_pe = nullptr;
    ggml_tensor * whisper_e_conv_1_w = nullptr;
    ggml_tensor * whisper_e_conv_1_b = nullptr;
    ggml_tensor * whisper_e_conv_2_w = nullptr;
    ggml_tensor * whisper_e_conv_2_b = nullptr;
    ggml_tensor * whisper_e_ln_w = nullptr;
    ggml_tensor * whisper_e_ln_b = nullptr;
    
    // whisper layers
    std::vector<whisper_layer> whisper_layers;
    
    // audio projector
    ggml_tensor * whisper_proj_1_w = nullptr;
    ggml_tensor * whisper_proj_1_b = nullptr;
    ggml_tensor * whisper_proj_2_w = nullptr;
    ggml_tensor * whisper_proj_2_b = nullptr;
    
    // mel filters data (loaded from gguf file)
    whisper_preprocessor::whisper_filters mel_filters{};
    std::vector<mel_filter_range> mel_filter_ranges;


    // embeddings
    ggml_tensor * class_embedding = nullptr;
    ggml_tensor * patch_embeddings_0 = nullptr;
    ggml_tensor * patch_embeddings_1 = nullptr;  // second Conv2D kernel when we decouple Conv3D along temproal dimension (Qwen2VL)
    ggml_tensor * patch_bias = nullptr;
    ggml_tensor * position_embeddings = nullptr;

    ggml_tensor * pre_ln_w = nullptr;
    ggml_tensor * pre_ln_b = nullptr;

    std::vector<audition_layer> layers;

    ggml_tensor * post_ln_w;
    ggml_tensor * post_ln_b;

    ggml_tensor * projection; // TODO: rename it to fc (fully connected layer)
    ggml_tensor * mm_fc_w;
    ggml_tensor * mm_fc_b;
};

// Whisper KV cache for streaming audio processing
struct whisper_kv_cache {
    std::vector<ggml_tensor*> k_l;  // K cache for each layer [n_layer]
    std::vector<ggml_tensor*> v_l;  // V cache for each layer [n_layer]
    
    ggml_context* ctx = nullptr;     // ggml context for KV cache tensors
    ggml_backend_buffer_t buffer = nullptr;  // backend buffer for KV cache
    
    int n_layer = 0;           // number of layers
    int size = 0;              // fixed cache size (n_audio_ctx, e.g., 1500)
    int iter = 0;              // current iteration count for streaming
    int n_used = 0;            // exact number of cached tokens currently stored
};

static void reset_whisper_kv(whisper_kv_cache & kv_cache) {
    // Each layer writes the new rows before reading the exact live prefix.
    // Once the prefix is empty, stale rows are unreachable.
    kv_cache.iter = 0;
    kv_cache.n_used = 0;
}

// An exact graph per whole-second offset keeps the attention reduction geometry
// and positional/KV views identical to the uncached graph. All entries share
// one device workspace and are used serially by the encoder.
struct audition_graph_cache {
    ggml_context_ptr arena;
    ggml_backend_sched_ptr sched;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    int chunk_tokens = 0;
    int kv_offset = -1;
    bool is_audio = false;
};

static constexpr int streaming_mel_frames = 100;
static constexpr int streaming_chunk_tokens = streaming_mel_frames / 2;
// A full 1,500-token Whisper window at the duplex chunk size.
static constexpr size_t max_streaming_graphs = 1500 / streaming_chunk_tokens;

struct audition_ctx {
    audition_model model;

    gguf_context_ptr ctx_gguf;
    ggml_context_ptr ctx_data;

    std::vector<uint8_t> buf_compute_meta;
    ggml_context_ptr ctx_compute;

    std::vector<ggml_backend_t> backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_buffer_ptr buf;

    int max_nodes = 8192;
    ggml_backend_sched_ptr workspace;
    bool share_workspace = false;
    size_t graph_meta_size = 0;
    std::array<audition_graph_cache, max_streaming_graphs> streaming_graphs;
    audition_graph_cache graph_cache;
    
    // Whisper KV cache for streaming
    struct whisper_kv_cache whisper_kv_cache;
    bool whisper_streaming_mode = true;

    // Optional streaming mel log-norm state (MiniCPM-o 5.5 duplex parity)
    bool streaming_mel_fixed_floor_under_5s = false;
    size_t streaming_mel_accum_samples = 0;
    double streaming_mel_running_max = -1e20;

    // for debugging
    bool debug_graph = false;
    std::vector<ggml_tensor *> debug_print_tensors;

    audition_ctx(audition_context_params & audition_params) {
        debug_graph = std::getenv("MTMD_DEBUG_GRAPH") != nullptr;
        ggml_backend_ptr cpu_owner(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        backend_cpu = cpu_owner.get();
        if (!backend_cpu) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        if (audition_params.init_device) {
            if (std::strncmp(ggml_backend_dev_name(audition_params.init_device), "HTP", 3) == 0) {
                throw std::runtime_error("Audition requires a non-HTP accelerator");
            }
            backend = ggml_backend_dev_init(audition_params.init_device, nullptr);
        } else if (audition_params.use_gpu) {
            auto backend_name = std::getenv("MTMD_BACKEND_DEVICE");
            if (backend_name != nullptr && backend_name[0] != '\0') {
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
                if (dev_name && std::strncmp(dev_name, "HTP", 3) == 0) {
                    LOG_WRN("%s: refusing Hexagon device %s for encoder isolation\n", __func__, dev_name);
                } else if (dev) {
                    backend = ggml_backend_dev_init(dev, nullptr);
                }
                if (!backend) {
                    LOG_WRN("%s: Warning: Failed to initialize \"%s\" backend, falling back to non-HTP GPU backend\n", __func__, backend_name);
                }
            }
            if (!backend) {
                // Keep the audio encoder off the LLM's Hexagon session.
                auto try_init_non_htp_device = [](enum ggml_backend_dev_type target_type) -> ggml_backend_t {
                    const size_t n_dev = ggml_backend_dev_count();
                    for (size_t i = 0; i < n_dev; ++i) {
                        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                        if (!dev || ggml_backend_dev_type(dev) != target_type) {
                            continue;
                        }
                        const char * dev_name = ggml_backend_dev_name(dev);
                        if (dev_name && std::strncmp(dev_name, "HTP", 3) == 0) {
                            LOG_INF("%s: Skipping Hexagon device \"%s\" for audio encoder backend isolation\n", __func__, dev_name);
                            continue;
                        }
                        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
                        if (b) {
                            return b;
                        }
                    }
                    return nullptr;
                };

                backend = try_init_non_htp_device(GGML_BACKEND_DEVICE_TYPE_GPU);
                if (!backend) {
                    backend = try_init_non_htp_device(GGML_BACKEND_DEVICE_TYPE_IGPU);
                }
            }
        }

        ggml_backend_ptr device_owner(backend);
        if (backend) {
            LOG_INF("%s: CLIP using %s backend\n", __func__, ggml_backend_name(backend));
            backend_ptrs.push_back(backend);
            backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
        } else {
            backend = backend_cpu;
            LOG_INF("%s: CLIP using CPU backend\n", __func__);
        }

        backend_ptrs.push_back(backend_cpu);
        backend_buft.push_back(ggml_backend_get_default_buffer_type(backend_cpu));

        workspace = new_scheduler(max_nodes);
        device_owner.release();
        cpu_owner.release();
    }

    ~audition_ctx() {
        audition_whisper_free_kv_cache(this);
        workspace.reset();
        buf.reset();
        ggml_backend_free(backend);
        if (backend != backend_cpu) {
            ggml_backend_free(backend_cpu);
        }
    }

    ggml_backend_sched_ptr new_scheduler(size_t graph_size) {
        return ggml_backend_sched_ptr(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), graph_size, false, true));
    }

    void invalidate_graphs() {
        // Encoding is synchronous. Release prepared schedules before replacing
        // their KV tensors or releasing their shared workspace.
        for (auto & entry : streaming_graphs) {
            entry.sched.reset();
            entry = {};
        }
        ggml_backend_sched_reset(workspace.get());
        graph_cache.sched.reset();
        graph_cache = {};
        if (ctx_compute) {
            ggml_reset(ctx_compute.get());
        }
    }

    int conv_padding_frames() const {
        // Half padding at dilation 1 adds one frame per even-sized kernel.
        return (model.whisper_e_conv_1_w->ne[0] % 2 == 0) +
               (model.whisper_e_conv_2_w->ne[0] % 2 == 0);
    }

    int64_t conv_output_tokens(int frames) const {
        return frames > 0 ? (int64_t(frames) + conv_padding_frames() + 1) / 2 : 0;
    }

    int pool_step() const {
        return model.hparams.audio_pool_step > 0 ? model.hparams.audio_pool_step : 5;
    }

    int output_tokens(int frames) const {
        return conv_output_tokens(frames) / pool_step();
    }

    int max_context_tokens() const {
        const int limit = std::min(model.hparams.n_ctx, (int) model.whisper_e_pe->ne[1]);
        return whisper_kv_cache.buffer ? std::min(limit, whisper_kv_cache.size) : limit;
    }

    // this function is added so that we don't change too much of the existing code
    omni_model_type model_type() const {
        return model.model_type;
    }
};

struct audition_graph {
    audition_ctx * ctx;
    const audition_model & model;
    const audition_hparams & hparams;

    // we only support single image per batch
    const audition_audio_f32 & audio;

    const int patch_size;
    const int n_patches_x;
    const int n_patches_y;
    const int n_patches;
    const int n_embd;
    const int n_head;
    const int d_head;
    const int n_layer;
    const float eps;
    const float kq_scale;

    ggml_context * ctx0;
    ggml_cgraph * gf;
    ggml_tensor * input = nullptr;
    int chunk_tokens = 0;

    audition_graph(audition_ctx * ctx, const audition_audio_f32 & audio, ggml_context * arena) :
            ctx(ctx),
            model(ctx->model),
            hparams(model.hparams),
            audio(audio),
            patch_size(hparams.patch_size),
            n_patches_x(patch_size > 0 ? audio.nx / patch_size : 0),
            n_patches_y(patch_size > 0 ? audio.ny / patch_size : 0),
            n_patches(n_patches_x * n_patches_y),
            n_embd(hparams.n_embd),
            n_head(hparams.n_head),
            d_head(n_head > 0 ? n_embd / n_head : 0),
            n_layer(hparams.n_layer),
            eps(hparams.eps),
            kq_scale(d_head > 0 ? 1.0f / sqrtf((float)d_head) : 0.0f) {
        // Validate critical parameters to prevent division by zero
        if (n_head == 0) {
            throw std::runtime_error("audition_graph: n_head cannot be zero");
        }
        if (d_head == 0) {
            throw std::runtime_error("audition_graph: d_head cannot be zero (n_embd must be divisible by n_head)");
        }
        if (patch_size == 0) {
            throw std::runtime_error("audition_graph: patch_size cannot be zero");
        }
        ctx0 = arena;
        gf = ggml_new_graph_custom(ctx0, ctx->max_nodes, false);
    }

    ggml_cgraph * build_whisper() {
        
        const int n_frames = audio.nx;  // mel spectrogram frames
        const int n_mels = audio.ny;    // mel bins number
        const int n_state = hparams.n_embd;
        const int n_head = hparams.n_head;
        const int n_layer = hparams.n_layer;
        
        const int n_state_head = n_state / n_head;
        const float KQscale = 1.0f / sqrtf(float(n_state_head));
        
        // LOG_INF("%s: Building whisper encoder graph - n_frames=%d, n_mels=%d, n_state=%d, n_head=%d, n_layer=%d\n", 
        //         __func__, n_frames, n_mels, n_state, n_head, n_layer);
        
        // Step 1: build input tensor
        // input [2*n_ctx, n_mels] 2D tensor
        // n_frames == 2*n_ctx
        ggml_tensor * inp_raw = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_frames, n_mels);
        ggml_set_name(inp_raw, "inp_raw");
        ggml_set_input(inp_raw);
        input = inp_raw;

        
        // LOG_INF("%s: Created inp_raw tensor with shape [%d, %d] = %ld elements (whisper format)\n", 
        //         __func__, n_frames, n_mels, ggml_nelements(inp_raw));
        
        // 直接使用inp_raw作为mel输入
        ggml_tensor * mel = inp_raw;
        ggml_tensor * cur = mel;
        
        // Step 2: conv layers + GELU activation (721-732)
        {
            // LOG_INF("%s: Before conv1d - input shape: [%ld, %ld, %ld, %ld]\n", __func__, 
            //         cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
            // LOG_INF("%s: Conv1 weight shape: [%ld, %ld, %ld, %ld]\n", __func__, 
            //         model.whisper_e_conv_1_w->ne[0], model.whisper_e_conv_1_w->ne[1], 
            //         model.whisper_e_conv_1_w->ne[2], model.whisper_e_conv_1_w->ne[3]);
            
            // conv1
            cur = ggml_conv_1d_ph(ctx0, model.whisper_e_conv_1_w, cur, 1, 1);
            cur = ggml_add(ctx0, cur, model.whisper_e_conv_1_b);
            cur = ggml_gelu(ctx0, cur);
            
            // conv2 (stride=2, downsample)
            cur = ggml_conv_1d_ph(ctx0, model.whisper_e_conv_2_w, cur, 2, 1);
            cur = ggml_add(ctx0, cur, model.whisper_e_conv_2_b);
            cur = ggml_gelu(ctx0, cur);
        }
        
        {
            // sequence length after conv
            const int n_tokens = ctx->conv_output_tokens(n_frames);
            if (n_tokens <= 0 || cur->ne[0] != n_tokens) {
                LOG_ERR("%s: conv2 output length mismatch (got %lld, expected %d)\n",
                        __func__, (long long) cur->ne[0], n_tokens);
                return nullptr;
            }
            chunk_tokens = n_tokens;

            const auto & kv_cache = ctx->whisper_kv_cache;
            const int pe_token_offset = kv_cache.buffer ? kv_cache.n_used : 0;

            // create position encoding view (with offset, whisper_encoder.cpp:1032-1035)
            const size_t e_pe_stride = model.whisper_e_pe->ne[0] * ggml_element_size(model.whisper_e_pe);
            const size_t e_pe_total_bytes = ggml_nbytes(model.whisper_e_pe);
            const size_t e_pe_view_bytes = e_pe_stride * (size_t)n_tokens;
            const size_t e_pe_offset = e_pe_stride * (size_t)pe_token_offset;

            // Final bounds check for position encoding view
            if (e_pe_offset + e_pe_view_bytes > e_pe_total_bytes) {
                LOG_ERR("%s: FATAL - Position encoding view would overflow! offset=%zu, view_size=%zu, total_size=%zu, pe_token_offset=%d\n",
                        __func__, e_pe_offset, e_pe_view_bytes, e_pe_total_bytes, pe_token_offset);
                throw std::runtime_error("Position encoding buffer overflow - view exceeds bounds");
            }

            ggml_tensor * e_pe = ggml_view_2d(ctx0, model.whisper_e_pe,
                                            model.whisper_e_pe->ne[0], n_tokens,
                                            e_pe_stride,
                                            e_pe_offset);

            // transpose and add position encoding (whisper_encoder.cpp:1036)
            cur = ggml_add(ctx0, e_pe, ggml_cont(ctx0, ggml_transpose(ctx0, cur)));
        }
        
        ggml_tensor * inpL = cur;
        
        // Step 4: Transformer encoder layers (800-940)
        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.whisper_layers[il];
            
            // Pre-attention layer norm
            {
                cur = ggml_norm(ctx0, inpL, hparams.eps);
                cur = ggml_add(ctx0, ggml_mul(ctx0, cur, layer.attn_ln_0_w), layer.attn_ln_0_b);
            }
            
            // Self-attention (with KV cache reading - Phase 2)
            {
                // Query, Key, Value projections
                ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.attn_q_w, cur);
                Qcur = ggml_add(ctx0, Qcur, layer.attn_q_b);
                
                ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.attn_k_w, cur); // no bias for key
                
                ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.attn_v_w, cur);
                Vcur = ggml_add(ctx0, Vcur, layer.attn_v_b);
                
                // Reshape for multi-head attention
                const int n_tokens = cur->ne[1]; // sequence length (current chunk)
                
                // Reshape current K and V
                Qcur = ggml_reshape_3d(ctx0, Qcur, n_state_head, n_head, n_tokens);
                Kcur = ggml_reshape_3d(ctx0, Kcur, n_state_head, n_head, n_tokens);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_state_head, n_head, n_tokens);
                
                ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
                
                // Step 5: store (1073-1091), then read (1096-1111)
                auto & kv_cache = ctx->whisper_kv_cache;
                
                // Store
                if (kv_cache.buffer != nullptr) {
                    // Calculate bounds checking
                    const int tokens_to_write = n_tokens;
                    const int current_total_tokens = kv_cache.n_used;
                    const int new_total_tokens = current_total_tokens + tokens_to_write;
                    const int max_tokens = kv_cache.size; // n_audio_ctx (1500)

                    // Bounds check: ensure we don't write beyond cache size
                    if (new_total_tokens > max_tokens) {
                        throw std::runtime_error("KV cache buffer overflow - exceeded cache size");
                    }

                    const size_t k_offset_bytes = ggml_row_size(kv_cache.k_l[il]->type, n_state) * (size_t)current_total_tokens;
                    const size_t k_total_bytes = ggml_row_size(kv_cache.k_l[il]->type, n_state) * (size_t)tokens_to_write;
                    const size_t k_cache_total_bytes = ggml_nbytes(kv_cache.k_l[il]);

                    // Additional bounds check: ensure offset + write size doesn't exceed cache size
                    if (k_offset_bytes + k_total_bytes > k_cache_total_bytes) {
                        throw std::runtime_error("K cache buffer overflow - write exceeds cache bounds");
                    }

                    // K cache store
                    ggml_tensor * k_cache_view = ggml_view_1d(ctx0, kv_cache.k_l[il],
                                                              n_tokens * n_state,
                                                              k_offset_bytes);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kcur, k_cache_view));

                    // V cache store (overwrite Vcur)
                    Vcur = ggml_reshape_2d(ctx0, Vcur, n_state, n_tokens);

                    ggml_tensor * v_cache_view = nullptr;
                    const bool v_trans = true;

                    if (!v_trans) {
                        throw std::runtime_error("non-transposed V cache not supported");
                    } else {
                        const size_t v_elem_size = ggml_element_size(kv_cache.v_l[il]);
                        const size_t v_offset_bytes = (size_t)current_total_tokens * v_elem_size;
                        const size_t v_row_size = (size_t)kv_cache.size * v_elem_size;
                        const size_t v_cache_total_bytes = ggml_nbytes(kv_cache.v_l[il]);

                        // Exact strided bounds check for transposed V cache [kv_cache.size, n_state]
                        const size_t v_end_bytes = v_offset_bytes
                            + (size_t)(n_state - 1) * v_row_size
                            + (size_t)n_tokens * v_elem_size;
                        if (v_end_bytes > v_cache_total_bytes) {
                            throw std::runtime_error("V cache buffer overflow - write exceeds cache bounds");
                        }

                        v_cache_view = ggml_view_2d(ctx0, kv_cache.v_l[il],
                                                    n_tokens, n_state,
                                                    v_row_size,
                                                    v_offset_bytes);
                        Vcur = ggml_transpose(ctx0, Vcur);
                    }
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, Vcur, v_cache_view));
                }

                // Step 2: create K and V views for attention
                ggml_tensor * K = nullptr;
                ggml_tensor * V = nullptr;

                if (kv_cache.buffer != nullptr) {
                    // KV cache initialized, create views for all history
                    // n_used not incremented yet, so total_tokens = n_used + n_tokens
                    const int total_tokens = kv_cache.n_used + n_tokens;
                    const int max_tokens = kv_cache.size;
                    
                    // LOG_INF("%s: Layer %d - KV cache read: iter=%d, n_tokens=%d, total_tokens=%d, max_tokens=%d\n",
                    //         __func__, il, kv_cache.iter, n_tokens, total_tokens, max_tokens);
                    
                    // Bounds check: ensure we don't read beyond cache size
                    if (total_tokens > max_tokens) {
                        LOG_ERR("%s: FATAL - KV cache read overflow! total_tokens=%d, max_tokens=%d\n",
                                __func__, total_tokens, max_tokens);
                        throw std::runtime_error("KV cache buffer overflow - read exceeds cache size");
                    }
                    
                    // Clamp total_tokens to cache size as safety measure
                    const int safe_total_tokens = std::min(total_tokens, max_tokens);
                    if (safe_total_tokens != total_tokens) {
                        LOG_WRN("%s: Layer %d - Clamping total_tokens from %d to %d to prevent overflow\n",
                                __func__, il, total_tokens, safe_total_tokens);
                    }
                    
                    K = ggml_view_3d(ctx0, kv_cache.k_l[il],
                                     n_state_head, safe_total_tokens, n_head,
                                     ggml_row_size(kv_cache.k_l[il]->type, n_state),
                                     ggml_row_size(kv_cache.k_l[il]->type, n_state_head),
                                     0);
                    
                    // The cache already stores V as [time, head_dim, heads] with
                    // capacity-sized time rows. Pack it directly in attention order.
                    const size_t v_stride = kv_cache.size * ggml_element_size(kv_cache.v_l[il]);
                    V = ggml_cont(ctx0, ggml_view_3d(ctx0, kv_cache.v_l[il],
                        safe_total_tokens, n_state_head, n_head, v_stride, v_stride * n_state_head, 0));
                } else {
                    // KV cache not initialized, only use current K and V
                    K = ggml_permute(ctx0,
                                   ggml_cast(ctx0, Kcur, GGML_TYPE_F16),
                                   0, 2, 1, 3);
                    
                    V = ggml_cast(ctx0,
                                ggml_permute(ctx0, Vcur, 1, 2, 0, 3),
                                GGML_TYPE_F16);
                }
                
                // Step 3: Attention computation
                ggml_tensor * KQ = ggml_mul_mat(ctx0, K, Q);
                ggml_tensor * KQ_soft_max = ggml_soft_max_ext(ctx0, KQ, nullptr, KQscale, 0.0f);
                
                ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ_soft_max);
                ggml_tensor * KQV_merged = ggml_permute(ctx0, KQV, 0, 2, 1, 3);
                cur = ggml_cont_2d(ctx0, KQV_merged, n_state, n_tokens);
            }
            
            // Attention output projection
            {
                cur = ggml_mul_mat(ctx0, layer.attn_ln_1_w, cur);
                cur = ggml_add(ctx0, cur, layer.attn_ln_1_b);
            }
            
            // Residual connection
            cur = ggml_add(ctx0, cur, inpL);
            
            ggml_tensor * inpFF = cur;
            
            // Feed-forward network
            {
                // Pre-FFN layer norm
                {
                    cur = ggml_norm(ctx0, inpFF, hparams.eps);
                    cur = ggml_add(ctx0, ggml_mul(ctx0, cur, layer.mlp_ln_w), layer.mlp_ln_b);
                }
                
                // FFN layers
                cur = ggml_mul_mat(ctx0, layer.mlp_0_w, cur);
                cur = ggml_add(ctx0, cur, layer.mlp_0_b);
                cur = ggml_gelu(ctx0, cur);
                
                cur = ggml_mul_mat(ctx0, layer.mlp_1_w, cur);
                cur = ggml_add(ctx0, cur, layer.mlp_1_b);
            }
            
            // FFN residual connection
            inpL = ggml_add(ctx0, cur, inpFF);
        }
        
        cur = inpL;
        
        // Step 5: last layer norm
        {
            cur = ggml_norm(ctx0, cur, hparams.eps);
            cur = ggml_add(ctx0, ggml_mul(ctx0, cur, model.whisper_e_ln_w), model.whisper_e_ln_b);
        }
        
        // Step 6: audio projector -> average pooling along the token dimension
        {
            // first projector layer
            cur = ggml_mul_mat(ctx0, model.whisper_proj_1_w, cur);
            cur = ggml_add(ctx0, cur, model.whisper_proj_1_b);
            cur = ggml_relu(ctx0, cur);

            // second projector layer
            cur = ggml_mul_mat(ctx0, model.whisper_proj_2_w, cur);
            cur = ggml_add(ctx0, cur, model.whisper_proj_2_b);

            const int pool_step = ctx->pool_step();
            if (pool_step > 1) {
                cur = ggml_cpy(ctx0,
                    ggml_permute(ctx0, cur, 1, 0, 2, 3),  // [embd, tokens] -> [tokens, embd]
                    ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, cur->ne[1], cur->ne[0]));
                // [T, C] -> [T, 1, C, 1]. Both reshapes are zero-offset views
                // of contiguous F32 tensors. Complete windows produce floor(T / pool_step) tokens.
                cur = ggml_reshape_4d(ctx0, cur, cur->ne[0], 1, cur->ne[1], 1);
                cur = ggml_pool_2d(ctx0, cur, GGML_OP_POOL_AVG, pool_step, 1, pool_step, 1, 0, 0);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0], cur->ne[2]);
                cur = ggml_cpy(ctx0,
                    ggml_permute(ctx0, cur, 1, 0, 2, 3),  // [tokens, embd] -> [embd, tokens]
                    ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, cur->ne[1], ctx->output_tokens(n_frames)));
            }
        }
        if (cur->ne[1] != ctx->output_tokens(n_frames)) {
            LOG_ERR("%s: whisper output token mismatch (got %lld, expected %d)\n",
                    __func__, (long long) cur->ne[1], ctx->output_tokens(n_frames));
            return nullptr;
        }

        ggml_build_forward_expand(gf, cur);

        LOG_DBG("%s: Whisper encoder graph built (projector + temporal average pooling, pool_step=%d)\n",
                __func__, ctx->pool_step());
        return gf;
    }

private:
    //
    // utility functions
    //

};

struct audition_model_loader {
    ggml_context_ptr ctx_meta;
    gguf_context_ptr ctx_gguf;

    std::string fname;

    size_t model_size = 0; // in bytes

    bool has_audio = true;

    // TODO @ngxson : we should not pass audition_ctx here, it should be audition_model
    audition_model_loader(const char * fname) : fname(fname) {
        struct ggml_context * meta = nullptr;

        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &meta,
        };

        ctx_gguf = gguf_context_ptr(gguf_init_from_file(fname, params));
        if (!ctx_gguf.get()) {
            throw std::runtime_error(string_format("%s: failed to load CLIP model from %s. Does this file exist?\n", __func__, fname));
        }

        ctx_meta.reset(meta);

        const int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

        // print gguf info
        {
            std::string name;
            get_string(KEY_NAME, name, false);
            std::string description;
            get_string(KEY_DESCRIPTION, description, false);
            LOG_INF("%s: model name:   %s\n",  __func__, name.c_str());
            LOG_INF("%s: description:  %s\n",  __func__, description.c_str());
            LOG_INF("%s: GGUF version: %d\n",  __func__, gguf_get_version(ctx_gguf.get()));
            LOG_INF("%s: alignment:    %zu\n", __func__, gguf_get_alignment(ctx_gguf.get()));
            LOG_INF("%s: n_tensors:    %d\n",  __func__, n_tensors);
            LOG_INF("%s: n_kv:         %d\n",  __func__, (int)gguf_get_n_kv(ctx_gguf.get()));
            LOG_INF("\n");
        }

        // modalities
        {
            if (has_audio) {
                LOG_INF("%s: has audio encoder\n", __func__);
            }
        }

        // tensors
        {
            for (int i = 0; i < n_tensors; ++i) {
                const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
                const size_t offset = gguf_get_tensor_offset(ctx_gguf.get(), i);
                enum ggml_type type = gguf_get_tensor_type(ctx_gguf.get(), i);
                ggml_tensor * cur = ggml_get_tensor(meta, name);
                size_t tensor_size = ggml_nbytes(cur);
                model_size += tensor_size;
                LOG_DBG("%s: tensor[%d]: n_dims = %d, name = %s, tensor_size=%zu, offset=%zu, shape:[%" PRIu64 ", %" PRIu64 ", %" PRIu64 ", %" PRIu64 "], type = %s\n",
                    __func__, i, ggml_n_dims(cur), cur->name, tensor_size, offset, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3], ggml_type_name(type));
            }
        }
    }

    void load_hparams(audition_model & model) {
        auto & hparams = model.hparams;
        std::string log_ffn_op; // for logging

        // model type
        std::string model_type;
        {
            get_string(KEY_MODEL_TYPE, model_type, false);
            // if (!model_type.empty()) {
            //     model.model_type = omni_model_type_from_string(model_type);
            // } else {
            //     throw std::runtime_error(string_format("%s: model type not found\n", __func__));
            // }
            // TODO: tc
            model.model_type = MiniCPM_o;
        }

        const bool is_audio = true;

        // other hparams
        {
            const char * prefix = "audio";

            if (is_audio && model.model_type == MiniCPM_o) {
                LOG_INF("%s: Loading custom whisper encoder parameters\n", __func__);

                get_u32("d_model", hparams.n_embd);
                get_u32("encoder_attention_heads", hparams.n_head);
                get_u32("encoder_layers", hparams.n_layer);
                
                // Validate critical parameters
                if (hparams.n_embd == 0) {
                    throw std::runtime_error(string_format("%s: invalid n_embd (d_model) = 0\n", __func__));
                }
                if (hparams.n_head == 0) {
                    throw std::runtime_error(string_format("%s: invalid n_head (encoder_attention_heads) = 0\n", __func__));
                }
                if (hparams.n_layer == 0) {
                    throw std::runtime_error(string_format("%s: invalid n_layer (encoder_layers) = 0\n", __func__));
                }
                if (hparams.n_embd % hparams.n_head != 0) {
                    throw std::runtime_error(string_format("%s: n_embd (%d) must be divisible by n_head (%d)\n", 
                        __func__, hparams.n_embd, hparams.n_head));
                }
                
                // FFN dimension
                hparams.n_ff = hparams.n_embd * 4;
                
                // read mel bins number from gguf
                get_u32("n_mel", hparams.n_mel_bins, false);
                if (hparams.n_mel_bins == 0) {
                    hparams.n_mel_bins = 80; //  80 mel bins
                }
                
                // read n_fft from gguf
                get_u32("n_fft", hparams.n_fft, false);
                if (hparams.n_fft == 0) {
                    hparams.n_fft = 400; // whisper n_fft
                }
                
                // other parameters
                hparams.eps = 1e-5f; // layer norm epsilon
                hparams.projection_dim = 0; // processed by audio projector
                
                // For whisper models, patch_size is not used but needs to be set to avoid errors
                // Try to read from GGUF, otherwise set a default value
                get_u32("patch_size", hparams.patch_size, false);
                if (hparams.patch_size == 0) {
                    hparams.patch_size = 1; // Default value for whisper (not actually used)
                }

                get_u32("max_source_positions", hparams.n_ctx, false);
                if (hparams.n_ctx == 0) {
                    hparams.n_ctx = 1500; // whisper default audio context length
                }

                // read audio_pool_step from gguf (supports uint32 and int32, fallback 5)
                hparams.audio_pool_step = 5;
                {
                    const int idx_pool = gguf_find_key(ctx_gguf.get(), "audio_pool_step");
                    if (idx_pool >= 0) {
                        const enum gguf_type kv_type = gguf_get_kv_type(ctx_gguf.get(), idx_pool);
                        if (kv_type == GGUF_TYPE_UINT32) {
                            hparams.audio_pool_step = (int32_t)gguf_get_val_u32(ctx_gguf.get(), idx_pool);
                        } else if (kv_type == GGUF_TYPE_INT32) {
                            hparams.audio_pool_step = gguf_get_val_i32(ctx_gguf.get(), idx_pool);
                        }
                    }
                    if (hparams.audio_pool_step <= 0) {
                        hparams.audio_pool_step = 5;
                    }
                }

                // ensure warmup audio frames do not exceed model context (2 mel frames per conv2 token)
                hparams.warmup_audio_size = std::min(hparams.warmup_audio_size, hparams.n_ctx * 2);

                LOG_INF("%s: Custom whisper encoder - n_embd=%d, n_head=%d, n_layer=%d, n_mel_bins=%d, n_fft=%d, n_ctx=%d, audio_pool_step=%d, patch_size=%d\n",
                        __func__, hparams.n_embd, hparams.n_head, hparams.n_layer, hparams.n_mel_bins, hparams.n_fft, hparams.n_ctx, hparams.audio_pool_step, hparams.patch_size);
            } else {
                LOG_INF("%s: Using standard parameter loading (is_audio=%d, model_type=%d)\n", 
                        __func__, is_audio, model.model_type);

                get_u32(string_format(KEY_N_EMBD,         prefix), hparams.n_embd);
                get_u32(string_format(KEY_N_HEAD,         prefix), hparams.n_head);
                get_u32(string_format(KEY_N_FF,           prefix), hparams.n_ff);
                get_u32(string_format(KEY_N_BLOCK,        prefix), hparams.n_layer);
                get_u32(string_format(KEY_PROJ_DIM,       prefix), hparams.projection_dim);
                get_f32(string_format(KEY_LAYER_NORM_EPS, prefix), hparams.eps);
            }

            if (is_audio) {
                // our whisper encoder doesn't read mel_bins, fixed to 80
                if (model.model_type != MiniCPM_o) {
                    get_u32(KEY_A_NUM_MEL_BINS, hparams.n_mel_bins);
                }

            } else {
                throw std::runtime_error("audition_model_loader: unknown modality");
            }

            // default warmup value
            hparams.warmup_image_size = hparams.image_size;


            {
                bool use_gelu = false;
                bool use_silu = false;
                get_bool(KEY_USE_GELU, use_gelu, false);
                get_bool(KEY_USE_SILU, use_silu, false);
                if (use_gelu && use_silu) {
                    throw std::runtime_error(string_format("%s: both use_gelu and use_silu are set to true\n", __func__));
                }
                if (use_gelu) {
                    hparams.ffn_op = FFN_GELU;
                    log_ffn_op = "gelu";
                } else if (use_silu) {
                    hparams.ffn_op = FFN_SILU;
                    log_ffn_op = "silu";
                } else {
                    hparams.ffn_op = FFN_GELU_QUICK;
                    log_ffn_op = "gelu_quick";
                }
            }

            // model-specific params
            switch (model.model_type) {
                case MiniCPM_o:
                    {
                        // Custom whisper encoder - use GELU activation function
                        hparams.ffn_op = FFN_GELU;
                        log_ffn_op = "gelu";
                        // no proj_stack_factor, use default value 0
                    } break;
                default:
                    break;
            }

            LOG_INF("%s: projector:          %s\n", __func__, model_type.c_str());
            LOG_INF("%s: n_embd:             %d\n", __func__, hparams.n_embd);
            LOG_INF("%s: n_head:             %d\n", __func__, hparams.n_head);
            LOG_INF("%s: n_ff:               %d\n", __func__, hparams.n_ff);
            LOG_INF("%s: n_layer:            %d\n", __func__, hparams.n_layer);
            LOG_INF("%s: ffn_op:             %s\n", __func__, log_ffn_op.c_str());
            LOG_INF("%s: projection_dim:     %d\n", __func__, hparams.projection_dim);
            
            LOG_INF("\n--- audio hparams ---\n");
            LOG_INF("%s: n_mel_bins:         %d\n", __func__, hparams.n_mel_bins);
            LOG_INF("%s: audio_pool_step:    %d\n", __func__, hparams.audio_pool_step);
            LOG_INF("%s: proj_stack_factor:  %d\n", __func__, hparams.proj_stack_factor);
                
            LOG_INF("\n");
            LOG_INF("%s: model size:         %.2f MiB\n", __func__, model_size / 1024.0 / 1024.0);
            LOG_INF("%s: metadata size:      %.2f MiB\n", __func__, ggml_get_mem_size(ctx_meta.get()) / 1024.0 / 1024.0);
        }
    }

    void load_tensors(audition_ctx & ctx_audition) {
        auto & model = ctx_audition.model;
        auto & hparams = model.hparams;
        std::map<std::string, size_t> tensor_offset;
        std::vector<std::pair<size_t, ggml_tensor *>> tensors_to_load;

        // TODO @ngxson : support both audio and video in the future
        const char * prefix = "a";

        // get offsets
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_gguf.get()); ++i) {
            const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
            tensor_offset[name] = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), i);
        }

        // create data context
        size_t mem_size = static_cast<size_t>(gguf_get_n_tensors(ctx_gguf.get()) + 1) * ggml_tensor_overhead();
        
        // 为自定义whisper encoder分配更多内存
        if (model.model_type == MiniCPM_o) {
            mem_size *= 4; // 增加4倍内存以适应大型whisper模型
            LOG_INF("%s: Custom whisper encoder detected, increasing memory pool size to %zu bytes\n", __func__, mem_size);
        }
        
        struct ggml_init_params params = {
            /*.mem_size =*/ mem_size,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc =*/ true,
        };
        ctx_audition.ctx_data.reset(ggml_init(params));
        if (!ctx_audition.ctx_data) {
            throw std::runtime_error(string_format("%s: failed to init ggml context\n", __func__));
        }

        // 简化的张量获取函数，直接使用whisper_encoder.cpp中的张量名称
        auto get_whisper_tensor = [&](const std::string & name, bool required = true) {
            ggml_tensor * cur = ggml_get_tensor(ctx_meta.get(), name.c_str());
            if (!cur && required) {
                throw std::runtime_error(string_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (cur) {
                // Keep the file offset with the destination tensor.
                ggml_tensor * data_tensor = ggml_dup_tensor(ctx_audition.ctx_data.get(), cur);
                ggml_set_name(data_tensor, cur->name);
                tensors_to_load.emplace_back(tensor_offset.at(name), data_tensor);
                cur = data_tensor;
            }
            return cur;
        };

        // helper function - 使用标准张量名称的获取函数
        auto get_tensor = [&](const std::string & name, bool required = true) {
            ggml_tensor * cur = ggml_get_tensor(ctx_meta.get(), name.c_str());
            if (!cur && required) {
                throw std::runtime_error(string_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (cur) {
                // Keep the file offset with the destination tensor.
                ggml_tensor * data_tensor = ggml_dup_tensor(ctx_audition.ctx_data.get(), cur);
                ggml_set_name(data_tensor, cur->name);
                tensors_to_load.emplace_back(tensor_offset.at(name), data_tensor);
                cur = data_tensor;
            }
            return cur;
        };

        model.class_embedding = get_tensor(TN_CLASS_EMBD, false);

        model.pre_ln_w = get_tensor(string_format(TN_LN_PRE, prefix, "weight"), false);
        model.pre_ln_b = get_tensor(string_format(TN_LN_PRE, prefix, "bias"),   false);

        model.post_ln_w = get_tensor(string_format(TN_LN_POST, prefix, "weight"), false);
        model.post_ln_b = get_tensor(string_format(TN_LN_POST, prefix, "bias"),   false);

        model.patch_bias = get_tensor(TN_PATCH_BIAS, false);
        model.patch_embeddings_0 = get_tensor(TN_PATCH_EMBD,   false);
        model.patch_embeddings_1 = get_tensor(TN_PATCH_EMBD_1, false);

        model.position_embeddings = get_tensor(string_format(TN_POS_EMBD, prefix), false);

        if (model.model_type != MiniCPM_o) {
        model.layers.resize(hparams.n_layer);
        for (int il = 0; il < hparams.n_layer; ++il) {
            auto & layer = model.layers[il];
            layer.k_w    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "weight"));
            layer.q_w    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "weight"));
            layer.v_w    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "weight"));
            layer.o_w    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "weight"));
            layer.k_norm = get_tensor(string_format(TN_ATTN_K_NORM, prefix, il, "weight"), false);
            layer.q_norm = get_tensor(string_format(TN_ATTN_Q_NORM, prefix, il, "weight"), false);
            layer.ln_1_w = get_tensor(string_format(TN_LN_1,        prefix, il, "weight"), false);
            layer.ln_2_w = get_tensor(string_format(TN_LN_2,        prefix, il, "weight"), false);
            layer.ls_1_w = get_tensor(string_format(TN_LS_1,        prefix, il, "weight"), false); // no bias
            layer.ls_2_w = get_tensor(string_format(TN_LS_2,        prefix, il, "weight"), false); // no bias

            layer.k_b    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "bias"), false);
            layer.q_b    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "bias"), false);
            layer.v_b    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "bias"), false);
            layer.o_b    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "bias"), false);
            layer.ln_1_b = get_tensor(string_format(TN_LN_1,        prefix, il, "bias"), false);
            layer.ln_2_b = get_tensor(string_format(TN_LN_2,        prefix, il, "bias"), false);

            // ffn
            layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "weight"));
            layer.ff_up_b   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "bias"),   false);
            layer.ff_gate_w = get_tensor(string_format(TN_FFN_GATE, prefix, il, "weight"), false);
            layer.ff_gate_b = get_tensor(string_format(TN_FFN_GATE, prefix, il, "bias"),   false);
            layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "weight"));
            layer.ff_down_b = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "bias"),   false);
        }
        } else {
            LOG_INF("%s: Skipping standard layers loading for CUSTOM_WHISPER\n", __func__);
        }

        LOG_INF("%s: Loading custom whisper encoder tensors\n", __func__);

        // load whisper encoder (649-693)
        model.whisper_e_pe = get_whisper_tensor("encoder.positional_embedding");
        
        // conv layers
        model.whisper_e_conv_1_w = get_whisper_tensor("encoder.conv1.weight");
        model.whisper_e_conv_1_b = get_whisper_tensor("encoder.conv1.bias");
        model.whisper_e_conv_2_w = get_whisper_tensor("encoder.conv2.weight");
        model.whisper_e_conv_2_b = get_whisper_tensor("encoder.conv2.bias");
        
        // last layer norm
        model.whisper_e_ln_w = get_whisper_tensor("encoder.ln_post.weight");
        model.whisper_e_ln_b = get_whisper_tensor("encoder.ln_post.bias");
        
        // load encoder layers (660-685)
        const int n_layer = hparams.n_layer;
        model.whisper_layers.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) {
            auto & layer = model.whisper_layers[i];
            std::string prefix = "encoder.blocks." + std::to_string(i) + ".";
            
            // attention layer norm
            layer.attn_ln_0_w = get_whisper_tensor(prefix + "attn_ln.weight");
            layer.attn_ln_0_b = get_whisper_tensor(prefix + "attn_ln.bias");
            
            // attention weights
            layer.attn_q_w = get_whisper_tensor(prefix + "attn.query.weight");
            layer.attn_q_b = get_whisper_tensor(prefix + "attn.query.bias");
            layer.attn_k_w = get_whisper_tensor(prefix + "attn.key.weight");
            // 注意：key没有bias（参考whisper_encoder.cpp:678行）
            layer.attn_v_w = get_whisper_tensor(prefix + "attn.value.weight");
            layer.attn_v_b = get_whisper_tensor(prefix + "attn.value.bias");
            
            // attention output projection
            layer.attn_ln_1_w = get_whisper_tensor(prefix + "attn.out.weight");
            layer.attn_ln_1_b = get_whisper_tensor(prefix + "attn.out.bias");
            
            // MLP layer norm
            layer.mlp_ln_w = get_whisper_tensor(prefix + "mlp_ln.weight");
            layer.mlp_ln_b = get_whisper_tensor(prefix + "mlp_ln.bias");
            
            // MLP weights
            layer.mlp_0_w = get_whisper_tensor(prefix + "mlp.0.weight");
            layer.mlp_0_b = get_whisper_tensor(prefix + "mlp.0.bias");
            layer.mlp_1_w = get_whisper_tensor(prefix + "mlp.2.weight");
            layer.mlp_1_b = get_whisper_tensor(prefix + "mlp.2.bias");
        }
        
        // load audio projector (687-691)
        model.whisper_proj_1_w = get_whisper_tensor("audio_projector.linear1.weight");
        model.whisper_proj_1_b = get_whisper_tensor("audio_projector.linear1.bias");
        model.whisper_proj_2_w = get_whisper_tensor("audio_projector.linear2.weight");
        model.whisper_proj_2_b = get_whisper_tensor("audio_projector.linear2.bias");
        
        // load mel filters (622-633)
        {
            int idx_flt_data = -1;
            for (int i = 0; i < gguf_get_n_kv(ctx_gguf.get()); ++i) {
                const char * key = gguf_get_key(ctx_gguf.get(), i);
                if (strcmp(key, "filters") == 0) {
                    idx_flt_data = i;
                    break;
                }
            }
            
            if (idx_flt_data >= 0) {
                const float* filter_data_addr = (const float*)gguf_get_arr_data(ctx_gguf.get(), idx_flt_data);
                int n_flts = hparams.n_mel_bins * hparams.n_fft;
                model.mel_filters.n_mel = hparams.n_mel_bins;
                model.mel_filters.n_fft = hparams.n_fft;
                model.mel_filters.data.resize(n_flts);
                std::memcpy(model.mel_filters.data.data(), filter_data_addr, n_flts * sizeof(float));
                model.mel_filter_ranges = find_mel_filter_ranges(
                    model.mel_filters.data.data(), hparams.n_mel_bins, hparams.n_fft);
                LOG_INF("%s: Loaded mel filters: %d mel bins x %d fft bins = %d elements\n", 
                        __func__, hparams.n_mel_bins, hparams.n_fft, n_flts);
            } else {
                LOG_ERR("%s: Failed to find 'filters' in GGUF metadata\n", __func__);
                throw std::runtime_error("Missing mel filters data in model file");
            }
        }
        
        LOG_INF("%s: Successfully loaded %d whisper encoder layers, projector and mel filters\n", __func__, n_layer);
        
        // Step 5: initialize whisper KV cache
        // n_audio_ctx = 1500
        const int n_audio_ctx = hparams.n_ctx;
        const int n_state = hparams.n_embd;
        audition_whisper_init_kv_cache(&ctx_audition, n_state, n_layer, n_audio_ctx);

        // load data
        {
            std::vector<uint8_t> read_buf;

            auto fin = std::ifstream(fname, std::ios::binary);
            if (!fin) {
                throw std::runtime_error(string_format("%s: failed to open %s\n", __func__, fname.c_str()));
            }

            // alloc memory and offload data
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx_audition.backend);
            ctx_audition.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_audition.ctx_data.get(), buft));
            if (!ctx_audition.buf) {
                throw std::runtime_error("failed to allocate audio model weights");
            }
            ggml_backend_buffer_set_usage(ctx_audition.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            // Read in file order so the kernel can read ahead between tensors.
            std::sort(tensors_to_load.begin(), tensors_to_load.end(), [](const auto & a, const auto & b) {
                return a.first < b.first;
            });
            const bool host = ggml_backend_buft_is_host(buft);
            for (const auto & [offset, tensor] : tensors_to_load) {
                fin.seekg(offset, std::ios::beg);
                if (!fin) {
                    throw std::runtime_error(string_format("%s: failed to seek for tensor %s\n", __func__, tensor->name));
                }
                const size_t num_bytes = ggml_nbytes(tensor);
                if (!host) {
                    read_buf.resize(num_bytes);
                }
                auto * dst = static_cast<char *>(host ? tensor->data : read_buf.data());
                if (!fin.read(dst, num_bytes)) {
                    throw std::runtime_error(string_format("%s: failed to read tensor %s\n", __func__, tensor->name));
                }
                if (!host) {
                    ggml_backend_tensor_set(tensor, read_buf.data(), 0, num_bytes);
                }
            }
            fin.close();

            LOG_DBG("%s: loaded %zu tensors from %s\n", __func__, tensors_to_load.size(), fname.c_str());
        }
    }

    void alloc_compute_meta(audition_ctx & ctx_audition) {
        const auto & hparams = ctx_audition.model.hparams;
        ctx_audition.buf_compute_meta.resize(ctx_audition.max_nodes * ggml_tensor_overhead()
                + ggml_graph_overhead_custom(ctx_audition.max_nodes, false));

        ctx_audition.ctx_compute.reset(ggml_init({
            ctx_audition.buf_compute_meta.size(), ctx_audition.buf_compute_meta.data(), true,
        }));
        if (!ctx_audition.ctx_compute) {
            throw std::runtime_error("Failed to initialize the audio graph context");
        }

        const int frames = std::min(hparams.warmup_audio_size, 2 * ctx_audition.max_context_tokens()
                                                   - ctx_audition.conv_padding_frames());
        const audition_audio_f32 audio{frames, hparams.n_mel_bins, {}};
        audition_graph graph(&ctx_audition, audio, ctx_audition.ctx_compute.get());
        ggml_cgraph * gf = graph.build_whisper();
        if (ctx_audition.whisper_kv_cache.buffer) {
            ctx_audition.graph_meta_size = ggml_used_mem(ctx_audition.ctx_compute.get());
        }
        ggml_backend_sched_reset(ctx_audition.workspace.get());
        const bool reserved = ggml_backend_sched_reserve(ctx_audition.workspace.get(), gf);
        ctx_audition.share_workspace = reserved && ggml_backend_sched_workspace_is_shareable(ctx_audition.workspace.get());
        ggml_backend_sched_reset(ctx_audition.workspace.get());
        ggml_reset(ctx_audition.ctx_compute.get());
        if (!reserved) {
            throw std::runtime_error("Failed to reserve the audio warmup graph");
        }

        for (size_t i = 0; i < ctx_audition.backend_ptrs.size(); ++i) {
            ggml_backend_t backend = ctx_audition.backend_ptrs[i];
            ggml_backend_buffer_type_t buft = ctx_audition.backend_buft[i];
            size_t size = ggml_backend_sched_get_buffer_size(ctx_audition.workspace.get(), backend);
            if (size > 1) {
                LOG_INF("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(buft),
                        size / 1024.0 / 1024.0);
            }
        }
    }

    void get_bool(const std::string & key, bool & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_bool(ctx_gguf.get(), i);
    }

    void get_i32(const std::string & key, int & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_i32(ctx_gguf.get(), i);
    }

    void get_u32(const std::string & key, int & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_u32(ctx_gguf.get(), i);
    }

    void get_f32(const std::string & key, float & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_f32(ctx_gguf.get(), i);
    }

    void get_string(const std::string & key, std::string & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = std::string(gguf_get_val_str(ctx_gguf.get(), i));
    }

    void get_arr_int(const std::string & key, std::vector<int> & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        int n = gguf_get_arr_n(ctx_gguf.get(), i);
        output.resize(n);
        const int32_t * values = (const int32_t *)gguf_get_arr_data(ctx_gguf.get(), i);
        for (int i = 0; i < n; ++i) {
            output[i] = values[i];
        }
    }
};

struct audition_ctx * audition_init(const char * fname, struct audition_context_params audition_params) {
    audition_g_logger_state.verbosity_thold.store(audition_params.verbosity, std::memory_order_relaxed);
    audition_ctx * ctx_audio = nullptr;

    LOG_INF("%s: initializing audition model from '%s'\n", __func__, fname);
    
    try {
        LOG_INF("%s: creating model loader...\n", __func__);
        audition_model_loader loader(fname);
        LOG_INF("%s: creating audition context...\n", __func__);
        ctx_audio = new audition_ctx(audition_params);
        LOG_INF("%s: loading hyperparameters...\n", __func__);
        loader.load_hparams(ctx_audio->model);
        LOG_INF("%s: loading tensors...\n", __func__);
        loader.load_tensors(*ctx_audio);
        LOG_INF("%s: allocating compute metadata...\n", __func__);
        loader.alloc_compute_meta(*ctx_audio);
        LOG_INF("%s: audition model initialized successfully\n", __func__);

    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to load model '%s': %s\n", __func__, fname, e.what());
        fprintf(stderr, "%s: failed to load model '%s': %s\n", __func__, fname, e.what());
        fflush(stderr);
        if (ctx_audio) {
            delete ctx_audio;
        }
        return nullptr;
    } catch (...) {
        LOG_ERR("%s: failed to load model '%s': unknown exception\n", __func__, fname);
        fprintf(stderr, "%s: failed to load model '%s': unknown exception\n", __func__, fname);
        fflush(stderr);
        if (ctx_audio) {
            delete ctx_audio;
        }
        return nullptr;
    }

    return ctx_audio;
}

void audition_free(audition_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }
    delete ctx;
}


//
// audition processor
//
struct audition_audio_u8 * audition_audio_u8_init() {
    return new audition_audio_u8();
}
struct audition_audio_f32 * audition_audio_f32_init() {
    return new audition_audio_f32();
}

struct audition_audio_f32_batch * audition_audio_f32_batch_init() {
    return new audition_audio_f32_batch();
}

void audition_audio_u8_free(struct audition_audio_u8 * audio) { if (audio) delete audio; }
void audition_audio_f32_free(struct audition_audio_f32 * audio) { if (audio) delete audio; }
void audition_audio_f32_batch_free(struct audition_audio_f32_batch * batch) { if (batch) delete batch; }

whisper_preprocessor::whisper_filters audition_get_mel_filters(const struct audition_ctx * ctx) {
    return ctx->model.mel_filters;
}


//
// audition query
//
int audition_n_output_tokens(const struct audition_ctx * ctx, struct audition_audio_f32 * audio) {
    if (!ctx || !audio) {
        LOG_ERR("%s: null argument\n", __func__);
        return -1;
    }
    return ctx->output_tokens(audio->nx);
}

int audition_n_mmproj_embd(const struct audition_ctx * ctx) {
    if (!ctx) {
        LOG_ERR("%s: null audition_ctx\n", __func__);
        return -1;
    }
    switch (ctx->model.model_type) {
        case MiniCPM_o:
            // 返回whisper音频投影器的输出维度
            if (!ctx->model.whisper_proj_2_w) {
                LOG_ERR("%s: missing whisper_proj_2_w tensor\n", __func__);
                return -1;
            }
            return ctx->model.whisper_proj_2_w->ne[1];
        default:
            LOG_ERR("%s: unknown audio projector type %d\n",
                    __func__, static_cast<int>(ctx->model.model_type));
            return -1;
    }
}


//
// audition forward
//
static bool audition_audio_encode_one(audition_ctx * ctx, int n_threads, audition_audio_f32 & mel,
                                      bool is_audio, float * vec, size_t capacity,
                                      std::mutex * vulkan_mtx = nullptr) {
    if (!ctx) {
        LOG_ERR("%s: null audition_ctx\n", __func__);
        return false;
    }
    if (ctx->model.model_type != MiniCPM_o) {
        LOG_ERR("%s: unknown audio projector type %d\n",
                __func__, static_cast<int>(ctx->model.model_type));
        return false;
    }
    const int max_tokens = ctx->max_context_tokens();
    const int64_t chunk_tokens = ctx->conv_output_tokens(mel.nx);
    if (mel.nx <= 0 || chunk_tokens <= 0 || chunk_tokens > max_tokens) {
        LOG_ERR("%s: audio chunk (frames=%d, tokens=%lld) does not fit encoder context (max=%d)\n",
                __func__, mel.nx, (long long) chunk_tokens, max_tokens);
        return false;
    }
    const int expected_mels = ctx->model.hparams.n_mel_bins;
    if (mel.ny <= 0 || expected_mels <= 0 || mel.ny != expected_mels) {
        LOG_ERR("%s: mel bin count mismatch (got %d, expected %d)\n",
                __func__, mel.ny, expected_mels);
        return false;
    }
    if (!ctx->model.whisper_e_conv_1_w || !ctx->model.whisper_e_conv_2_w ||
        ctx->model.whisper_e_conv_1_w->ne[1] != mel.ny) {
        LOG_ERR("%s: whisper conv1 weight missing or incompatible with mel bins (%d)\n",
                __func__, mel.ny);
        return false;
    }
    const int rows = ctx->output_tokens(mel.nx);
    const int width = audition_n_mmproj_embd(ctx);
    if (!vec || rows <= 0 || width <= 0 || capacity / size_t(width) < size_t(rows)) {
        LOG_ERR("%s: insufficient destination space for the audio embeddings\n", __func__);
        return false;
    }
    const size_t input_elements = size_t(mel.nx) * size_t(mel.ny);
    if (is_audio && mel.buf.size() < input_elements) {
        LOG_ERR("%s: mel buffer is smaller than the declared input shape\n", __func__);
        return false;
    }
    if (is_audio) {
        for (size_t i = 0; i < input_elements; ++i) {
            if (!std::isfinite(mel.buf[i])) {
                LOG_ERR("%s: mel buffer contains non-finite value at index %zu\n", __func__, i);
                return false;
            }
        }
    }

    // 阶段4：如果是音频且未启用流式模式，自动清空 KV cache（前置校验通过后才改动状态）
    if (is_audio && !ctx->whisper_streaming_mode) {
        if (ctx->whisper_kv_cache.buffer != nullptr && ctx->whisper_kv_cache.iter > 0) {
            LOG_INF("%s: Streaming mode disabled, clearing KV cache before encoding\n", __func__);
            audition_whisper_clear_kv_cache(ctx);
        }
    }

    auto & kv_cache = ctx->whisper_kv_cache;
    if (kv_cache.n_used > max_tokens - chunk_tokens) {
        LOG_DBG("%s: Whisper KV cache full, restarting at position zero\n", __func__);
        reset_whisper_kv(kv_cache);
    }

    const int kv_offset = kv_cache.buffer ? kv_cache.n_used : -1;
    const int slot = kv_offset / streaming_chunk_tokens;
    audition_graph_cache * prepared = nullptr;
    if (ctx->share_workspace && ctx->graph_meta_size != 0 && is_audio && mel.nx == streaming_mel_frames &&
            mel.ny == ctx->model.hparams.n_mel_bins && chunk_tokens == streaming_chunk_tokens &&
            kv_offset >= 0 &&
            kv_offset % streaming_chunk_tokens == 0 && slot < (int) ctx->streaming_graphs.size()) {
        auto & entry = ctx->streaming_graphs[slot];
        if (!entry.graph) {
            audition_graph_cache candidate;
            candidate.arena.reset(ggml_init({ctx->graph_meta_size, nullptr, true}));
            if (candidate.arena) {
                try {
                    audition_graph graph(ctx, mel, candidate.arena.get());
                    auto * gf = graph.build_whisper();
                    if (gf) {
                        candidate.sched = ctx->new_scheduler(2 * ggml_graph_n_nodes(gf));
                        if (ggml_backend_sched_alloc_graph_in_workspace(candidate.sched.get(), gf, ctx->workspace.get())) {
                            candidate.graph = gf;
                            candidate.input = graph.input;
                            candidate.chunk_tokens = graph.chunk_tokens;
                            entry = std::move(candidate);
                        }
                    }
                } catch (const std::exception & e) {
                    LOG_ERR("%s: streaming whisper graph build failed: %s\n", __func__, e.what());
                    return false;
                }
            }
        }
        if (entry.graph) {
            prepared = &entry;
        }
    }

    if (!prepared) {
        auto & cache = ctx->graph_cache;
        if (!cache.graph || cache.input->ne[0] != mel.nx || cache.input->ne[1] != mel.ny ||
                cache.kv_offset != kv_offset || cache.is_audio != is_audio) {
            if (ctx->share_workspace && !cache.sched) {
                cache.sched = ctx->new_scheduler(ctx->max_nodes);
            }
            auto * sched = cache.sched ? cache.sched.get() : ctx->workspace.get();
            ggml_backend_sched_reset(sched);
            ggml_reset(ctx->ctx_compute.get());
            cache.graph = nullptr;
            auto build = [&]() -> bool {
                try {
                    audition_graph graph(ctx, mel, ctx->ctx_compute.get());
                    cache.graph = graph.build_whisper();
                    if (!cache.graph) {
                        return false;
                    }
                    cache.input = graph.input;
                    cache.chunk_tokens = graph.chunk_tokens;
                    return true;
                } catch (const std::exception & e) {
                    LOG_ERR("%s: whisper graph build failed: %s\n", __func__, e.what());
                    cache.graph = nullptr;
                    return false;
                }
            };
            if (!build()) {
                ggml_backend_sched_reset(sched);
                cache.graph = nullptr;
                return false;
            }
            bool allocated = false;
            if (ctx->share_workspace) {
                allocated = ggml_backend_sched_alloc_graph_in_workspace(sched, cache.graph, ctx->workspace.get());
                if (!allocated) {
                    ggml_backend_sched_reset(sched);
                    ggml_reset(ctx->ctx_compute.get());
                    if (!build()) {
                        ggml_backend_sched_reset(sched);
                        cache.graph = nullptr;
                        return false;
                    }
                }
            }
            if (!allocated && !ggml_backend_sched_alloc_graph(sched, cache.graph)) {
                ggml_backend_sched_reset(sched);
                cache.graph = nullptr;
                LOG_ERR("%s: ggml_backend_sched_alloc_graph failed\n", __func__);
                return false;
            }
            cache.kv_offset = kv_offset;
            cache.is_audio = is_audio;
        }
        prepared = &cache;
    }
    auto & cache = *prepared;
    // set input per projector
    switch (ctx->model.model_type) {
        case MiniCPM_o:
            {
                // do nothing - this projector type doesn't need additional input setup
            } break;
        default:
            LOG_ERR("%s: unknown audio projector type %d\n",
                    __func__, static_cast<int>(ctx->model.model_type));
            return false;
    }

    // ggml_backend_cpu_set_n_threads(ctx->backend_cpu, n_threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
        }
    }

    auto * sched = cache.sched ? cache.sched.get() : ctx->workspace.get();
    const auto encoder_device = ggml_backend_get_device(ctx->backend);
    const char * encoder_device_name = encoder_device ? ggml_backend_dev_name(encoder_device) : nullptr;
    std::unique_lock<std::mutex> vulkan_lock;
    if (vulkan_mtx && encoder_device_name && std::strncmp(encoder_device_name, "Vulkan", 6) == 0) {
        vulkan_lock = std::unique_lock<std::mutex>(*vulkan_mtx);
    }
    if (is_audio) {
        ggml_backend_tensor_set(cache.input, mel.buf.data(), 0, ggml_nbytes(cache.input));
    }
    auto status = ggml_backend_sched_graph_compute(sched, cache.graph);
    if (status != GGML_STATUS_SUCCESS) {
        ctx->invalidate_graphs();
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }

    // Consume the output before any KV clear can invalidate the graph.
    ggml_tensor * final_out = ggml_graph_node(cache.graph, -1);
    if (final_out->type != GGML_TYPE_F32 || final_out->ne[0] != width || final_out->ne[1] != rows ||
        ggml_nbytes(final_out) / sizeof(float) > capacity) {
        LOG_ERR("%s: invalid audio output shape or capacity\n", __func__);
        return false;
    }
    const auto backend = ggml_backend_sched_get_tensor_backend(sched, final_out);
    if (!backend) {
        return false;
    }
    ggml_backend_tensor_get_async(backend, final_out, vec, 0, ggml_nbytes(final_out));
    if (!ggml_backend_synchronize_status(backend)) {
        ctx->invalidate_graphs();
        LOG_ERR("%s: audio embedding readback failed\n", __func__);
        return false;
    }

    if (vulkan_lock.owns_lock()) {
        vulkan_lock.unlock();
    }

    // Update KV counters after the in-graph writes succeed.
    if (is_audio && ctx->whisper_kv_cache.buffer != nullptr) {
        const int input_frames = mel.nx;
        const int n_tokens = cache.chunk_tokens;

        const int current_total_tokens = ctx->whisper_kv_cache.n_used;
        const int new_total_tokens = current_total_tokens + n_tokens;
        const int max_tokens = ctx->whisper_kv_cache.size;

        LOG_DBG("%s: Before incrementing KV cache: input_frames=%d, n_tokens=%d, current_iter=%d, current_total=%d, new_total=%d, max_tokens=%d\n",
                __func__, input_frames, n_tokens, ctx->whisper_kv_cache.iter, current_total_tokens, new_total_tokens, max_tokens);

        if (new_total_tokens > max_tokens) {
            LOG_WRN("%s: Post-encode KV cache usage (%d) exceeds max (%d), clearing KV cache\n",
                    __func__, new_total_tokens, max_tokens);
            audition_whisper_clear_kv_cache(ctx);
        } else {
            ctx->whisper_kv_cache.n_used = new_total_tokens;
            ctx->whisper_kv_cache.iter++;
            LOG_DBG("%s: KV cache iter incremented to %d (n_used=%d, max_tokens=%d)\n",
                    __func__, ctx->whisper_kv_cache.iter, ctx->whisper_kv_cache.n_used, max_tokens);
        }
    }

    return true;
}

bool audition_audio_batch_encode(audition_ctx * ctx, int n_threads, const audition_audio_f32_batch * audios,
                                 float * vec, size_t capacity) {
    if (!ctx || !audios || !vec || audios->entries.size() != 1 || !audios->entries[0]) {
        LOG_ERR("%s: invalid batch arguments\n", __func__);
        return false;
    }
    return audition_audio_encode_one(ctx, n_threads, *audios->entries[0], audios->is_audio, vec, capacity);
}

bool audition_audio_encode(audition_ctx * ctx, int n_threads, audition_audio_f32 * audio, float * vec, size_t capacity,
                           std::mutex * vulkan_mtx) {
    if (!ctx || !audio || !vec) {
        LOG_ERR("%s: null argument\n", __func__);
        return false;
    }
    return audition_audio_encode_one(ctx, n_threads, *audio, true, vec, capacity, vulkan_mtx);
}


//
// Whisper KV cache management
//
void audition_whisper_init_kv_cache(struct audition_ctx * ctx, int n_state, int n_layer, int n_audio_ctx) {
    if (!ctx) {
        return;
    }

    auto & kv_cache = ctx->whisper_kv_cache;

    // Free any previously allocated KV cache to avoid leaks on re-initialization
    if (kv_cache.buffer || kv_cache.ctx || !kv_cache.k_l.empty() || !kv_cache.v_l.empty()) {
        audition_whisper_free_kv_cache(ctx);
    } else {
        ctx->invalidate_graphs();
    }

    // Store parameters
    kv_cache.n_layer = n_layer;
    kv_cache.size = n_audio_ctx;
    kv_cache.iter = 0;
    kv_cache.n_used = 0;

    // Create ggml context for KV cache tensors
    struct ggml_init_params params = {
        /*.mem_size   =*/ size_t(2u * n_layer * ggml_tensor_overhead()),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    kv_cache.ctx = ggml_init(params);
    if (!kv_cache.ctx) {
        LOG_ERR("%s: failed to allocate ggml context for KV cache\n", __func__);
        kv_cache.n_layer = 0;
        kv_cache.size = 0;
        return;
    }

    // Allocate K and V tensors for each layer
    // K cache: [n_state, n_audio_ctx] for each layer
    // V cache: [n_audio_ctx, n_state] for each layer (transposed for efficient access)
    kv_cache.k_l.reserve(n_layer);
    kv_cache.v_l.reserve(n_layer);

    const ggml_type kv_type = GGML_TYPE_F16;  // Use F16 for KV cache to save memory

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * k = ggml_new_tensor_1d(kv_cache.ctx, kv_type, n_state * n_audio_ctx);
        ggml_tensor * v = ggml_new_tensor_1d(kv_cache.ctx, kv_type, n_state * n_audio_ctx);

        ggml_format_name(k, "cache_k_l%d", il);
        ggml_format_name(v, "cache_v_l%d", il);

        kv_cache.k_l.push_back(k);
        kv_cache.v_l.push_back(v);
    }

    // Allocate backend buffer for KV cache
    kv_cache.buffer = ggml_backend_alloc_ctx_tensors(kv_cache.ctx, ctx->backend);
    if (!kv_cache.buffer) {
        LOG_ERR("%s: failed to allocate backend buffer for KV cache\n", __func__);
        ggml_free(kv_cache.ctx);
        kv_cache.ctx = nullptr;
        kv_cache.k_l.clear();
        kv_cache.v_l.clear();
        kv_cache.n_layer = 0;
        kv_cache.size = 0;
        return;
    }

    LOG_INF("%s: KV cache initialized - n_layer=%d, n_state=%d, n_audio_ctx=%d, buffer_size=%.2f MB\n",
            __func__, n_layer, n_state, n_audio_ctx,
            ggml_backend_buffer_get_size(kv_cache.buffer) / (1024.0 * 1024.0));
}

void audition_whisper_free_kv_cache(struct audition_ctx * ctx) {
    if (!ctx) {
        return;
    }

    ctx->invalidate_graphs();
    auto & kv_cache = ctx->whisper_kv_cache;

    if (kv_cache.buffer) {
        ggml_backend_buffer_free(kv_cache.buffer);
        kv_cache.buffer = nullptr;
    }

    if (kv_cache.ctx) {
        ggml_free(kv_cache.ctx);
        kv_cache.ctx = nullptr;
    }

    kv_cache.k_l.clear();
    kv_cache.v_l.clear();
    kv_cache.n_layer = 0;
    kv_cache.size = 0;
    kv_cache.iter = 0;
    kv_cache.n_used = 0;

    LOG_INF("%s: KV cache freed\n", __func__);
}

void audition_whisper_clear_kv_cache(struct audition_ctx * ctx) {
    if (!ctx) {
        return;
    }

    reset_whisper_kv(ctx->whisper_kv_cache);

    LOG_INF("%s: KV cache cleared\n", __func__);
}

void audition_set_streaming_mel_floor(struct audition_ctx * ctx, bool enable_fixed_floor_under_5s) {
    if (!ctx) {
        return;
    }
    ctx->streaming_mel_fixed_floor_under_5s = enable_fixed_floor_under_5s;
    LOG_INF("%s: streaming mel fixed floor (<5s) %s\n", __func__,
            enable_fixed_floor_under_5s ? "enabled" : "disabled");
}

void audition_reset_streaming_mel_state(struct audition_ctx * ctx) {
    if (!ctx) {
        return;
    }
    ctx->streaming_mel_accum_samples = 0;
    ctx->streaming_mel_running_max = -1e20;
    LOG_INF("%s: streaming mel state reset\n", __func__);
}

bool audition_capture_prefix_state(const audition_ctx * ctx, audition_prefix_state & state, size_t max_bytes) {
    const auto & cache = ctx->whisper_kv_cache;
    const size_t width = ctx->model.hparams.n_embd;
    const size_t row_bytes = cache.n_used * sizeof(ggml_fp16_t);
    const size_t layer_bytes = row_bytes * width;
    const size_t bytes = 2 * layer_bytes * cache.n_layer;
    if (bytes > max_bytes) {
        return false;
    }

    audition_prefix_state captured;
    captured.kv.resize(bytes);
    captured.n_used = cache.n_used;
    captured.iter = cache.iter;
    captured.mel_samples = ctx->streaming_mel_accum_samples;
    captured.mel_max = ctx->streaming_mel_running_max;
    captured.fixed_mel_floor = ctx->streaming_mel_fixed_floor_under_5s;
    if (bytes != 0) {
        const size_t v_stride = cache.size * sizeof(ggml_fp16_t);
        for (int il = 0; il < cache.n_layer; ++il) {
            auto * dst = captured.kv.data() + 2 * il * layer_bytes;
            ggml_backend_tensor_get(cache.k_l[il], dst, 0, layer_bytes);
            ggml_backend_tensor_get_2d(cache.v_l[il], dst + layer_bytes, 0, row_bytes, width, v_stride, row_bytes);
        }
        if (!ggml_backend_synchronize_status(ctx->backend)) {
            return false;
        }
    }
    state = std::move(captured);
    return true;
}

bool audition_restore_prefix_state(audition_ctx * ctx, const audition_prefix_state & state) {
    auto & cache = ctx->whisper_kv_cache;
    if (state.n_used < 0 || state.n_used > cache.size ||
        state.fixed_mel_floor != ctx->streaming_mel_fixed_floor_under_5s) {
        return false;
    }
    const size_t width = ctx->model.hparams.n_embd;
    const size_t row_bytes = state.n_used * sizeof(ggml_fp16_t);
    const size_t layer_bytes = row_bytes * width;
    const size_t bytes = 2 * layer_bytes * cache.n_layer;
    if (state.kv.size() != bytes || (bytes != 0 && !cache.buffer)) {
        return false;
    }

    if (bytes != 0) {
        const size_t v_stride = cache.size * sizeof(ggml_fp16_t);
        for (int il = 0; il < cache.n_layer; ++il) {
            const auto * src = state.kv.data() + 2 * il * layer_bytes;
            ggml_backend_tensor_set(cache.k_l[il], src, 0, layer_bytes);
            ggml_backend_tensor_set_2d(cache.v_l[il], src + layer_bytes, 0, row_bytes, width, v_stride, row_bytes);
        }
        if (!ggml_backend_synchronize_status(ctx->backend)) {
            audition_whisper_clear_kv_cache(ctx);
            audition_reset_streaming_mel_state(ctx);
            return false;
        }
    }
    cache.n_used = state.n_used;
    cache.iter = state.iter;
    ctx->streaming_mel_accum_samples = state.mel_samples;
    ctx->streaming_mel_running_max = state.mel_max;
    return true;
}

// from mtmd-audio.cpp  TODO: move to correct place

// align x to upper multiple of n
#define _ALIGN(x, n) ((((x) + (n) - 1) / (n)) * (n))

namespace whisper_preprocessor {

namespace {
constexpr int fft_leaf_size = 25; // 400 / 2 / 2 / 2 / 2
static_assert(WHISPER_N_FFT == 16 * fft_leaf_size, "Unexpected Whisper FFT size");

struct whisper_global_cache {
    // In FFT, we frequently use sine and cosine operations with the same values.
    // We can use precalculated values to speed up the process.
    float sin_vals[WHISPER_N_FFT];
    float cos_vals[WHISPER_N_FFT];
    float leaf_cos[fft_leaf_size][fft_leaf_size];
    float leaf_sin[fft_leaf_size][fft_leaf_size];

    // Hann window (Use cosf to eliminate difference)
    // ref: https://pytorch.org/docs/stable/generated/torch.hann_window.html
    // ref: https://github.com/openai/whisper/blob/main/whisper/audio.py#L147
    float hann_window[WHISPER_N_FFT];

    whisper_global_cache() {
        fill_sin_cos_table();
        for (int n = 0; n < fft_leaf_size; ++n) {
            for (int k = 0; k < fft_leaf_size; ++k) {
                const int idx = (k * n % fft_leaf_size) * (WHISPER_N_FFT / fft_leaf_size);
                leaf_cos[n][k] = cos_vals[idx];
                leaf_sin[n][k] = sin_vals[idx];
            }
        }
        fill_hann_window(sizeof(hann_window)/sizeof(hann_window[0]), true, hann_window);
    }

    void fill_sin_cos_table() {
        for (int i = 0; i < WHISPER_N_FFT; i++) {
            double theta = (2 * M_PI * i) / WHISPER_N_FFT;
            sin_vals[i] = sinf(theta);
            cos_vals[i] = cosf(theta);
        }
    }

    void fill_hann_window(int length, bool periodic, float * output) {
        int offset = -1;
        if (periodic) {
            offset = 0;
        }
        for (int i = 0; i < length; i++) {
            output[i] = 0.5 * (1.0 - cosf((2.0 * M_PI * i) / (length + offset)));
        }
    }
};
const whisper_global_cache global_cache;
}

// Strided radix-2 FFT. Each child writes directly into its half of the
// output, so the butterfly can combine both children in place.
template<int N, int stride>
static void fft(const float * in, float * out) {
    if constexpr (N == fft_leaf_size) {
        float re[N] = {};
        float im[N] = {};
        // Keep summation order per frequency bin and vectorize across bins.
        for (int n = 0; n < N; ++n) {
            const float sample = in[n * stride];
            for (int k = 0; k < N; ++k) {
                re[k] += sample * global_cache.leaf_cos[n][k];
                im[k] -= sample * global_cache.leaf_sin[n][k];
            }
        }
        for (int k = 0; k < N; ++k) {
            out[2 * k] = re[k];
            out[2 * k + 1] = im[k];
        }
    } else {
        constexpr int half = N / 2;
        fft<half, 2 * stride>(in, out);
        fft<half, 2 * stride>(in + stride, out + N);

        constexpr int step = WHISPER_N_FFT / N;
        for (int k = 0; k < half; ++k) {
            const float re = global_cache.cos_vals[k * step];
            const float im = -global_cache.sin_vals[k * step];
            const float even_re = out[2 * k];
            const float even_im = out[2 * k + 1];
            const float odd_re = out[N + 2 * k];
            const float odd_im = out[N + 2 * k + 1];
            out[2 * k]         = even_re + re * odd_re - im * odd_im;
            out[2 * k + 1]     = even_im + re * odd_im + im * odd_re;
            out[N + 2 * k]     = even_re - re * odd_re + im * odd_im;
            out[N + 2 * k + 1] = even_im - re * odd_im - im * odd_re;
        }
    }
}

static void log_mel_spectrogram_worker_thread(int ith, const float * hann, const std::vector<float> & samples,
                                              int n_samples, int frame_size, int frame_step, int n_threads,
                                              const whisper_filters & filters,
                                              const std::vector<mel_filter_range> & ranges, whisper_mel & mel) {
    std::array<float, WHISPER_N_FFT> fft_in;
    std::array<float, 2 * WHISPER_N_FFT> fft_out;

    const int n_fft = filters.n_fft;
    const int first_frame = ith * mel.n_len / n_threads;
    const int end_frame = (ith + 1) * mel.n_len / n_threads;
    const int end_nonzero = std::min(n_samples / frame_step + 1, end_frame);
    int i = first_frame;

    // make sure n_fft == 1 + (WHISPER_N_FFT / 2), bin_0 to bin_nyquist
    WHISPER_ASSERT(n_fft == 1 + (frame_size / 2));

    // calculate FFT only when fft_in are not all zero
    for (; i < end_nonzero; ++i) {
        const int offset = i * frame_step;

        // apply Hann window (~10% faster)
        for (int j = 0; j < std::min(frame_size, n_samples - offset); j++) {
            fft_in[j] = hann[j] * samples[offset + j];
        }

        // fill the rest with zeros
        if (n_samples - offset < frame_size) {
            std::fill(fft_in.begin() + (n_samples - offset), fft_in.end(), 0.0);
        }

        // FFT
        fft<WHISPER_N_FFT, 1>(fft_in.data(), fft_out.data());

        // Calculate modulus^2 of complex numbers
        // Use pow(fft_out[2 * j + 0], 2) + pow(fft_out[2 * j + 1], 2) causes inference quality problem? Interesting.
        for (int j = 0; j < n_fft; j++) {
            fft_out[j] = (fft_out[2 * j + 0] * fft_out[2 * j + 0] + fft_out[2 * j + 1] * fft_out[2 * j + 1]);
        }

        // Zero-weight products can be skipped only when the spectrum is finite.
        const bool finite = std::all_of(fft_out.begin(), fft_out.begin() + n_fft,
            [](float power) { return std::isfinite(power); });
        for (int j = 0; j < mel.n_mel; j++) {
            const float * weights = filters.data.data() + j * n_fft;
            const auto range = finite ? ranges[j] : mel_filter_range{0, n_fft};
            double sum = 0.0;
            int k = range.begin;
            for (; k < range.end - 3; k += 4) {
                sum += fft_out[k]     * weights[k] +
                       fft_out[k + 1] * weights[k + 1] +
                       fft_out[k + 2] * weights[k + 2] +
                       fft_out[k + 3] * weights[k + 3];
            }
            for (; k < range.end; ++k) {
                sum += fft_out[k] * weights[k];
            }
            sum = log10(std::max(sum, 1e-10));
            mel.data[j * mel.n_len + i] = sum;
        }
    }

    // Otherwise fft_out are all zero
    double sum = log10(1e-10);
    for (; i < end_frame; ++i) {
        for (int j = 0; j < mel.n_mel; j++) {
            mel.data[j * mel.n_len + i] = sum;
        }
    }
}

// ref: https://github.com/openai/whisper/blob/main/whisper/audio.py#L110-L157
static bool log_mel_spectrogram(
        const float * samples,
        const int   n_samples,
        const int   /*sample_rate*/,
        const int   frame_size,
        const int   frame_step,
        const int   n_mel,
        const int   n_threads,
        const whisper_filters & filters,
        const std::vector<mel_filter_range> & ranges,
        const bool   debug,
        whisper_mel & mel,
        const bool   use_fixed_floor = false,
        const double fixed_floor_val = -10.0,
        double *     running_max_io  = nullptr) {
    //const int64_t t_start_us = ggml_time_us();

    // Hann window
    WHISPER_ASSERT(frame_size == WHISPER_N_FFT && "Unsupported frame_size");
    const float * hann = global_cache.hann_window;

    // Calculate the length of padding
    // 阶段5修改：流式模式下不需要30秒的padding，音频已经按1秒切分
    int64_t stage_1_pad = 0;  // 原始：WHISPER_SAMPLE_RATE * 30（30秒padding）
    int64_t stage_2_pad = frame_size / 2;

    // Initialize a vector and copy data from C array to it.
    std::vector<float> samples_padded;
    samples_padded.resize(n_samples + stage_1_pad + stage_2_pad * 2);
    std::copy(samples, samples + n_samples, samples_padded.begin() + stage_2_pad);

    // pad zeros at the end of audio
    std::fill(samples_padded.begin() + n_samples + stage_2_pad, samples_padded.begin() + n_samples + stage_1_pad + 2 * stage_2_pad, 0);

    // reflective pad 200 samples at the beginning of audio
    if (n_samples > stage_2_pad) {
        std::reverse_copy(samples + 1, samples + 1 + stage_2_pad, samples_padded.begin());
    } else {
        std::fill(samples_padded.begin(), samples_padded.begin() + stage_2_pad, 0.0f);
    }

    mel.n_mel     = n_mel;
    // https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/SpectralOps.cpp#L936
    // Calculate number of frames + remove the last frame
    mel.n_len     = (samples_padded.size() - frame_size) / frame_step;
    // Calculate semi-padded sample length to ensure compatibility
    mel.n_len_org = 1 + (n_samples + stage_2_pad - frame_size) / frame_step;
    mel.data.resize(mel.n_mel * mel.n_len);

    {
        std::vector<std::thread> workers(n_threads - 1);
        for (int iw = 0; iw < n_threads - 1; ++iw) {
            workers[iw] = std::thread(
                    log_mel_spectrogram_worker_thread, iw + 1, hann, std::cref(samples_padded),
                    n_samples + stage_2_pad, frame_size, frame_step, n_threads,
                    std::cref(filters), std::cref(ranges), std::ref(mel));
        }

        // main thread
        log_mel_spectrogram_worker_thread(0, hann, samples_padded, n_samples + stage_2_pad, frame_size, frame_step, n_threads, filters, ranges, mel);

        for (int iw = 0; iw < n_threads - 1; ++iw) {
            workers[iw].join();
        }
    }

    // clamping and normalization
    double chunk_max = -1e20;
    for (int i = 0; i < mel.n_mel*mel.n_len; i++) {
        if (mel.data[i] > chunk_max) {
            chunk_max = mel.data[i];
        }
    }

    double floor_val;
    if (running_max_io != nullptr) {
        if (chunk_max > *running_max_io) {
            *running_max_io = chunk_max;
        }
        floor_val = use_fixed_floor ? fixed_floor_val : (*running_max_io - 8.0);
    } else {
        floor_val = use_fixed_floor ? fixed_floor_val : (chunk_max - 8.0);
    }

    for (int i = 0; i < mel.n_mel*mel.n_len; i++) {
        if (mel.data[i] < floor_val) {
            mel.data[i] = floor_val;
        }

        mel.data[i] = (mel.data[i] + 4.0)/4.0;
    }

    // Dump log_mel_spectrogram
    if (debug) {
        std::ofstream outFile("log_mel_spectrogram.json");
        outFile << "[";
        for (uint64_t i = 0; i < mel.data.size() - 1; i++) {
            outFile << mel.data[i] << ", ";
        }
        outFile << mel.data[mel.data.size() - 1] << "]";
        outFile.close();
    }

    return true;
}

static bool preprocess_audio_ex(
        const float * samples,
        size_t n_samples,
        const whisper_filters & filters,
        const std::vector<mel_filter_range> & ranges,
        std::vector<whisper_mel> & output,
        bool use_fixed_floor,
        double fixed_floor_val,
        double * running_max_io) {

    if (n_samples == 0) {
        // empty audio
        return false;
    }

    whisper_mel out_full;
    bool ok = log_mel_spectrogram(
                samples,
                n_samples,
                COMMON_SAMPLE_RATE,
                WHISPER_N_FFT,
                WHISPER_HOP_LENGTH,
                filters.n_mel,
                4, // n_threads
                filters,
                ranges,
                false, // debug
                out_full,
                use_fixed_floor,
                fixed_floor_val,
                running_max_io);
    if (!ok) {
        return false;
    }

    output.push_back(std::move(out_full));

    return true;
}

bool preprocess_audio(
        const float * samples,
        size_t n_samples,
        const whisper_filters & filters,
        std::vector<whisper_mel> & output) {
    if (n_samples == 0) {
        return false;
    }
    const auto ranges = find_mel_filter_ranges(filters.data.data(), filters.n_mel, filters.n_fft);
    return preprocess_audio_ex(samples, n_samples, filters, ranges, output, false, -10.0, nullptr);
}

} // namespace whisper_preprocessor

// from mtmd-helper.cpp (temp)
static bool decode_audio_from_buf(const unsigned char * buf_in, size_t len, int target_sampler_rate, std::vector<float> & pcmf32_mono) {
    ma_result result;
    const int channels = 1;
    ma_decoder_config decoder_config = ma_decoder_config_init(ma_format_f32, channels, target_sampler_rate);
    ma_decoder decoder;

    result = ma_decoder_init_memory(buf_in, len, &decoder_config, &decoder);
    if (result != MA_SUCCESS) {
        return false;
    }

    ma_uint64 frame_count;
    ma_uint64 frames_read;
    result = ma_decoder_get_length_in_pcm_frames(&decoder, &frame_count);
    if (result != MA_SUCCESS) {
        ma_decoder_uninit(&decoder);
        return false;
    }

    pcmf32_mono.resize(frame_count);
    result = ma_decoder_read_pcm_frames(&decoder, pcmf32_mono.data(), frame_count, &frames_read);

    if (result != MA_SUCCESS) {
        ma_decoder_uninit(&decoder);
        return false;
    }

    ma_decoder_uninit(&decoder);
    return true;
}

bool audition_audio_preprocess(
    audition_ctx * ctx,
    const audition_audio_u8 * audio,
    audition_audio_f32 ** out_mel) {
    const unsigned char * audio_data = audio->buf.data();
    size_t audio_data_len = audio->buf.size();

    // ===== 步骤1：解码音频 =====
    std::vector<float> pcm_f32;
    int sample_rate = 16000;
    
    bool decode_ok = decode_audio_from_buf(
        audio_data, 
        audio_data_len, 
        sample_rate, 
        pcm_f32
    );

    if (!decode_ok) {
        LOG_ERR("%s: Failed to decode audio data\n", __func__);
        return false;
    }
    
    LOG_DBG("%s: Decoded audio - sample_rate=%d, n_samples=%zu\n",
            __func__, sample_rate, pcm_f32.size());
    
    // Align audio length to multiples of (2 * pool_step * hop_length) samples
    // so conv2 (stride=2) + AvgPool1d(k=pool_step, s=pool_step) produce exact token counts.
    // For pool_step=5, hop_length=160: CHUNK_SAMPLES = 1600 (100ms @ 16kHz).
    const int pool_step = (ctx && ctx->model.hparams.audio_pool_step > 0) ? ctx->model.hparams.audio_pool_step : 5;
    const size_t CHUNK_SAMPLES = (size_t)WHISPER_HOP_LENGTH * 2 * (size_t)pool_step;
    size_t original_size = pcm_f32.size();

    if (original_size < CHUNK_SAMPLES) {
        pcm_f32.resize(CHUNK_SAMPLES, 0.0f);
        LOG_WRN("%s: Audio too short (%zu samples = %.1fms), padded with silence to %zu samples (%.1fms)\n",
                __func__, original_size, original_size * 1000.0f / sample_rate,
                CHUNK_SAMPLES, CHUNK_SAMPLES * 1000.0f / sample_rate);
    } else if (original_size % CHUNK_SAMPLES != 0) {
        size_t padded_size = ((original_size / CHUNK_SAMPLES) + 1) * CHUNK_SAMPLES;
        pcm_f32.resize(padded_size, 0.0f);
        LOG_WRN("%s: Audio not aligned to %.1fms (%zu samples = %.1fms), padded with silence to %zu samples (%.1fms)\n",
                __func__, CHUNK_SAMPLES * 1000.0f / sample_rate,
                original_size, original_size * 1000.0f / sample_rate,
                padded_size, padded_size * 1000.0f / sample_rate);
    }

    // ===== 步骤2：获取 Mel 滤波器 =====
    if (!ctx || ctx->model.mel_filters.data.empty()) {
        LOG_ERR("%s: Mel filters not available in model\n", __func__);
        return false;
    }

    const auto & filters = ctx->model.mel_filters;
    const auto & ranges = ctx->model.mel_filter_ranges;

    // ===== 步骤3：生成 Mel 频谱 =====
    std::vector<whisper_preprocessor::whisper_mel> mel_spec_chunks;

    bool preprocess_ok = false;
    if (ctx && ctx->streaming_mel_fixed_floor_under_5s) {
        constexpr size_t STREAMING_MEL_DYNAMIC_THRESHOLD_SAMPLES = 5 * COMMON_SAMPLE_RATE; // 80,000 samples (5s @ 16kHz)
        const size_t next_accum_samples = ctx->streaming_mel_accum_samples + original_size;
        const bool use_fixed_floor = next_accum_samples < STREAMING_MEL_DYNAMIC_THRESHOLD_SAMPLES;
        double next_running_max = ctx->streaming_mel_running_max;

        preprocess_ok = whisper_preprocessor::preprocess_audio_ex(
            pcm_f32.data(),
            pcm_f32.size(),
            filters,
            ranges,
            mel_spec_chunks,
            use_fixed_floor,
            -10.0,
            &next_running_max
        );
        if (preprocess_ok) {
            ctx->streaming_mel_accum_samples = next_accum_samples;
            ctx->streaming_mel_running_max = next_running_max;
        }
    } else {
        preprocess_ok = whisper_preprocessor::preprocess_audio_ex(
            pcm_f32.data(), pcm_f32.size(), filters, ranges, mel_spec_chunks, false, -10.0, nullptr);
    }
    
    if (!preprocess_ok || mel_spec_chunks.empty()) {
        LOG_ERR("%s: Failed to generate mel spectrogram\n", __func__);
        return false;
    }
    
    LOG_DBG("%s: Generated %zu mel spectrogram chunk(s)\n",
            __func__, mel_spec_chunks.size());
    
    // ===== 步骤4：封装为 audition_audio_f32 =====
    // 1s -> 100 frames -> 50 tokens -> 1 chunk
    auto & mel_spec = mel_spec_chunks[0];
    
    audition_audio_f32 * mel_f32 = audition_audio_f32_init();
    mel_f32->nx = mel_spec.n_len;   // 时间维度（frames）
    mel_f32->ny = mel_spec.n_mel;   // Mel bins 数量
    mel_f32->buf = std::move(mel_spec.data);  // 移动数据避免拷贝
    
    *out_mel = mel_f32;
    
    LOG_DBG("%s: Mel spectrogram ready - n_len=%d, n_mel=%d, total_size=%zu\n",
            __func__, mel_f32->nx, mel_f32->ny, mel_f32->buf.size());
    
    return true;
}
