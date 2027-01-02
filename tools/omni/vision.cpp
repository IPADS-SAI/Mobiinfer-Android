#include "omni-impl.h"
#include "vision.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#if defined(ENABLE_COREML)
#include "coreml/omni_coreml.h"
#endif

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <sstream>
#include <cinttypes>
#include <limits>
#include <array>
#include <numeric>
#include <functional>


struct omni_logger_state g_omni_logger_state = {GGML_LOG_LEVEL_CONT, omni_log_callback_default, NULL};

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
// vision layers
//
struct vision_hparams {
    int32_t image_size;
    int32_t patch_size;
    int32_t n_embd;
    int32_t n_ff;
    int32_t projection_dim;
    int32_t n_head;
    int32_t n_layer;
    // idefics3
    int32_t preproc_image_size = 0;
    int32_t proj_scale_factor = 0;

    float image_mean[3];
    float image_std[3];

    // for models using dynamic image size, we need to have a smaller image size to warmup
    // otherwise, user will get OOM everytime they load the model
    int32_t warmup_image_size = 0;

    ffn_op_type ffn_op = FFN_GELU;

    float eps = 1e-6;
    float rope_theta = 0.0;

    std::vector<vision_image_size> image_res_candidates; // for llava-uhd style models
    int32_t image_crop_resolution;
    std::unordered_set<int32_t> vision_feature_layer;
    int32_t attn_window_size = 0;
    int32_t n_wa_pattern = 0;
    int32_t spatial_merge_size = 0;

    // legacy;
    int minicpmv_version = 0;
    int32_t minicpmv_query_num = 0;         // MiniCPM-V query number
    int minicpmv_max_slice_nums = 0;
    int32_t insert_layer_id = 0;            // MiniCPM-o 4.6 ViT merger insertion layer
};

struct vision_layer {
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

struct vision_model {
    omni_model_type model_type = MiniCPM_o;
    vision_hparams hparams;

    // embeddings
    ggml_tensor * patch_embeddings = nullptr;
    ggml_tensor * patch_bias = nullptr;
    ggml_tensor * position_embeddings = nullptr;

    ggml_tensor * pre_ln_w = nullptr;
    ggml_tensor * pre_ln_b = nullptr;

    std::vector<vision_layer> layers;

    ggml_tensor * post_ln_w;
    ggml_tensor * post_ln_b;

    ggml_tensor * projection; // TODO: rename it to fc (fully connected layer)
    ggml_tensor * mm_fc_w;
    ggml_tensor * mm_fc_b;
    ggml_tensor * mm_ffn_up_w = nullptr;
    ggml_tensor * mm_ffn_up_b = nullptr;
    ggml_tensor * mm_ffn_down_w = nullptr;
    ggml_tensor * mm_ffn_down_b = nullptr;
    ggml_tensor * mm_input_norm_w = nullptr;
    ggml_tensor * mm_input_norm_b = nullptr;

    // MINICPMV projection
    ggml_tensor * mm_model_pos_embed_k = nullptr;
    ggml_tensor * mm_model_query = nullptr;
    ggml_tensor * mm_model_proj = nullptr;
    ggml_tensor * mm_model_kv_proj = nullptr;
    ggml_tensor * mm_model_attn_q_w = nullptr;
    ggml_tensor * mm_model_attn_q_b = nullptr;
    ggml_tensor * mm_model_attn_k_w = nullptr;
    ggml_tensor * mm_model_attn_k_b = nullptr;
    ggml_tensor * mm_model_attn_v_w = nullptr;
    ggml_tensor * mm_model_attn_v_b = nullptr;
    ggml_tensor * mm_model_attn_o_w = nullptr;
    ggml_tensor * mm_model_attn_o_b = nullptr;
    ggml_tensor * mm_model_ln_q_w = nullptr;
    ggml_tensor * mm_model_ln_q_b = nullptr;
    ggml_tensor * mm_model_ln_kv_w = nullptr;
    ggml_tensor * mm_model_ln_kv_b = nullptr;
    ggml_tensor * mm_model_ln_post_w = nullptr;
    ggml_tensor * mm_model_ln_post_b = nullptr;

    // MiniCPM-o 4.6 ViT merger (ported from MiniCPM-V 4.6 vision tower)
    ggml_tensor * vit_merger_ln1_w     = nullptr;
    ggml_tensor * vit_merger_ln1_b     = nullptr;
    ggml_tensor * vit_merger_attn_q_w  = nullptr;
    ggml_tensor * vit_merger_attn_q_b  = nullptr;
    ggml_tensor * vit_merger_attn_k_w  = nullptr;
    ggml_tensor * vit_merger_attn_k_b  = nullptr;
    ggml_tensor * vit_merger_attn_v_w  = nullptr;
    ggml_tensor * vit_merger_attn_v_b  = nullptr;
    ggml_tensor * vit_merger_attn_o_w  = nullptr;
    ggml_tensor * vit_merger_attn_o_b  = nullptr;
    ggml_tensor * vit_merger_ds_ln_w   = nullptr;
    ggml_tensor * vit_merger_ds_ln_b   = nullptr;
    ggml_tensor * vit_merger_ds_up_w   = nullptr;
    ggml_tensor * vit_merger_ds_up_b   = nullptr;
    ggml_tensor * vit_merger_ds_down_w = nullptr;
    ggml_tensor * vit_merger_ds_down_b = nullptr;

};

struct vision_overview_pool {
    std::mutex mutex;
    std::vector<vision_image_f32_ptr> entries;
};

vision_image_f32_batch::~vision_image_f32_batch() {
    if (entries.size() == 1 && entries[0]) {
        if (auto pool = overview_pool.lock()) {
            std::lock_guard<std::mutex> lock(pool->mutex);
            if (pool->entries.empty()) {
                pool->entries.swap(entries);
            }
        }
    }
}

struct vision_ctx {
    vision_model model;

    gguf_context_ptr ctx_gguf;
    ggml_context_ptr ctx_data;

    std::vector<uint8_t> buf_compute_meta;
    std::array<std::array<float, 256>, 3> pixel_values;
    std::shared_ptr<vision_overview_pool> overview_pool = std::make_shared<vision_overview_pool>();

    // Serialize reuse of the graph and host staging within this context.
    std::mutex encode_mtx;
    std::vector<float> planar_input;

    std::vector<ggml_backend_t> backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_buffer_ptr buf;

    int max_nodes = 8192;
    
    // 🔧 [高清模式] 运行时覆盖 max_slice_nums，-1 表示使用模型默认值
    int max_slice_nums_override = -1;

    // 🔧 [batch encode 开关] 是否对多个尺寸相同的 slice 启用批量编码优化。
    // 默认 false（关闭）—— 该优化只在大图/高清高刷等 slice 数较多时收益明显，
    // 并非通用场景，因此需要显式开启。
    bool batch_encode = false;

    // CoreML / ANE model path
    std::string coreml_model_path;

    // Optional shared mutex serializing accelerator ops when sharing HTP0 with ctx_llama
    std::mutex * compute_mtx = nullptr;

    // Optional cooperative shared-HTP arbiter hooks (replaces compute_mtx when active)
    vision_htp_yield_hooks htp_yield{};

    mutable std::mutex lock_wait_mtx;
    vision_lock_wait_stats lock_wait_stats{};

    // Auto-probed Flash Attention support on active backend (e.g. Hexagon HTP0 / Vulkan0)
    bool use_flash_attn = false;

    // One allocated shape per context. The model, backend and Flash Attention mode
    // are fixed after init, and patch count is derived from nx and ny.
    struct cached_graph_state {
        ggml_cgraph * graph = nullptr;
        ggml_tensor * pixels = nullptr;
        int nx = 0;
        int ny = 0;
        int batch_size = 0;
        std::vector<const ggml_tensor *> yield_nodes;
    } graph_cache;

    ggml_backend_ptr backend_cpu_owner;
    ggml_backend_ptr backend_owner;
    ggml_backend_sched_ptr sched;

    // for debugging
    bool debug_graph = false;
    std::vector<ggml_tensor *> debug_print_tensors;

    vision_ctx(vision_context_params & ctx_params) {
        debug_graph = std::getenv("Omni_DEBUG_GRAPH") != nullptr;
        auto has_prefix = [](const char * name, const char * prefix) {
            return name != nullptr && std::strncmp(name, prefix, std::strlen(prefix)) == 0;
        };
        std::mutex * htp_mtx = ctx_params.compute_mtx;
        std::mutex * vk_mtx = ctx_params.vulkan_mtx;
        const bool allow_htp = ctx_params.allow_htp_shared && (htp_mtx != nullptr);
        if (ctx_params.allow_htp_shared && htp_mtx == nullptr) {
            LOG_WRN("%s: allow_htp_shared requested without compute_mtx; keeping HTP isolated\n", __func__);
        }

        backend_cpu_owner.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        backend_cpu = backend_cpu_owner.get();
        if (!backend_cpu) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        if (ctx_params.init_device) {
            std::unique_lock<std::mutex> lock;
            const char * dev_name = ggml_backend_dev_name(ctx_params.init_device);
            if (has_prefix(dev_name, "HTP")) {
                if (!allow_htp) {
                    throw std::runtime_error("pinned HTP Vision device requires shared compute mutex");
                }
                lock = std::unique_lock<std::mutex>(*htp_mtx);
            } else if (has_prefix(dev_name, "Vulkan") && vk_mtx != nullptr) {
                lock = std::unique_lock<std::mutex>(*vk_mtx);
            }
            backend = ggml_backend_dev_init(ctx_params.init_device, nullptr);
            if (!backend) {
                throw std::runtime_error("failed to initialize pinned Vision device");
            }
        } else if (ctx_params.use_gpu) {
            auto backend_name = std::getenv("Omni_BACKEND_DEVICE");
            if (backend_name != nullptr && backend_name[0] != '\0') {
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                const char * dev_name = dev ? ggml_backend_dev_name(dev) : nullptr;
                if (has_prefix(dev_name, "HTP") && !allow_htp) {
                    LOG_WRN("%s: refusing Hexagon device %s for encoder isolation\n", __func__, dev_name);
                } else if (dev) {
                    std::unique_lock<std::mutex> lk;
                    if (htp_mtx != nullptr && has_prefix(dev_name, "HTP")) {
                        lk = std::unique_lock<std::mutex>(*htp_mtx);
                    } else if (vk_mtx != nullptr && has_prefix(dev_name, "Vulkan")) {
                        lk = std::unique_lock<std::mutex>(*vk_mtx);
                    }
                    backend = ggml_backend_dev_init(dev, nullptr);
                }
                if (!backend) {
                    LOG_WRN("%s: Warning: Failed to initialize \"%s\" backend, falling back to default GPU backend\n", __func__, backend_name);
                }
            }
            if (!backend && allow_htp) {
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                    if (!dev) {
                        continue;
                    }
                    const char * dev_name = ggml_backend_dev_name(dev);
                    if (has_prefix(dev_name, "HTP")) {
                        std::lock_guard<std::mutex> lk(*htp_mtx);
                        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
                        if (b) {
                            LOG_INF("%s: sharing %s for vision backend (serialized via shared compute_mtx)\n",
                                    __func__, dev_name);
                            backend = b;
                            break;
                        }
                    }
                }
            }
            if (!backend) {
                // Enumerate devices explicitly and skip Qualcomm Hexagon HTP* devices
                // (which report GGML_BACKEND_DEVICE_TYPE_GPU) so vision does not collide
                // with the LLM's HTP0 session on Snapdragon Android; falls back to Vulkan or CPU.
                auto init_non_htp_by_type = [&](enum ggml_backend_dev_type target_type) -> ggml_backend_t {
                    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                        if (!dev || ggml_backend_dev_type(dev) != target_type) {
                            continue;
                        }
                        const char * dev_name = ggml_backend_dev_name(dev);
                        if (has_prefix(dev_name, "HTP")) {
                            LOG_INF("%s: skipping %s for vision backend (avoiding HTP collision with LLM)\n",
                                    __func__, dev_name);
                            continue;
                        }
                        std::unique_lock<std::mutex> lk;
                        if (vk_mtx != nullptr && has_prefix(dev_name, "Vulkan")) {
                            lk = std::unique_lock<std::mutex>(*vk_mtx);
                        }
                        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
                        if (b) {
                            return b;
                        }
                    }
                    return nullptr;
                };
                backend = init_non_htp_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                if (!backend) {
                    backend = init_non_htp_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
                }
            }
        }

        backend_owner.reset(backend);
        if (backend) {
            const char * bname = ggml_backend_name(backend);
            if (has_prefix(bname, "CPU")) {
                compute_mtx = nullptr;
            } else if (has_prefix(bname, "HTP")) {
                compute_mtx = htp_mtx;
            } else if (has_prefix(bname, "Vulkan")) {
                if (vk_mtx != nullptr) {
                    compute_mtx = vk_mtx;
                    LOG_INF("%s: sharing %s for vision backend (serialized via vulkan_mtx)\n",
                            __func__, bname);
                } else if (!ctx_params.allow_htp_shared && htp_mtx != nullptr) {
                    compute_mtx = htp_mtx;
                    LOG_INF("%s: sharing %s for vision backend (serialized via compute_mtx)\n",
                            __func__, bname);
                } else {
                    compute_mtx = nullptr;
                }
            } else {
                compute_mtx = !ctx_params.allow_htp_shared ? htp_mtx : nullptr;
            }
            LOG_INF("%s: vision using %s backend\n", __func__, bname);
            backend_ptrs.push_back(backend);
            backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
        } else {
            backend = backend_cpu;
            compute_mtx = nullptr;
            LOG_INF("%s: vision using CPU backend\n", __func__);
        }

        backend_ptrs.push_back(backend_cpu);
        backend_buft.push_back(ggml_backend_get_default_buffer_type(backend_cpu));

        sched.reset(
            ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), 8192, false, true)
        );
        if (!sched) {
            throw std::runtime_error("failed to initialize vision scheduler");
        }
    }

    ~vision_ctx() {
        std::unique_lock<std::mutex> lk;
        if (compute_mtx != nullptr) {
            lk = std::unique_lock<std::mutex>(*compute_mtx);
        }
        sched.reset();
        buf.reset();
        backend_owner.reset();
        backend_cpu_owner.reset();
    }

    // this function is added so that we don't change too much of the existing code
    omni_model_type model_type() const {
        return model.model_type;
    }
};

static bool is_minicpm_o_merger_vision(const vision_model & model) {
    return model.model_type == MiniCPM_o_4_6 || model.model_type == MiniCPM_o_5;
}

struct vision_graph {
    vision_ctx * ctx;
    const vision_model & model;
    const vision_hparams & hparams;

    const vision_image_f32 & img; // reference image (all batched images must share dimensions)
    const int batch_size;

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

    ggml_context_ptr ctx0_ptr;
    ggml_context * ctx0;
    ggml_cgraph * gf;

    vision_graph(vision_ctx * ctx, const vision_image_f32 & img, int batch_size = 1) :
            ctx(ctx),
            model(ctx->model),
            hparams(model.hparams),
            img(img),
            batch_size(batch_size),
            patch_size(hparams.patch_size),
            n_patches_x(img.nx / patch_size),
            n_patches_y(img.ny / patch_size),
            n_patches(n_patches_x * n_patches_y),
            n_embd(hparams.n_embd),
            n_head(hparams.n_head),
            d_head(n_embd / n_head),
            n_layer(hparams.n_layer),
            eps(hparams.eps),
            kq_scale(1.0f / sqrtf((float)d_head)) {
        struct ggml_init_params params = {
            /*.mem_size   =*/ ctx->buf_compute_meta.size(),
            /*.mem_buffer =*/ ctx->buf_compute_meta.data(),
            /*.no_alloc   =*/ true,
        };
        ctx0_ptr.reset(ggml_init(params));
        ctx0 = ctx0_ptr.get();
        gf = ggml_new_graph_custom(ctx0, ctx->max_nodes, false);
    }

    ggml_cgraph * build_minicpmv() {
        const int n_pos = n_patches;

        // position embeddings for the projector (not for ViT)
        // keep as [n_output_dim, n_pos, 1] even for batch>1, ggml_add broadcasts
        int n_output_dim = vision_n_mmproj_embd(ctx);
        if (n_output_dim <= 0) {
            LOG_ERR("%s: invalid vision projector output dim %d\n", __func__, n_output_dim);
            return nullptr;
        }
        ggml_tensor * pos_embed = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_output_dim, n_pos, 1);
        ggml_set_name(pos_embed, "pos_embed");
        ggml_set_input(pos_embed);
        ggml_set_output(pos_embed);

        // for selecting learned pos embd, used by ViT
        struct ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
        ggml_set_name(positions, "positions");
        ggml_set_input(positions);
        ggml_set_output(positions);

        ggml_tensor * learned_pos_embd = ggml_get_rows(ctx0, model.position_embeddings, positions);

        ggml_tensor * inp = build_inp();
        ggml_tensor * embeddings = build_vit(
                                inp, n_patches,
                                NORM_TYPE_NORMAL,
                                hparams.ffn_op,
                                learned_pos_embd,
                                nullptr);
        // embeddings shape: [n_embd, n_patches] (batch=1) or [n_embd, n_patches, batch_size] (batch>1)

        // resampler projector (it is just another transformer)

        ggml_tensor * q = model.mm_model_query;
        ggml_tensor * v = ggml_mul_mat(ctx0, model.mm_model_kv_proj, embeddings);

        // norm
        q = build_norm(q, model.mm_model_ln_q_w, model.mm_model_ln_q_b, NORM_TYPE_NORMAL, eps, -1);
        v = build_norm(v, model.mm_model_ln_kv_w, model.mm_model_ln_kv_b, NORM_TYPE_NORMAL, eps, -1);

        // k = v + pos_embed (pos_embed broadcasts over batch dim)
        ggml_tensor * k = ggml_add(ctx0, v, pos_embed);

        // attention
        {
            int n_embd = vision_n_mmproj_embd(ctx);
            const int d_head = 128;
            int n_head = n_embd/d_head;
            if (n_head <= 0) {
                LOG_ERR("%s: invalid vision resampler head count (n_embd=%d)\n", __func__, n_embd);
                return nullptr;
            }
            int num_query = ctx->model.hparams.minicpmv_query_num;
            ggml_tensor * Q = ggml_add(ctx0,
                ggml_mul_mat(ctx0, model.mm_model_attn_q_w, q),
                model.mm_model_attn_q_b);
            ggml_tensor * K = ggml_add(ctx0,
                ggml_mul_mat(ctx0, model.mm_model_attn_k_w, k),
                model.mm_model_attn_k_b);
            ggml_tensor * V = ggml_add(ctx0,
                ggml_mul_mat(ctx0, model.mm_model_attn_v_w, v),
                model.mm_model_attn_v_b);

            Q = ggml_reshape_3d(ctx0, Q, d_head, n_head, num_query);
            if (batch_size > 1) {
                K = ggml_reshape_4d(ctx0, K, d_head, n_head, n_pos, batch_size);
                V = ggml_reshape_4d(ctx0, V, d_head, n_head, n_pos, batch_size);
                // Q has no batch dim (shared query), expand via repeat for mul_mat broadcast compatibility
                ggml_tensor * Q_target = ggml_new_tensor_4d(ctx0, Q->type, d_head, n_head, num_query, batch_size);
                Q = ggml_repeat(ctx0, Q, Q_target);
            } else {
                K = ggml_reshape_3d(ctx0, K, d_head, n_head, n_pos);
                V = ggml_reshape_3d(ctx0, V, d_head, n_head, n_pos);
            }

            cb(Q, "resampler_Q", -1);
            cb(K, "resampler_K", -1);
            cb(V, "resampler_V", -1);

            const float resampler_kq_scale = 1.0f / sqrtf((float)d_head);  

            embeddings = build_attn(
                model.mm_model_attn_o_w,
                model.mm_model_attn_o_b,
                Q, K, V, nullptr, resampler_kq_scale, -1);
            cb(embeddings, "resampler_attn_out", -1);
        }
        // layernorm
        embeddings = build_norm(embeddings, model.mm_model_ln_post_w, model.mm_model_ln_post_b, NORM_TYPE_NORMAL, eps, -1);

        // projection
        embeddings = ggml_mul_mat(ctx0, model.mm_model_proj, embeddings);

        // build the graph
        ggml_build_forward_expand(gf, embeddings);

        return gf;
    }

    // ViT graph for MiniCPM-o 4.6 / MiniCPM-o 5.5 (minicpmv4_6 / minicpmv4_7):
    // - 16x mode (proj_scale_factor == 4): SigLIP ViT layers 0..insert_layer_id ->
    //   inserted 2x2 window-attention merger -> remaining ViT layers -> post_ln ->
    //   final 2x2 downsample MLP (GELU_ERF). Output grid = (H_p / 4, W_p / 4).
    // - 4x mode (proj_scale_factor == 2): all ViT layers at full resolution ->
    //   post_ln -> final 2x2 downsample MLP (GELU_ERF). Output grid = (H_p / 2, W_p / 2).
    // Matches clip_graph_minicpmv4_7::build in tools/mtmd/models/minicpmv.cpp.
    std::vector<std::pair<const ggml_tensor *, double>> stage_candidates;
    double stage_tail_weight = 0.0;

    void select_yield_nodes(std::vector<const ggml_tensor *> * out_yield_nodes) const {
        if (!out_yield_nodes) {
            return;
        }
        out_yield_nodes->clear();
        if (stage_candidates.empty()) {
            return;
        }
        const int max_possible_stages = (int) stage_candidates.size() + 1;
        const int target_stages = ctx->htp_yield.max_stages > 0
            ? std::max(1, std::min(ctx->htp_yield.max_stages, max_possible_stages))
            : vision_parse_htp_stages_env(std::getenv("OMNI_VISION_HTP_STAGES"), max_possible_stages);
        if (target_stages <= 1) {
            return;
        }

        double total_work = stage_tail_weight;
        std::vector<double> prefix_work(stage_candidates.size(), 0.0);
        for (size_t i = 0; i < stage_candidates.size(); ++i) {
            total_work += stage_candidates[i].second;
            prefix_work[i] = total_work - stage_tail_weight;
        }
        if (total_work <= 0.0) {
            return;
        }

        out_yield_nodes->reserve((size_t) (target_stages - 1));
        int last_idx = -1;
        const int n_cand = (int) stage_candidates.size();
        for (int k = 1; k < target_stages; ++k) {
            const double target_w = total_work * (double) k / (double) target_stages;
            int idx = last_idx + 1;
            const int max_idx = n_cand - (target_stages - k);
            if (idx > max_idx) {
                break;
            }
            while (idx < max_idx && prefix_work[(size_t) idx] < target_w) {
                ++idx;
            }
            if (idx > last_idx + 1) {
                const double d_cur  = std::fabs(prefix_work[(size_t) idx] - target_w);
                const double d_prev = std::fabs(prefix_work[(size_t) (idx - 1)] - target_w);
                if (d_prev < d_cur) {
                    --idx;
                }
            }
            out_yield_nodes->push_back(stage_candidates[(size_t) idx].first);
            last_idx = idx;
        }
    }

    ggml_cgraph * build_minicpm_o_4_7() {
        const int scale_factor = hparams.proj_scale_factor > 0 ? hparams.proj_scale_factor : 4;
        const bool is_4x       = (scale_factor == 2);
        if (scale_factor != 2 && scale_factor != 4) {
            LOG_ERR("%s: unsupported merger scale_factor=%d\n", __func__, scale_factor);
            return nullptr;
        }
        if (n_patches_x <= 0 || n_patches_y <= 0 ||
            (n_patches_x % scale_factor) != 0 || (n_patches_y % scale_factor) != 0) {
            LOG_ERR("%s: patch grid %dx%d is not divisible by merger scale_factor=%d\n",
                    __func__, n_patches_x, n_patches_y, scale_factor);
            return nullptr;
        }

        const int n_pos  = n_patches;
        const int half_h = n_patches_y / 2;
        const int half_w = n_patches_x / 2;
        const int n_ds   = half_h * half_w;
        const int n_out  = is_4x ? n_ds : (half_h / 2) * (half_w / 2);

        auto add_i32_input = [&](const char * name, int n) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
            ggml_set_name(t, name);
            ggml_set_input(t);
            ggml_set_output(t);
            return t;
        };

        // position indices for ViT learned positional embeddings
        ggml_tensor * positions = add_i32_input("positions", n_pos);
        ggml_tensor * learned_pos_embd = ggml_get_rows(ctx0, model.position_embeddings, positions);

        ggml_tensor * vit_merger_window_idx     = nullptr;
        ggml_tensor * vit_merger_inv_window_idx = nullptr;
        ggml_tensor * vit_merger_window_mask    = nullptr;
        ggml_tensor * vit_merger_ds_idx_0       = nullptr;
        ggml_tensor * vit_merger_ds_idx_1       = nullptr;
        ggml_tensor * vit_merger_ds_idx_2       = nullptr;
        ggml_tensor * vit_merger_ds_idx_3       = nullptr;

        if (!is_4x) {
            // ViT merger window reorder indices + block-diagonal mask
            // (mask layout follows qwen2vl: -inf except for 4x4 blocks on the diagonal,
            // so each window-major group of 4 tokens only attends to itself)
            vit_merger_window_idx     = add_i32_input("vit_merger_window_idx", n_pos);
            vit_merger_inv_window_idx = add_i32_input("vit_merger_inv_window_idx", n_pos);
            vit_merger_window_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pos, n_pos);
            ggml_set_name(vit_merger_window_mask, "vit_merger_window_mask");
            ggml_set_input(vit_merger_window_mask);
            ggml_set_output(vit_merger_window_mask);

            // ViT merger 2x2 downsample gather indices
            vit_merger_ds_idx_0 = add_i32_input("vit_merger_ds_idx_0", n_ds);
            vit_merger_ds_idx_1 = add_i32_input("vit_merger_ds_idx_1", n_ds);
            vit_merger_ds_idx_2 = add_i32_input("vit_merger_ds_idx_2", n_ds);
            vit_merger_ds_idx_3 = add_i32_input("vit_merger_ds_idx_3", n_ds);
        }

        // final merger 2x2 downsample gather indices
        ggml_tensor * merger_ds_idx_0 = add_i32_input("merger_ds_idx_0", n_out);
        ggml_tensor * merger_ds_idx_1 = add_i32_input("merger_ds_idx_1", n_out);
        ggml_tensor * merger_ds_idx_2 = add_i32_input("merger_ds_idx_2", n_out);
        ggml_tensor * merger_ds_idx_3 = add_i32_input("merger_ds_idx_3", n_out);

        // patch embedding + positional embedding
        ggml_tensor * inp = build_inp();
        inp = ggml_add(ctx0, inp, learned_pos_embd);
        cb(inp, "pos_embed", -1);

        ggml_tensor * inpL = inp;
        if (model.pre_ln_w) {
            inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, NORM_TYPE_NORMAL, eps, -1);
            cb(inpL, "pre_ln", -1);
        }

        auto build_vit_layers = [&](ggml_tensor * input, int il_begin, int il_end, int64_t n_pos_layer) {
            for (int il = il_begin; il < il_end; il++) {
                auto & layer = model.layers[il];
                ggml_tensor * cur = input;

                cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
                cb(cur, "layer_inp_normed", il);

                {
                    ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
                    if (layer.q_b) {
                        Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                    }
                    ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
                    if (layer.k_b) {
                        Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                    }
                    ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
                    if (layer.v_b) {
                        Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                    }

                    Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos_layer);
                    Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos_layer);
                    Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos_layer);
                    cb(Qcur, "Qcur", il);
                    cb(Kcur, "Kcur", il);
                    cb(Vcur, "Vcur", il);

                    cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                    cb(cur, "attn_out", il);
                }

                if (layer.ls_1_w) {
                    cur = ggml_mul(ctx0, cur, layer.ls_1_w);
                    cb(cur, "attn_out_scaled", il);
                }
                cur = ggml_add(ctx0, cur, input);
                input = cur;
                cb(cur, "ffn_inp", il);

                cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
                cb(cur, "ffn_inp_normed", il);

                cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b,
                                layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
                cb(cur, "ffn_out", il);

                if (layer.ls_2_w) {
                    cur = ggml_mul(ctx0, cur, layer.ls_2_w);
                    cb(cur, "ffn_out_scaled", il);
                }
                input = ggml_add(ctx0, input, cur);
                cb(input, "layer_out", il);
                stage_candidates.push_back({ input, (double) n_pos_layer });
            }
            return input;
        };

        if (!is_4x) {
            const int insert_lid = hparams.insert_layer_id;
            if (insert_lid < 0 || insert_lid >= n_layer) {
                LOG_ERR("%s: invalid merger insert_layer_id=%d for n_layer=%d\n",
                        __func__, insert_lid, n_layer);
                return nullptr;
            }

            inpL = build_vit_layers(inpL, 0, insert_lid + 1, n_pos);

            // ViT merger: window self-attention
            {
                ggml_tensor * residual = inpL;
                ggml_tensor * cur = build_norm(inpL,
                    model.vit_merger_ln1_w, model.vit_merger_ln1_b,
                    NORM_TYPE_NORMAL, eps, -1);
                cb(cur, "vit_merger_attn_inp_normed", -1);

                cur = ggml_get_rows(ctx0, cur, vit_merger_window_idx);
                cb(cur, "vit_merger_window_reorder", -1);

                ggml_tensor * Qcur = ggml_mul_mat(ctx0, model.vit_merger_attn_q_w, cur);
                if (model.vit_merger_attn_q_b) {
                    Qcur = ggml_add(ctx0, Qcur, model.vit_merger_attn_q_b);
                }
                ggml_tensor * Kcur = ggml_mul_mat(ctx0, model.vit_merger_attn_k_w, cur);
                if (model.vit_merger_attn_k_b) {
                    Kcur = ggml_add(ctx0, Kcur, model.vit_merger_attn_k_b);
                }
                ggml_tensor * Vcur = ggml_mul_mat(ctx0, model.vit_merger_attn_v_w, cur);
                if (model.vit_merger_attn_v_b) {
                    Vcur = ggml_add(ctx0, Vcur, model.vit_merger_attn_v_b);
                }

                Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
                Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
                Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
                cb(Qcur, "vit_merger_Qcur", -1);
                cb(Kcur, "vit_merger_Kcur", -1);
                cb(Vcur, "vit_merger_Vcur", -1);

                cur = build_attn(model.vit_merger_attn_o_w, model.vit_merger_attn_o_b,
                                 Qcur, Kcur, Vcur, vit_merger_window_mask, kq_scale, -1);
                cb(cur, "vit_merger_attn_out", -1);

                cur = ggml_get_rows(ctx0, cur, vit_merger_inv_window_idx);
                inpL = ggml_add(ctx0, cur, residual);
                cb(inpL, "vit_merger_attn_residual", -1);
            }

            // ViT merger: 2x2 spatial downsample + MLP (4 tokens -> 1)
            {
                ggml_tensor * p0 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_0);
                ggml_tensor * p1 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_1);
                ggml_tensor * p2 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_2);
                ggml_tensor * p3 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_3);

                ggml_tensor * mean_res = ggml_add(ctx0, p0, p1);
                mean_res = ggml_add(ctx0, mean_res, p2);
                mean_res = ggml_add(ctx0, mean_res, p3);
                mean_res = ggml_scale(ctx0, mean_res, 0.25f);
                cb(mean_res, "vit_merger_ds_mean_res", -1);

                ggml_tensor * cat = ggml_concat(ctx0, p0, p1, 0);
                cat = ggml_concat(ctx0, cat, p2, 0);
                cat = ggml_concat(ctx0, cat, p3, 0);

                ggml_tensor * cur = build_norm(cat,
                    model.vit_merger_ds_ln_w, model.vit_merger_ds_ln_b,
                    NORM_TYPE_NORMAL, eps, -1);
                cb(cur, "vit_merger_ds_normed", -1);

                // ViTWindowAttentionMerger downsample MLP uses gelu_pytorch_tanh (FFN_GELU)
                cur = build_ffn(cur,
                    model.vit_merger_ds_up_w,   model.vit_merger_ds_up_b,
                    nullptr, nullptr,
                    model.vit_merger_ds_down_w, model.vit_merger_ds_down_b,
                    FFN_GELU, -1);
                cb(cur, "vit_merger_ds_mlp_out", -1);

                inpL = ggml_add(ctx0, cur, mean_res);
                cb(inpL, "vit_merger_ds_out", -1);
                stage_candidates.push_back({ inpL, 1.15 * (double) n_pos });
            }

            inpL = build_vit_layers(inpL, insert_lid + 1, n_layer, n_ds);
        } else {
            // 4x mode: skip ViT merger and run all ViT layers at full patch resolution
            inpL = build_vit_layers(inpL, 0, n_layer, n_pos);
        }
        stage_tail_weight = 1.5 * (double) (is_4x ? n_pos : n_ds);

        if (model.post_ln_w) {
            inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
            cb(inpL, "post_ln", -1);
        }

        // Final Merger (DownsampleMLP): 2x2 spatial merge -> projector embedding
        {
            ggml_tensor * p0 = ggml_get_rows(ctx0, inpL, merger_ds_idx_0);
            ggml_tensor * p1 = ggml_get_rows(ctx0, inpL, merger_ds_idx_1);
            ggml_tensor * p2 = ggml_get_rows(ctx0, inpL, merger_ds_idx_2);
            ggml_tensor * p3 = ggml_get_rows(ctx0, inpL, merger_ds_idx_3);

            ggml_tensor * cat = ggml_concat(ctx0, p0, p1, 0);
            cat = ggml_concat(ctx0, cat, p2, 0);
            cat = ggml_concat(ctx0, cat, p3, 0);

            ggml_tensor * cur = build_norm(cat,
                model.mm_input_norm_w, model.mm_input_norm_b,
                NORM_TYPE_NORMAL, eps, -1);
            cb(cur, "merger_normed", -1);

            // DownsampleMLP uses nn.GELU() (erf-based, FFN_GELU_ERF)
            cur = build_ffn(cur,
                model.mm_ffn_up_w,   model.mm_ffn_up_b,
                nullptr, nullptr,
                model.mm_ffn_down_w, model.mm_ffn_down_b,
                FFN_GELU_ERF, -1);
            cb(cur, "merger_out", -1);

            inpL = cur;
        }

        ggml_build_forward_expand(gf, inpL);
        return gf;
    }

private:
    //
    // utility functions
    //

    void cb(ggml_tensor * cur0, const char * name, int il) const {
        if (ctx->debug_graph) {
            ggml_tensor * cur = ggml_cpy(ctx0, cur0, ggml_dup_tensor(ctx0, cur0));
            std::string cur_name = il >= 0 ? std::string(name) + "_" + std::to_string(il) : name;
            ggml_set_name(cur, cur_name.c_str());
            ggml_set_output(cur);
            ggml_build_forward_expand(gf, cur);
            ctx->debug_print_tensors.push_back(cur);
        }
    }

    // build vision transformer (ViT) cgraph
    // this function should cover most of the models
    // if your model has specific features, you should probably duplicate this function
    ggml_tensor * build_vit(
                ggml_tensor * inp,
                int64_t n_pos,
                norm_type norm_t,
                ffn_op_type ffn_t,
                ggml_tensor * learned_pos_embd,
                std::function<ggml_tensor *(ggml_tensor *, const vision_layer &)> add_pos
            ) {
        if (learned_pos_embd) {
            inp = ggml_add(ctx0, inp, learned_pos_embd);
            cb(inp, "pos_embed", -1);
        }

        ggml_tensor * inpL = inp;

        // pre-layernorm
        if (model.pre_ln_w) {
            inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
            cb(inpL, "pre_ln", -1);
        }

        // loop over layers
        for (int il = 0; il < n_layer; il++) {
            auto & layer = model.layers[il];
            ggml_tensor * cur = inpL; // inpL = residual, cur = hidden_states

            // layernorm1
            cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
            cb(cur, "layer_inp_normed", il);

            // self-attention
            {
                ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                }

                ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                }

                ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                }

                if (layer.q_norm) {
                    Qcur = build_norm(Qcur, layer.q_norm, NULL, norm_t, eps, il);
                    cb(Qcur, "Qcur_norm", il);
                }

                if (layer.k_norm) {
                    Kcur = build_norm(Kcur, layer.k_norm, NULL, norm_t, eps, il);
                    cb(Kcur, "Kcur_norm", il);
                }

                if (batch_size > 1) {
                    Qcur = ggml_reshape_4d(ctx0, Qcur, d_head, n_head, n_pos, batch_size);
                    Kcur = ggml_reshape_4d(ctx0, Kcur, d_head, n_head, n_pos, batch_size);
                    Vcur = ggml_reshape_4d(ctx0, Vcur, d_head, n_head, n_pos, batch_size);
                } else {
                    Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
                    Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
                    Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
                }

                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                if (add_pos) {
                    Qcur = add_pos(Qcur, layer);
                    Kcur = add_pos(Kcur, layer);
                    cb(Qcur, "Qcur_pos", il);
                    cb(Kcur, "Kcur_pos", il);
                }

                cur = build_attn(layer.o_w, layer.o_b,
                    Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                cb(cur, "attn_out", il);
            }

            if (layer.ls_1_w) {
                cur = ggml_mul(ctx0, cur, layer.ls_1_w);
                cb(cur, "attn_out_scaled", il);
            }

            // re-add the layer input, e.g., residual
            cur = ggml_add(ctx0, cur, inpL);

            inpL = cur; // inpL = residual, cur = hidden_states

            cb(cur, "ffn_inp", il);

            // layernorm2
            cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
            cb(cur, "ffn_inp_normed", il);

            // ffn
            cur = build_ffn(cur,
                layer.ff_up_w, layer.ff_up_b,
                layer.ff_gate_w, layer.ff_gate_b,
                layer.ff_down_w, layer.ff_down_b,
                ffn_t, il);

            cb(cur, "ffn_out", il);

            if (layer.ls_2_w) {
                cur = ggml_mul(ctx0, cur, layer.ls_2_w);
                cb(cur, "ffn_out_scaled", il);
            }

            // residual 2
            cur = ggml_add(ctx0, inpL, cur);
            cb(cur, "layer_out", il);

            inpL = cur;
            stage_candidates.push_back({ inpL, (double) n_pos });
        }
        stage_tail_weight = 0.5 * (double) n_pos;

        // post-layernorm
        if (model.post_ln_w) {
            inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, -1);
        }
        return inpL;
    }

    // build the input after conv2d (inp_raw --> patches)
    // returns tensor with shape [n_embd, n_patches] (batch=1) or [n_embd, n_patches, batch_size] (batch>1)
    ggml_tensor * build_inp() {
        ggml_tensor * inp_raw = build_inp_raw();
        ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        if (batch_size > 1) {
            inp = ggml_reshape_3d(ctx0, inp, n_patches, n_embd, batch_size);
        } else {
            inp = ggml_reshape_2d(ctx0, inp, n_patches, n_embd);
        }
        inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
        if (model.patch_bias) {
            inp = ggml_add(ctx0, inp, model.patch_bias);
            cb(inp, "patch_bias", -1);
        }
        return inp;
    }

    ggml_tensor * build_inp_raw(int channels = 3) {
        ggml_tensor * inp_raw;
        if (batch_size > 1) {
            inp_raw = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img.nx, img.ny, channels, batch_size);
        } else {
            inp_raw = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, img.nx, img.ny, channels);
        }
        ggml_set_name(inp_raw, "inp_raw");
        ggml_set_input(inp_raw);
        return inp_raw;
    }

    ggml_tensor * build_norm(
            ggml_tensor * cur,
            ggml_tensor * mw,
            ggml_tensor * mb,
            norm_type type,
            float norm_eps,
            int il) const {

        cur = type == NORM_TYPE_RMS
            ? ggml_rms_norm(ctx0, cur, norm_eps)
            : ggml_norm(ctx0, cur, norm_eps);

        if (mw || mb) {
            cb(cur, "norm", il);
        }

        if (mw) {
            cur = ggml_mul(ctx0, cur, mw);
            if (mb) {
                cb(cur, "norm_w", il);
            }
        }

        if (mb) {
            cur = ggml_add(ctx0, cur, mb);
        }

        return cur;
    }

    ggml_tensor * build_ffn(
            ggml_tensor * cur,
            ggml_tensor * up,
            ggml_tensor * up_b,
            ggml_tensor * gate,
            ggml_tensor * gate_b,
            ggml_tensor * down,
            ggml_tensor * down_b,
            ffn_op_type type_op,
            int il) const {

        ggml_tensor * tmp = up ? ggml_mul_mat(ctx0, up, cur) : cur;
        cb(tmp, "ffn_up", il);

        if (up_b) {
            tmp = ggml_add(ctx0, tmp, up_b);
            cb(tmp, "ffn_up_b", il);
        }

        if (gate) {
            cur = ggml_mul_mat(ctx0, gate, cur);
            cb(cur, "ffn_gate", il);

            if (gate_b) {
                cur = ggml_add(ctx0, cur, gate_b);
                cb(cur, "ffn_gate_b", il);
            }
        } else {
            cur = tmp;
        }

        // we only support parallel ffn for now
        switch (type_op) {
            case FFN_SILU:
                if (gate) {
                    cur = ggml_swiglu_split(ctx0, cur, tmp);
                    cb(cur, "ffn_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_silu", il);
                } break;
            case FFN_GELU:
                if (gate) {
                    cur = ggml_geglu_split(ctx0, cur, tmp);
                    cb(cur, "ffn_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_gelu", il);
                } break;
            case FFN_GELU_ERF:
                if (gate) {
                    cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                    cb(cur, "ffn_geglu_erf", il);
                } else {
                    cur = ggml_gelu_erf(ctx0, cur);
                    cb(cur, "ffn_gelu_erf", il);
                } break;
            case FFN_GELU_QUICK:
                if (gate) {
                    cur = ggml_geglu_quick_split(ctx0, cur, tmp);
                    cb(cur, "ffn_geglu_quick", il);
                } else {
                    cur = ggml_gelu_quick(ctx0, cur);
                    cb(cur, "ffn_gelu_quick", il);
                } break;
        }

        if (down) {
            cur = ggml_mul_mat(ctx0, down, cur);
        }

        if (down_b) {
            cb(cur, "ffn_down", il);
        }

        if (down_b) {
            cur = ggml_add(ctx0, cur, down_b);
        }

        return cur;
    }

    ggml_tensor * build_attn(
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * kq_mask,
            float kq_scale,
            int il) const {
        // these nodes are added to the graph together so that they are not reordered
        // by doing so, the number of splits in the graph is reduced
        ggml_build_forward_expand(gf, q_cur);
        ggml_build_forward_expand(gf, k_cur);
        ggml_build_forward_expand(gf, v_cur);

        ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
        //cb(q, "q", il);

        ggml_tensor * k = ggml_permute(ctx0, k_cur, 0, 2, 1, 3);
        //cb(k, "k", il);

        ggml_tensor * cur;

        if (ctx->use_flash_attn && batch_size == 1) {
            ggml_tensor * v = ggml_permute(ctx0, v_cur, 0, 2, 1, 3);

            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
            ggml_tensor * mask_fa = kq_mask ? ggml_cast(ctx0, kq_mask, GGML_TYPE_F16) : nullptr;

            cur = ggml_flash_attn_ext(ctx0, q, k, v, mask_fa, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
            cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        } else {
            ggml_tensor * v = ggml_permute(ctx0, v_cur, 1, 2, 0, 3);
            v = ggml_cont(ctx0, v);

            const auto n_tokens = q->ne[1];
            const auto n_head   = q->ne[2];
            const auto n_batch  = q->ne[3];

            ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
            kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);

            ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
            cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
            if (n_batch > 1) {
                cur = ggml_cont(ctx0, cur);
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0]*n_head, n_tokens, n_batch);
            } else {
                cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*n_head, n_tokens);
            }
        }

        cb(cur, "kqv_out", il);

        if (wo) {
            cur = ggml_mul_mat(ctx0, wo, cur);
        }

        if (wo_b) {
            cur = ggml_add(ctx0, cur, wo_b);
        }

        return cur;
    }

};

static ggml_cgraph * vision_image_build_graph(
        vision_ctx * ctx,
        const vision_image_f32 & img,
        int n_batch,
        std::vector<const ggml_tensor *> * out_yield_nodes = nullptr) {
    vision_graph graph(ctx, img, n_batch);

    ggml_cgraph * res;

    switch (ctx->model_type()) {
        case MiniCPM_o:
            {
                res = graph.build_minicpmv();
            } break;
        case MiniCPM_o_4_6:
        case MiniCPM_o_5:
            {
                res = graph.build_minicpm_o_4_7();
            } break;
        default:
            {
                res = graph.build_minicpmv();
            } break;
    }
    graph.select_yield_nodes(out_yield_nodes);
    return res;
}

struct vision_model_loader {
    ggml_context_ptr ctx_meta;
    gguf_context_ptr ctx_gguf;

    std::string fname;

    size_t model_size = 0; // in bytes

    bool has_vision = false;
    bool has_audio  = false;

    vision_model_loader(const char * fname) : fname(fname) {
        struct ggml_context * meta = nullptr;

        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &meta,
        };

        ctx_gguf = gguf_context_ptr(gguf_init_from_file(fname, params));
        if (!ctx_gguf.get()) {
            throw std::runtime_error(string_format("%s: failed to load vision model from %s. Does this file exist?\n", __func__, fname));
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

    void load_hparams(vision_model & model) {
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

            std::string proj_type;
            get_string(KEY_PROJ_TYPE, proj_type, false);
            if (proj_type == "minicpmv4_7" || proj_type == "MiniCPM-V-4_7" ||
                proj_type == "minicpmo5"   || proj_type == "MiniCPM-o-5"   ||
                model_type == "MiniCPM-V-4_7" || model_type == "minicpmv4_7" ||
                model_type == "MiniCPM-o-5"   || model_type == "minicpmo5"   ||
                model_type == "MiniCPM-o-5_5" || model_type == "MiniCPM-o-5.5") {
                model.model_type = MiniCPM_o_5;
            } else if (proj_type == "minicpmv4_6" || model_type == "MiniCPM-V-4_6" ||
                       model_type == "minicpmv4_6" || model_type == "MiniCPM-o-4_6") {
                model.model_type = MiniCPM_o_4_6;
            }
        }

        // other hparams
        {
            const char * prefix = "vision";
            get_u32(string_format(KEY_N_EMBD,         prefix), hparams.n_embd);
            get_u32(string_format(KEY_N_HEAD,         prefix), hparams.n_head);
            get_u32(string_format(KEY_N_FF,           prefix), hparams.n_ff);
            get_u32(string_format(KEY_N_BLOCK,        prefix), hparams.n_layer);
            get_u32(string_format(KEY_PROJ_DIM,       prefix), hparams.projection_dim);
            get_f32(string_format(KEY_LAYER_NORM_EPS, prefix), hparams.eps);

            get_u32(KEY_IMAGE_SIZE, hparams.image_size);
            get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.preproc_image_size, false);
            get_u32(KEY_PATCH_SIZE, hparams.patch_size);
            if (hparams.n_embd <= 0 || hparams.n_head <= 0 || hparams.n_embd % hparams.n_head != 0 ||
                    hparams.n_layer <= 0 || hparams.patch_size <= 0 || hparams.image_size < hparams.patch_size ||
                    hparams.patch_size > INT32_MAX / 4) {
                throw std::runtime_error("invalid vision dimensions");
            }
            get_u32(KEY_IMAGE_CROP_RESOLUTION, hparams.image_crop_resolution, false);
            get_i32(KEY_MINICPMV_VERSION, hparams.minicpmv_version, false);
            get_u32(KEY_MINICPMV_QUERY_NUM, hparams.minicpmv_query_num, false);
            if (hparams.minicpmv_query_num == 0) {
                // Fallback to hardcoded values for legacy models
                if (hparams.minicpmv_version == 20) {
                    hparams.minicpmv_query_num = 96;
                } else if (hparams.minicpmv_version == 25) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 26) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 40) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 45) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 100045) {
                    hparams.minicpmv_query_num = 64;
                } else {
                    hparams.minicpmv_query_num = 64;
                }
            }
            
            // for pinpoints, we need to convert it into a list of resolution candidates
            {
                std::vector<int> pinpoints;
                get_arr_int(KEY_IMAGE_GRID_PINPOINTS, pinpoints, false);
                if (pinpoints.size() % 2 != 0) {
                    throw std::runtime_error("expected pairs of vision grid dimensions");
                }
                if (!pinpoints.empty()) {
                    for (size_t i = 0; i < pinpoints.size(); i += 2) {
                        hparams.image_res_candidates.push_back({
                            pinpoints[i],
                            pinpoints[i+1],
                        });
                    }
                }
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
            
            for (const auto & normalization : {
                    std::make_pair(KEY_IMAGE_MEAN, hparams.image_mean),
                    std::make_pair(KEY_IMAGE_STD, hparams.image_std)}) {
                const int64_t id = gguf_find_key(ctx_gguf.get(), normalization.first);
                if (id < 0 || gguf_get_kv_type(ctx_gguf.get(), id) != GGUF_TYPE_ARRAY ||
                        gguf_get_arr_type(ctx_gguf.get(), id) != GGUF_TYPE_FLOAT32 ||
                        gguf_get_arr_n(ctx_gguf.get(), id) != 3) {
                    throw std::runtime_error(std::string("invalid vision normalization: ") + normalization.first);
                }
                const auto * values = static_cast<const float *>(gguf_get_arr_data(ctx_gguf.get(), id));
                std::copy_n(values, 3, normalization.second);
            }

            // Load the vision feature layer indices if they are explicitly provided;
            // if multiple vision feature layers are present, the values will be concatenated
            // to form the final visual features.
            // NOTE: gguf conversions should standardize the values of the vision feature layer to
            // be non-negative, since we use -1 to mark values as unset here.
            std::vector<int> vision_feature_layer;
            get_arr_int(KEY_FEATURE_LAYER, vision_feature_layer, false);
            // convert std::vector to std::unordered_set
            for (auto & layer : vision_feature_layer) {
                hparams.vision_feature_layer.insert(layer);
            }

            // model-specific params
            switch (model.model_type) {
                case MiniCPM_o:
                    {
                        if (hparams.minicpmv_version == 0) {
                            hparams.minicpmv_version = 25; // default to 20 if not set
                        }
                    } break;
                case MiniCPM_o_4_6:
                case MiniCPM_o_5:
                    {
                        hparams.minicpmv_version = (model.model_type == MiniCPM_o_5) ? 100050 : 100046;
                        hparams.proj_scale_factor = 4;
                        hparams.minicpmv_max_slice_nums = 9;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.proj_scale_factor, false);
                        if (hparams.proj_scale_factor != 2 && hparams.proj_scale_factor != 4) {
                            throw std::runtime_error(string_format(
                                "%s: unsupported proj_scale_factor %d (expected 2 or 4)\n",
                                __func__, hparams.proj_scale_factor));
                        }
                        get_u32(KEY_MAX_SLICE_NUMS, hparams.minicpmv_max_slice_nums, false);

                        if (hparams.proj_scale_factor == 4) {
                            hparams.insert_layer_id = 6;
                        }
                        std::vector<int> wa_layer_indexes;
                        get_arr_int(KEY_WIN_ATTN_LAYER_INDEXES, wa_layer_indexes, false);
                        if (!wa_layer_indexes.empty()) {
                            hparams.insert_layer_id = wa_layer_indexes[0];
                        }

                        if (hparams.proj_scale_factor == 4 &&
                                (hparams.insert_layer_id < 0 || hparams.insert_layer_id >= hparams.n_layer)) {
                            throw std::runtime_error("invalid vision merger layer");
                        }
                        const int align = hparams.patch_size * hparams.proj_scale_factor;
                        if (align > 0 && hparams.warmup_image_size % align != 0) {
                            hparams.warmup_image_size = std::max(align, (hparams.warmup_image_size / align) * align);
                        }
                    } break;
                default:
                    break;
            }

            LOG_INF("%s: model_type:         %d\n", __func__, model.model_type);
            LOG_INF("%s: n_embd:             %d\n", __func__, hparams.n_embd);
            LOG_INF("%s: n_head:             %d\n", __func__, hparams.n_head);
            LOG_INF("%s: n_ff:               %d\n", __func__, hparams.n_ff);
            LOG_INF("%s: n_layer:            %d\n", __func__, hparams.n_layer);
            LOG_INF("%s: ffn_op:             %s\n", __func__, log_ffn_op.c_str());
            LOG_INF("%s: projection_dim:     %d\n", __func__, hparams.projection_dim);
            
            LOG_INF("\n--- vision hparams ---\n");
            LOG_INF("%s: image_size:         %d\n", __func__, hparams.image_size);
            LOG_INF("%s: patch_size:         %d\n", __func__, hparams.patch_size);
            LOG_INF("%s: minicpmv_version:   %d\n", __func__, hparams.minicpmv_version);
            LOG_INF("%s: proj_scale_factor:  %d\n", __func__, hparams.proj_scale_factor);
            LOG_INF("%s: max_slice_nums:     %d\n", __func__, hparams.minicpmv_max_slice_nums);
            LOG_INF("%s: n_wa_pattern:       %d\n", __func__, hparams.n_wa_pattern);
            LOG_INF("%s: insert_layer_id:     %d\n", __func__, hparams.insert_layer_id);
            
            LOG_INF("\n");
            LOG_INF("%s: model size:         %.2f MiB\n", __func__, model_size / 1024.0 / 1024.0);
            LOG_INF("%s: metadata size:      %.2f MiB\n", __func__, ggml_get_mem_size(ctx_meta.get()) / 1024.0 / 1024.0);
        }
    }

    // Check the tensor dimensions before constructing a graph, where ggml
    // treats incompatible shapes as programming errors and aborts.
    static void validate_tensor_shapes(const vision_model & model) {
        const int64_t width = model.hparams.n_embd;
        auto matrix = [](const ggml_tensor * t, int64_t cols, int64_t rows) {
            if (t && (t->ne[0] != cols || t->ne[1] != rows || !ggml_is_matrix(t))) {
                throw std::runtime_error(std::string("invalid shape for vision tensor ") + t->name);
            }
        };
        auto vector = [&](const ggml_tensor * t, int64_t size) { matrix(t, size, 1); };
        auto attention = [&](const ggml_tensor * w, const ggml_tensor * b, int64_t dim) {
            matrix(w, dim, dim);
            vector(b, dim);
        };
        auto ffn = [&](const ggml_tensor * up, const ggml_tensor * up_b,
                       const ggml_tensor * down, const ggml_tensor * down_b,
                       int64_t input, int64_t output) {
            const int64_t hidden = up->ne[1];
            matrix(up, input, hidden);
            matrix(down, hidden, output);
            vector(up_b, hidden);
            vector(down_b, output);
        };

        // All supported MiniCPM-O projectors index the learned 70 by 70 grid.
        constexpr int position_grid = 70;
        if (model.position_embeddings->ne[1] < position_grid * position_grid) {
            throw std::runtime_error("vision position table is smaller than the learned patch grid");
        }
        matrix(model.position_embeddings, width, model.position_embeddings->ne[1]);
        for (const auto * t : {model.patch_bias, model.pre_ln_w, model.pre_ln_b, model.post_ln_w, model.post_ln_b}) {
            vector(t, width);
        }
        for (const auto & layer : model.layers) {
            attention(layer.q_w, layer.q_b, width);
            attention(layer.k_w, layer.k_b, width);
            attention(layer.v_w, layer.v_b, width);
            attention(layer.o_w, layer.o_b, width);
            for (const auto * t : {layer.q_norm, layer.k_norm, layer.ln_1_w, layer.ln_1_b, layer.ln_2_w, layer.ln_2_b,
                                   layer.ls_1_w, layer.ls_2_w}) {
                vector(t, width);
            }
            ffn(layer.ff_up_w, layer.ff_up_b, layer.ff_down_w, layer.ff_down_b, width, width);
            matrix(layer.ff_gate_w, width, layer.ff_up_w->ne[1]);
            vector(layer.ff_gate_b, layer.ff_up_w->ne[1]);
        }

        if (is_minicpm_o_merger_vision(model)) {
            const int64_t merged = 4 * width;
            vector(model.mm_input_norm_w, merged);
            vector(model.mm_input_norm_b, merged);
            ffn(model.mm_ffn_up_w, model.mm_ffn_up_b, model.mm_ffn_down_w, model.mm_ffn_down_b,
                merged, model.mm_ffn_down_w->ne[1]);
            if (model.hparams.proj_scale_factor == 4) {
                attention(model.vit_merger_attn_q_w, model.vit_merger_attn_q_b, width);
                attention(model.vit_merger_attn_k_w, model.vit_merger_attn_k_b, width);
                attention(model.vit_merger_attn_v_w, model.vit_merger_attn_v_b, width);
                attention(model.vit_merger_attn_o_w, model.vit_merger_attn_o_b, width);
                vector(model.vit_merger_ln1_w, width);
                vector(model.vit_merger_ln1_b, width);
                vector(model.vit_merger_ds_ln_w, merged);
                vector(model.vit_merger_ds_ln_b, merged);
                ffn(model.vit_merger_ds_up_w, model.vit_merger_ds_up_b,
                    model.vit_merger_ds_down_w, model.vit_merger_ds_down_b, merged, width);
            }
        } else {
            const int64_t dim = model.mm_model_proj->ne[0];
            if (dim <= 0 || dim % 128 != 0 || model.hparams.minicpmv_query_num <= 0) {
                throw std::runtime_error("invalid vision resampler dimensions");
            }
            matrix(model.mm_model_query, dim, model.hparams.minicpmv_query_num);
            matrix(model.mm_model_kv_proj, width, dim);
            matrix(model.mm_model_proj, dim, dim);
            attention(model.mm_model_attn_q_w, model.mm_model_attn_q_b, dim);
            attention(model.mm_model_attn_k_w, model.mm_model_attn_k_b, dim);
            attention(model.mm_model_attn_v_w, model.mm_model_attn_v_b, dim);
            attention(model.mm_model_attn_o_w, model.mm_model_attn_o_b, dim);
            for (const auto * t : {model.mm_model_ln_q_w, model.mm_model_ln_q_b, model.mm_model_ln_kv_w,
                                   model.mm_model_ln_kv_b, model.mm_model_ln_post_w, model.mm_model_ln_post_b}) {
                vector(t, dim);
            }
        }
    }

    void load_tensors(vision_ctx & ctx_vision) {
        auto & model = ctx_vision.model;
        auto & hparams = model.hparams;
        std::map<std::string, size_t> tensor_offset;
        std::vector<ggml_tensor *> tensors_to_load;
        const char * prefix = "v";

        // get offsets
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_gguf.get()); ++i) {
            const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
            tensor_offset[name] = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), i);
        }

        // create data context
        struct ggml_init_params params = {
            /*.mem_size =*/ static_cast<size_t>(gguf_get_n_tensors(ctx_gguf.get()) + 1) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc =*/ true,
        };
        ctx_vision.ctx_data.reset(ggml_init(params));
        if (!ctx_vision.ctx_data) {
            throw std::runtime_error(string_format("%s: failed to init ggml context\n", __func__));
        }

        // helper function
        auto get_tensor = [&](const std::string & name, bool required = true) {
            ggml_tensor * cur = ggml_get_tensor(ctx_meta.get(), name.c_str());
            if (!cur && required) {
                throw std::runtime_error(string_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (cur) {
                tensors_to_load.push_back(cur);
                // add tensors to context
                ggml_tensor * data_tensor = ggml_dup_tensor(ctx_vision.ctx_data.get(), cur);
                ggml_set_name(data_tensor, cur->name);
                cur = data_tensor;
            }
            return cur;
        };

        model.pre_ln_w = get_tensor(string_format(TN_LN_PRE, prefix, "weight"), false);
        model.pre_ln_b = get_tensor(string_format(TN_LN_PRE, prefix, "bias"),   false);

        model.post_ln_w = get_tensor(string_format(TN_LN_POST, prefix, "weight"), false);
        model.post_ln_b = get_tensor(string_format(TN_LN_POST, prefix, "bias"),   false);

        model.patch_bias = get_tensor(TN_PATCH_BIAS, false);
        model.patch_embeddings = get_tensor(TN_PATCH_EMBD);

        model.position_embeddings = get_tensor(string_format(TN_POS_EMBD, prefix));

        // layers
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

            // some models already exported with legacy (incorrect) naming which is quite messy, let's fix it here
            // note: Qwen model converted from the old surgery script has n_ff = 0, so we cannot use n_ff to check!
            bool is_ffn_swapped = (
                    // only old models need this fix
                    model.model_type == MiniCPM_o || is_minicpm_o_merger_vision(model)
                ) && layer.ff_up_w && layer.ff_down_w && layer.ff_down_w->ne[0] == hparams.n_embd;
            if (is_ffn_swapped) {
                // swap up and down weights
                ggml_tensor * tmp = layer.ff_up_w;
                layer.ff_up_w = layer.ff_down_w;
                layer.ff_down_w = tmp;
                // swap up and down biases
                tmp = layer.ff_up_b;
                layer.ff_up_b = layer.ff_down_b;
                layer.ff_down_b = tmp;
                if (il == 0) {
                    LOG_WRN("%s: ffn up/down are swapped\n", __func__);
                }
            }
        }

        switch (model.model_type) {
            case MiniCPM_o:
                {
                    // model.mm_model_pos_embed = get_tensor(new_vision->ctx_data, TN_MINICPMV_POS_EMBD);
                    model.mm_model_pos_embed_k = get_tensor(TN_MINICPMV_POS_EMBD_K);
                    model.mm_model_query = get_tensor(TN_MINICPMV_QUERY);
                    model.mm_model_proj = get_tensor(TN_MINICPMV_PROJ);
                    model.mm_model_kv_proj = get_tensor(TN_MINICPMV_KV_PROJ);
                    model.mm_model_attn_q_w = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "weight"));
                    model.mm_model_attn_k_w = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "weight"));
                    model.mm_model_attn_v_w = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "weight"));
                    model.mm_model_attn_q_b = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "bias"));
                    model.mm_model_attn_k_b = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "bias"));
                    model.mm_model_attn_v_b = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "bias"));
                    model.mm_model_attn_o_w = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "weight"));
                    model.mm_model_attn_o_b = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "bias"));
                    model.mm_model_ln_q_w = get_tensor(string_format(TN_MINICPMV_LN, "q", "weight"));
                    model.mm_model_ln_q_b = get_tensor(string_format(TN_MINICPMV_LN, "q", "bias"));
                    model.mm_model_ln_kv_w = get_tensor(string_format(TN_MINICPMV_LN, "kv", "weight"));
                    model.mm_model_ln_kv_b = get_tensor(string_format(TN_MINICPMV_LN, "kv", "bias"));
                    model.mm_model_ln_post_w = get_tensor(string_format(TN_MINICPMV_LN, "post", "weight"));
                    model.mm_model_ln_post_b = get_tensor(string_format(TN_MINICPMV_LN, "post", "bias"));
                } break;
            case MiniCPM_o_4_6:
            case MiniCPM_o_5:
                {
                    // 4x mode (proj_scale_factor == 2) drops the ViT merger, so only load those tensors for 16x (proj_scale_factor == 4)
                    const bool merger_required = (hparams.proj_scale_factor == 4);
                    auto get_merger_tensor = [&](const std::string & name, bool required = true) {
                        if (!merger_required) {
                            return static_cast<ggml_tensor *>(nullptr);
                        }
                        return get_tensor(name, required);
                    };

                    model.vit_merger_ln1_w     = get_merger_tensor(string_format(TN_VIT_MERGER_LN1, "weight"));
                    model.vit_merger_ln1_b     = get_merger_tensor(string_format(TN_VIT_MERGER_LN1, "bias"));
                    model.vit_merger_attn_q_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_Q, "weight"));
                    model.vit_merger_attn_q_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_Q, "bias"), false);
                    model.vit_merger_attn_k_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_K, "weight"));
                    model.vit_merger_attn_k_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_K, "bias"), false);
                    model.vit_merger_attn_v_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_V, "weight"));
                    model.vit_merger_attn_v_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_V, "bias"), false);
                    model.vit_merger_attn_o_w  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_O, "weight"));
                    model.vit_merger_attn_o_b  = get_merger_tensor(string_format(TN_VIT_MERGER_ATTN_O, "bias"), false);

                    model.vit_merger_ds_ln_w   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_LN, "weight"));
                    model.vit_merger_ds_ln_b   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_LN, "bias"));
                    model.vit_merger_ds_up_w   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_UP, "weight"));
                    model.vit_merger_ds_up_b   = get_merger_tensor(string_format(TN_VIT_MERGER_DS_UP, "bias"), false);
                    model.vit_merger_ds_down_w = get_merger_tensor(string_format(TN_VIT_MERGER_DS_DOWN, "weight"));
                    model.vit_merger_ds_down_b = get_merger_tensor(string_format(TN_VIT_MERGER_DS_DOWN, "bias"), false);

                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B, false);
                    model.mm_ffn_up_w     = get_tensor(string_format(TN_MM_UP,   "weight"));
                    model.mm_ffn_up_b     = get_tensor(string_format(TN_MM_UP,   "bias"), false);
                    model.mm_ffn_down_w   = get_tensor(string_format(TN_MM_DOWN, "weight"));
                    model.mm_ffn_down_b   = get_tensor(string_format(TN_MM_DOWN, "bias"), false);
                } break;
            default:
                throw std::runtime_error(string_format("%s: unknown vision model type %d\n",
                                                       __func__, static_cast<int>(model.model_type)));
        }

        const auto * patch = model.patch_embeddings;
        if (patch->ne[0] != hparams.patch_size || patch->ne[1] != hparams.patch_size ||
                patch->ne[2] != 3 || patch->ne[3] != hparams.n_embd ||
                model.position_embeddings->ne[0] != hparams.n_embd) {
            throw std::runtime_error("invalid vision patch or position embedding");
        }

        validate_tensor_shapes(model);

        // load data
        {
            std::vector<uint8_t> read_buf;

            auto fin = std::ifstream(fname, std::ios::binary);
            if (!fin) {
                throw std::runtime_error(string_format("%s: failed to open %s\n", __func__, fname.c_str()));
            }

            // alloc memory and offload data
            std::unique_lock<std::mutex> htp_lk;
            if (ctx_vision.compute_mtx != nullptr) {
                htp_lk = std::unique_lock<std::mutex>(*ctx_vision.compute_mtx);
            }
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx_vision.backend);
            ctx_vision.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_vision.ctx_data.get(), buft));
            if (!ctx_vision.buf) {
                throw std::runtime_error(string_format("%s: failed to allocate vision weight buffer on %s\n",
                                                       __func__, ggml_backend_buft_name(buft)));
            }
            ggml_backend_buffer_set_usage(ctx_vision.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (htp_lk.owns_lock()) {
                htp_lk.unlock();
            }
            for (auto & t : tensors_to_load) {
                ggml_tensor * cur = ggml_get_tensor(ctx_vision.ctx_data.get(), t->name);
                const size_t offset = tensor_offset[t->name];
                fin.seekg(offset, std::ios::beg);
                if (!fin) {
                    throw std::runtime_error(string_format("%s: failed to seek for tensor %s\n", __func__, t->name));
                }
                size_t num_bytes = ggml_nbytes(cur);
                if (ggml_backend_buft_is_host(buft)) {
                    // for the CPU and Metal backend, we can read directly into the tensor
                    fin.read(reinterpret_cast<char *>(cur->data), num_bytes);
                } else {
                    // read into a temporary buffer first, then copy to device memory
                    read_buf.resize(num_bytes);
                    if (fin.read(reinterpret_cast<char *>(read_buf.data()), num_bytes)) {
                        if (htp_lk.mutex()) {
                            htp_lk.lock();
                        }
                        ggml_backend_tensor_set(cur, read_buf.data(), 0, num_bytes);
                        if (htp_lk.owns_lock()) {
                            htp_lk.unlock();
                        }
                    }
                }
                if (!fin) {
                    throw std::runtime_error(string_format("%s: truncated vision tensor %s", __func__, t->name));
                }
            }
            fin.close();

            LOG_DBG("%s: loaded %zu tensors from %s\n", __func__, tensors_to_load.size(), fname.c_str());
        }
    }

    void alloc_compute_meta(vision_ctx & ctx_vision) {
        std::unique_lock<std::mutex> htp_lk;
        if (ctx_vision.compute_mtx != nullptr) {
            htp_lk = std::unique_lock<std::mutex>(*ctx_vision.compute_mtx);
        }
        const auto & hparams = ctx_vision.model.hparams;
        ctx_vision.buf_compute_meta.resize(ctx_vision.max_nodes * ggml_tensor_overhead() + ggml_graph_overhead());

        vision_image_f32 img{};
        img.nx = hparams.warmup_image_size;
        img.ny = hparams.warmup_image_size;

        ctx_vision.use_flash_attn = false;
        const char * fa_env = std::getenv("OMNI_VISION_FLASH_ATTN");
        const bool fa_forced_off = (fa_env != nullptr && std::strcmp(fa_env, "0") == 0);
        if (!fa_forced_off && ctx_vision.backend != nullptr && ctx_vision.backend != ctx_vision.backend_cpu) {
            ctx_vision.use_flash_attn = true;
            ggml_backend_sched_reset(ctx_vision.sched.get());
            ggml_cgraph * gf_fa = vision_image_build_graph(&ctx_vision, img, 1);
            bool fa_supported = false;
            bool all_fa_ok = true;
            for (int i = 0; i < ggml_graph_n_nodes(gf_fa); ++i) {
                ggml_tensor * node = ggml_graph_node(gf_fa, i);
                if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    fa_supported = true;
                    if (!ggml_backend_supports_op(ctx_vision.backend, node)) {
                        all_fa_ok = false;
                        break;
                    }
                }
            }
            if (!fa_supported || !all_fa_ok || !ggml_backend_sched_reserve(ctx_vision.sched.get(), gf_fa)) {
                ctx_vision.use_flash_attn = false;
            }
        }
        if (!ctx_vision.use_flash_attn) {
            ggml_backend_sched_reset(ctx_vision.sched.get());
            ggml_cgraph * gf = vision_image_build_graph(&ctx_vision, img, 1);
            if (!ggml_backend_sched_reserve(ctx_vision.sched.get(), gf)) {
                ggml_backend_sched_reset(ctx_vision.sched.get());
                throw std::runtime_error("Failed to reserve the vision warmup graph");
            }
        }
        LOG_INF("%s: vision flash_attn = %s, graph splits = %d (backend = %s)\n",
                __func__,
                ctx_vision.use_flash_attn ? "enabled" : "disabled",
                ggml_backend_sched_get_n_splits(ctx_vision.sched.get()),
                ctx_vision.backend ? ggml_backend_name(ctx_vision.backend) : "CPU");

        for (size_t i = 0; i < ctx_vision.backend_ptrs.size(); ++i) {
            ggml_backend_t backend = ctx_vision.backend_ptrs[i];
            ggml_backend_buffer_type_t buft = ctx_vision.backend_buft[i];
            size_t size = ggml_backend_sched_get_buffer_size(ctx_vision.sched.get(), backend);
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
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_BOOL) {
            throw std::runtime_error("Invalid type for " + key);
        }
        output = gguf_get_val_bool(ctx_gguf.get(), i);
    }

    void get_i32(const std::string & key, int & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_INT32) {
            throw std::runtime_error("Invalid type for " + key);
        }
        output = gguf_get_val_i32(ctx_gguf.get(), i);
    }

    void get_u32(const std::string & key, int & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) == GGUF_TYPE_INT32) {
            output = gguf_get_val_i32(ctx_gguf.get(), i);
        } else if (gguf_get_kv_type(ctx_gguf.get(), i) == GGUF_TYPE_UINT32) {
            output = gguf_get_val_u32(ctx_gguf.get(), i);
        } else {
            throw std::runtime_error("Invalid type for " + key);
        }
    }

    void get_f32(const std::string & key, float & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_FLOAT32) {
            throw std::runtime_error("Invalid type for " + key);
        }
        output = gguf_get_val_f32(ctx_gguf.get(), i);
    }

    void get_string(const std::string & key, std::string & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_STRING) {
            throw std::runtime_error("Invalid type for " + key);
        }
        output = std::string(gguf_get_val_str(ctx_gguf.get(), i));
    }

    void get_arr_int(const std::string & key, std::vector<int> & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        if (gguf_get_kv_type(ctx_gguf.get(), i) != GGUF_TYPE_ARRAY ||
                (gguf_get_arr_type(ctx_gguf.get(), i) != GGUF_TYPE_INT32 &&
                 gguf_get_arr_type(ctx_gguf.get(), i) != GGUF_TYPE_UINT32)) {
            throw std::runtime_error("Invalid type for " + key);
        }
        size_t n = gguf_get_arr_n(ctx_gguf.get(), i);
        output.resize(n);
        const int32_t * values = (const int32_t *)gguf_get_arr_data(ctx_gguf.get(), i);
        std::copy_n(values, n, output.begin());
    }

    void set_llava_uhd_res_candidates(vision_model & model, const int max_patches_per_side) {
        auto & hparams = model.hparams;
        for (int x = 1; x <= max_patches_per_side; x++) {
            for (int y = 1; y <= max_patches_per_side; y++) {
                if (x == 1 && y == 1) {
                    continue; // skip the first point
                }
                hparams.image_res_candidates.push_back(vision_image_size{
                    x*hparams.image_size,
                    y*hparams.image_size,
                });
            }
        }
    }
};

struct vision_ctx * vision_init(const char * fname, struct vision_context_params ctx_params) {
    g_omni_logger_state.verbosity_thold.store(ctx_params.verbosity, std::memory_order_relaxed);

    try {
        vision_model_loader loader(fname);
        auto ctx_vision = std::make_unique<vision_ctx>(ctx_params);
        loader.load_hparams(ctx_vision->model);
        const auto & hparams = ctx_vision->model.hparams;
        for (int c = 0; c < 3; ++c) {
            for (size_t value = 0; value < ctx_vision->pixel_values[c].size(); ++value) {
                ctx_vision->pixel_values[c][value] =
                    (static_cast<float>(value) / 255.0f - hparams.image_mean[c]) / hparams.image_std[c];
            }
        }
        loader.load_tensors(*ctx_vision);
        loader.alloc_compute_meta(*ctx_vision);
        return ctx_vision.release();
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to load model '%s': %s\n", __func__, fname, e.what());
        return nullptr;
    }
}

void vision_free(vision_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }
    delete ctx;
}


//
// vision processor
//
size_t vision_live_rgb24_size(int width, int height) {
    constexpr int max_edge = 1024;
    if (width <= 0 || height <= 0 || width > max_edge || height > max_edge) {
        return 0;
    }
    return static_cast<size_t>(width) * height * 3;
}

struct vision_image_u8 * vision_image_u8_init() {
    return new vision_image_u8();
}

struct vision_image_f32 * vision_image_f32_init() {
    return new vision_image_f32();
}

struct vision_image_f32_batch * vision_image_f32_batch_init() {
    return new vision_image_f32_batch();
}

void vision_image_u8_free(struct vision_image_u8  * img) { if (img) delete img; }
void vision_image_f32_free(struct vision_image_f32 * img) { if (img) delete img; }

struct planar_image_writer {
    vision_image_f32 & image;
    const std::array<std::array<float, 256>, 3> & values;
    const size_t plane_size;

    planar_image_writer(vision_image_f32 & image, const vision_image_size & size,
                        const std::array<std::array<float, 256>, 3> & values) :
            image(image), values(values), plane_size((size_t)size.width * size.height) {
        image.nx = size.width;
        image.ny = size.height;
        image.planar = true;
        image.buf.resize(3 * plane_size);
    }

    void put(size_t pixel, int channel, uint8_t value) const {
        image.buf[channel * plane_size + pixel] = values[channel][value];
    }
};

struct image_manipulation {
    // Sample the original bilinear resize at the tile's global coordinates.
    static void bilinear_slice(const vision_image_u8 & src, const planar_image_writer & dst,
                               const vision_image_size & full_size, int offset_x, int offset_y) {
        const float x_ratio = static_cast<float>(src.nx - 1) / full_size.width;
        const float y_ratio = static_cast<float>(src.ny - 1) / full_size.height;
        const int nx = dst.image.nx;

        for (int y = 0; y < dst.image.ny; ++y) {
            const float py = y_ratio * (offset_y + y);
            const int y0 = static_cast<int>(py);
            const int y1 = std::min(y0 + 1, src.ny - 1);
            const float y_lerp = py - y0;
            for (int x = 0; x < nx; ++x) {
                const float px = x_ratio * (offset_x + x);
                const int x0 = static_cast<int>(px);
                const int x1 = std::min(x0 + 1, src.nx - 1);
                const float x_lerp = px - x0;
                for (int c = 0; c < 3; ++c) {
                    const float top = lerp(src.buf[3 * (y0 * src.nx + x0) + c],
                                           src.buf[3 * (y0 * src.nx + x1) + c], x_lerp);
                    const float bottom = lerp(src.buf[3 * (y1 * src.nx + x0) + c],
                                              src.buf[3 * (y1 * src.nx + x1) + c], x_lerp);
                    dst.put((size_t)y * nx + x, c, static_cast<uint8_t>(lerp(top, bottom, y_lerp)));
                }
            }
        }
    }

    // Preserve the original cubic coefficients and uint8 rounding before normalization.
    static float cubic(float a0, float d0, float d2, float d3, float d) {
        const float a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
        const float a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
        const float a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;
        return a0 + a1 * d + a2 * d * d + a3 * d * d * d;
    }

    static void bicubic_resize(const vision_image_u8 & img, const planar_image_writer & dst) {
        const int width = dst.image.nx;
        const int height = dst.image.ny;
        if (width == img.nx && height == img.ny) {
            for (size_t i = 0; i < dst.plane_size; ++i) {
                dst.put(i, 0, img.buf[3 * i]);
                dst.put(i, 1, img.buf[3 * i + 1]);
                dst.put(i, 2, img.buf[3 * i + 2]);
            }
            return;
        }

        const float tx = (float)img.nx / width;
        const float ty = (float)img.ny / height;
        for (int i = 0; i < height; ++i) {
            const float py = ty * i;
            const int y = (int)py;
            const float dy = py - y;
            const uint8_t * rows[4];
            for (int j = 0; j < 4; ++j) {
                rows[j] = img.buf.data() + (size_t)clip(y - 1 + j, 0, img.ny - 1) * img.nx * 3;
            }
            for (int j = 0; j < width; ++j) {
                const float px = tx * j;
                const int x = (int)px;
                const float dx = px - x;
                const int x0 = 3 * clip(x - 1, 0, img.nx - 1);
                const int x1 = 3 * clip(x,     0, img.nx - 1);
                const int x2 = 3 * clip(x + 1, 0, img.nx - 1);
                const int x3 = 3 * clip(x + 2, 0, img.nx - 1);
                for (int c = 0; c < 3; ++c) {
                    float samples[4];
                    for (int row = 0; row < 4; ++row) {
                        const uint8_t * src = rows[row] + c;
                        const float center = src[x1];
                        samples[row] = cubic(center, src[x0] - center, src[x2] - center, src[x3] - center, dx);
                    }
                    const float center = samples[1];
                    const float value = cubic(center, samples[0] - center, samples[2] - center, samples[3] - center, dy);
                    dst.put((size_t)i * width + j, c, std::min(std::max(std::round(value), 0.0f), 255.0f));
                }
            }
        }
    }

private:
    static inline int clip(int x, int lower, int upper) {
        return std::max(lower, std::min(x, upper));
    }

    // Linear interpolation between two points
    static inline float lerp(float s, float e, float t) {
        return s + (e - s) * t;
    }
};

struct llava_uhd {
    struct slice_instructions {
        vision_image_size overview_size;
        vision_image_size refined_size;
        vision_image_size grid_size;
    };

    static slice_instructions get_slice_instructions(struct vision_ctx * ctx, const vision_image_size & original_size) {
        slice_instructions res;
        const int merge_factor    = vision_get_scale_factor(ctx);
        const int patch_size      = ctx->model.hparams.patch_size * merge_factor;
        const int slice_size      = ctx->model.hparams.image_size;
        const int original_width  = original_size.width;
        const int original_height = original_size.height;

        const float ratio         = (float)original_width * original_height / (slice_size * slice_size);
        if (ctx->model.model_type == MiniCPM_o_5 && ratio <= 1.0f) {
            res.overview_size = get_best_resize(original_size, slice_size, patch_size, true);
            res.refined_size  = vision_image_size{0, 0};
            res.grid_size     = vision_image_size{0, 0};
            return res;
        }

        const bool has_slices    = original_size.width > slice_size || original_size.height > slice_size;

        auto best_size    = get_best_resize(original_size, slice_size, patch_size, !has_slices);
        res.overview_size = best_size;

        {
            // 🔧 [高清模式] 优先使用运行时覆盖值，否则使用模型默认值
            const int max_slice_nums = (ctx->max_slice_nums_override >= 0) 
                                       ? ctx->max_slice_nums_override 
                                       : ctx->model.hparams.minicpmv_max_slice_nums;
            const float log_ratio = log((float)original_width / original_height);
            const int multiple = fmin(ceil(ratio), max_slice_nums);

            // 1-tile split is the same image as overview; only slice when we get >= 2 tiles
            if (!has_slices || max_slice_nums <= 1 || multiple <= 1) {
                res.refined_size = vision_image_size{0, 0};
                res.grid_size    = vision_image_size{0, 0};
                return res;
            }

            auto best_grid   = get_best_grid(max_slice_nums, multiple, log_ratio);
            if (best_grid.width * best_grid.height <= 1) {
                res.refined_size = vision_image_size{0, 0};
                res.grid_size    = vision_image_size{0, 0};
                return res;
            }
            auto refine_size = get_refine_size(original_size, best_grid, slice_size, patch_size, true);
            res.grid_size    = best_grid;
            res.refined_size = refine_size;

            LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
                    __func__, original_width, original_height,
                    res.overview_size.width, res.overview_size.height,
                    res.refined_size.width, res.refined_size.height,
                    res.grid_size.width, res.grid_size.height);

        }
        return res;
    }

private:
    static vision_image_size get_best_resize(const vision_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale = false) {
        int width  = original_size.width;
        int height = original_size.height;
        if ((width * height > scale_resolution * scale_resolution) || allow_upscale) {
            float r = static_cast<float>(width) / height;
            height  = static_cast<int>(scale_resolution / std::sqrt(r));
            width   = static_cast<int>(height * r);
        }
        vision_image_size res;
        res.width  = ensure_divide(width,  patch_size);
        res.height = ensure_divide(height, patch_size);
        return res;
    }

    static vision_image_size resize_maintain_aspect_ratio(const vision_image_size & orig, const vision_image_size & target_max) {
        float scale_width  = static_cast<float>(target_max.width)  / orig.width;
        float scale_height = static_cast<float>(target_max.height) / orig.height;
        float scale = std::min(scale_width, scale_height);
        return vision_image_size{
            static_cast<int>(orig.width  * scale),
            static_cast<int>(orig.height * scale),
        };
    }

    /**
     * Selects the best resolution from a list of possible resolutions based on the original size.
     *
     * For example, when given a list of resolutions:
     *  - 100x100
     *  - 200x100
     *  - 100x200
     *  - 200x200
     *
     * And an input image of size 111x200, then 100x200 is the best fit (least wasted resolution).
     *
     * @param original_size The original size of the image
     * @param possible_resolutions A list of possible resolutions
     * @return The best fit resolution
     */
    static vision_image_size select_best_resolution(const vision_image_size & original_size, const std::vector<vision_image_size> & possible_resolutions) {
        vision_image_size best_fit;
        int min_wasted_area = std::numeric_limits<int>::max();
        int max_effective_resolution = 0;

        for (const vision_image_size & candidate : possible_resolutions) {
            auto target_size = resize_maintain_aspect_ratio(original_size, candidate);
            int effective_resolution = std::min(
                target_size.width * target_size.height,
                original_size.width * original_size.height);
            int wasted_area = (candidate.width * candidate.height) - effective_resolution;

            if (effective_resolution > max_effective_resolution || (effective_resolution == max_effective_resolution && wasted_area < min_wasted_area)) {
                max_effective_resolution = effective_resolution;
                min_wasted_area = wasted_area;
                best_fit = candidate;
            }

            LOG_DBG("%s: candidate: %d x %d, target: %d x %d, wasted: %d, effective: %d\n", __func__, candidate.width, candidate.height, target_size.width, target_size.height, wasted_area, effective_resolution);
        }

        return best_fit;
    }

    static int ensure_divide(int length, int patch_size) {
        // Match the reference processor's Python round(): exact ties go to even.
        const double value = static_cast<double>(length) / patch_size;
        const int lower = static_cast<int>(std::floor(value));
        const double fraction = value - lower;
        const int rounded = lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2 != 0));
        return std::max(rounded * patch_size, patch_size);
    }

    static vision_image_size get_refine_size(const vision_image_size & original_size, const vision_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale = false) {
        int width  = original_size.width;
        int height = original_size.height;
        int grid_x = grid.width;
        int grid_y = grid.height;

        int refine_width  = ensure_divide(width, grid_x);
        int refine_height = ensure_divide(height, grid_y);

        vision_image_size grid_size;
        grid_size.width  = refine_width  / grid_x;
        grid_size.height = refine_height / grid_y;

        auto best_grid_size  = get_best_resize(grid_size, scale_resolution, patch_size, allow_upscale);
        int best_grid_width  = best_grid_size.width;
        int best_grid_height = best_grid_size.height;

        vision_image_size refine_size;
        refine_size.width  = best_grid_width  * grid_x;
        refine_size.height = best_grid_height * grid_y;
        return refine_size;
    }

    static vision_image_size get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) {
        vision_image_size best_grid{1, 1};
        float min_error = std::numeric_limits<float>::infinity();
        for (int count : {multiple - 1, multiple, multiple + 1}) {
            if (count == 1 || count > max_slice_nums) {
                continue;
            }
            for (int width = 1; width <= count; ++width) {
                if (count % width != 0) {
                    continue;
                }
                const int height = count / width;
                const float error = std::abs(log_ratio - std::log(1.0 * width / height));
                if (error < min_error) {
                    min_error = error;
                    best_grid = {width, height};
                }
            }
        }
        return best_grid;
    }
};

bool vision_image_preprocess(struct vision_ctx * ctx, const vision_image_u8 * img, struct vision_image_f32_batch * res_imgs) {
    if (!ctx || !img || !res_imgs) {
        LOG_ERR("%s: null argument\n", __func__);
        return false;
    }
    if (img->nx <= 0 || img->ny <= 0 ||
        img->buf.size() < (size_t)img->nx * (size_t)img->ny * 3u) {
        LOG_ERR("%s: invalid source image dimensions (%dx%d, buf=%zu)\n",
                __func__, img->nx, img->ny, img->buf.size());
        return false;
    }
    vision_image_size original_size{img->nx, img->ny};

    switch (ctx->model.model_type) {
        case MiniCPM_o:
        case MiniCPM_o_4_6:
        case MiniCPM_o_5: {
            const auto inst = llava_uhd::get_slice_instructions(ctx, original_size);
            auto & entries = res_imgs->entries;
            const int grid_x = inst.grid_size.width;
            const int grid_y = inst.grid_size.height;
            if (grid_x == 0) {
                if (entries.empty()) {
                    std::lock_guard<std::mutex> lock(ctx->overview_pool->mutex);
                    if (!ctx->overview_pool->entries.empty()) {
                        entries.swap(ctx->overview_pool->entries);
                    }
                }
                res_imgs->overview_pool = ctx->overview_pool;
            } else {
                res_imgs->overview_pool.reset();
            }
            entries.resize(1 + (size_t)grid_x * grid_y);

            auto writer = [&](size_t i, const vision_image_size & size) {
                if (!entries[i]) {
                    entries[i].reset(vision_image_f32_init());
                }
                return planar_image_writer(*entries[i], size, ctx->pixel_values);
            };

            image_manipulation::bicubic_resize(*img, writer(0, inst.overview_size));
            if (grid_x > 0 && grid_y > 0) {
                const vision_image_size tile_size{inst.refined_size.width / grid_x, inst.refined_size.height / grid_y};
                for (int y = 0; y < grid_y; ++y) {
                    for (int x = 0; x < grid_x; ++x) {
                        image_manipulation::bilinear_slice(*img, writer(1 + (size_t)y * grid_x + x, tile_size),
                                                          inst.refined_size, x * tile_size.width, y * tile_size.height);
                    }
                }
            }

            res_imgs->grid_x = grid_x;
            res_imgs->grid_y = grid_y;
            return true;
        }
        default:
            LOG_ERR("%s: unknown image preprocessing model type %d\n",
                    __func__, static_cast<int>(ctx->model.model_type));
            res_imgs->entries.clear();
            res_imgs->grid_x = 0;
            res_imgs->grid_y = 0;
            return false;
    }
}

static std::vector<std::vector<std::vector<float>>> get_1d_sincos_pos_embed_from_grid_new(int embed_dim, const std::vector<std::vector<float>> & pos) {
    assert(embed_dim % 2 == 0);
    int H = pos.size();
    int W = pos[0].size();

    std::vector<float> omega(embed_dim / 2);
    for (int i = 0; i < embed_dim / 2; ++i) {
        omega[i] = 1.0 / pow(10000.0, static_cast<float>(i) / (embed_dim / 2));
    }

    std::vector<std::vector<std::vector<float>>> emb(H, std::vector<std::vector<float>>(W, std::vector<float>(embed_dim)));
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int d = 0; d < embed_dim / 2; ++d) {
                float out_value = pos[h][w] * omega[d];
                emb[h][w][d] = sin(out_value);
                emb[h][w][d + embed_dim / 2] = cos(out_value);
            }
        }
    }

    return emb;
}

static std::vector<std::vector<std::vector<float>>> get_2d_sincos_pos_embed_from_grid(int embed_dim, const std::vector<std::vector<std::vector<float>>> & grid) {
    assert(embed_dim % 2 == 0);
    std::vector<std::vector<std::vector<float>>> emb_h = get_1d_sincos_pos_embed_from_grid_new(embed_dim / 2, grid[0]); // (H, W, D/2)
    std::vector<std::vector<std::vector<float>>> emb_w = get_1d_sincos_pos_embed_from_grid_new(embed_dim / 2, grid[1]); // (H, W, D/2)

    int H = emb_h.size();
    int W = emb_h[0].size();
    std::vector<std::vector<std::vector<float>>> emb(H, std::vector<std::vector<float>>(W, std::vector<float>(embed_dim)));

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int d = 0; d < embed_dim / 2; ++d) {
                emb[h][w][d] = emb_h[h][w][d];
                emb[h][w][d + embed_dim / 2] = emb_w[h][w][d];
            }
        }
    }
    return emb;
}

static std::vector<std::vector<float>> get_2d_sincos_pos_embed(int embed_dim, const std::pair<int, int> image_size) {
    int grid_h_size = image_size.first;
    int grid_w_size = image_size.second;

    std::vector<float> grid_h(grid_h_size);
    std::vector<float> grid_w(grid_w_size);

    for (int i = 0; i < grid_h_size; ++i) {
        grid_h[i] = static_cast<float>(i);
    }
    for (int i = 0; i < grid_w_size; ++i) {
        grid_w[i] = static_cast<float>(i);
    }

    std::vector<std::vector<float>> grid(grid_h_size, std::vector<float>(grid_w_size));
    for (int h = 0; h < grid_h_size; ++h) {
        for (int w = 0; w < grid_w_size; ++w) {
            grid[h][w] = grid_w[w];
        }
    }
    std::vector<std::vector<std::vector<float>>> grid_2d = {grid, grid};
    for (int h = 0; h < grid_h_size; ++h) {
        for (int w = 0; w < grid_w_size; ++w) {
            grid_2d[0][h][w] = grid_h[h];
            grid_2d[1][h][w] = grid_w[w];
        }
    }

    std::vector<std::vector<std::vector<float>>> pos_embed_3d = get_2d_sincos_pos_embed_from_grid(embed_dim, grid_2d);

    int H = image_size.first;
    int W = image_size.second;
    std::vector<std::vector<float>> pos_embed_2d(H * W, std::vector<float>(embed_dim));
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            pos_embed_2d[w * H + h] = pos_embed_3d[h][w];
        }
    }

    return pos_embed_2d;
}


//
// vision query
//
int vision_get_scale_factor(const struct vision_ctx * ctx) {
    if (!ctx) {
        return 1;
    }
    if (is_minicpm_o_merger_vision(ctx->model)) {
        return ctx->model.hparams.proj_scale_factor > 0 ? ctx->model.hparams.proj_scale_factor : 4;
    }
    return 1;
}

void vision_image_grid_dims(const struct vision_ctx * ctx, const struct vision_image_f32 * img, int * out_grid_h, int * out_grid_w) {
    int gh = 0;
    int gw = 0;

    if (ctx) {
        const auto & params = ctx->model.hparams;
        switch (ctx->model.model_type) {
            case MiniCPM_o:
                {
                    // Legacy resampler uses a fixed 8x8 query grid
                    gh = 8;
                    gw = 8;
                } break;
            case MiniCPM_o_4_6:
            case MiniCPM_o_5:
                {
                    const int image_width  = img ? img->nx : params.image_size;
                    const int image_height = img ? img->ny : params.image_size;
                    const int scale        = vision_get_scale_factor(ctx);
                    if (params.patch_size > 0 && (scale == 2 || scale == 4) &&
                        image_width > 0 && image_height > 0 &&
                        (image_width % params.patch_size) == 0 && (image_height % params.patch_size) == 0) {
                        const int n_patches_x = image_width  / params.patch_size;
                        const int n_patches_y = image_height / params.patch_size;
                        if (n_patches_x > 0 && n_patches_y > 0 &&
                            (n_patches_x % scale) == 0 && (n_patches_y % scale) == 0) {
                            gh = n_patches_y / scale;
                            gw = n_patches_x / scale;
                        } else {
                            LOG_ERR("%s: vision patch grid %dx%d not divisible by scale_factor=%d\n",
                                    __func__, n_patches_x, n_patches_y, scale);
                        }
                    } else {
                        LOG_ERR("%s: invalid vision grid geometry (w=%d h=%d patch=%d scale=%d)\n",
                                __func__, image_width, image_height, params.patch_size, scale);
                    }
                } break;
            default:
                LOG_ERR("%s: unsupported vision model type %d\n",
                        __func__, static_cast<int>(ctx->model.model_type));
                gh = 0;
                gw = 0;
                break;
        }
    }

    if (out_grid_h) {
        *out_grid_h = gh;
    }
    if (out_grid_w) {
        *out_grid_w = gw;
    }
}

int vision_n_output_tokens_for_image(const struct vision_ctx * ctx, const struct vision_image_f32 * img) {
    if (!ctx) {
        LOG_ERR("%s: null vision_ctx\n", __func__);
        return -1;
    }
    const auto & params = ctx->model.hparams;
    int n_patches = 64;
    omni_model_type proj = ctx->model.model_type;

    switch (proj) {
        case MiniCPM_o:
            {
                // Use actual config value if available, otherwise fall back to hardcoded values
                if (params.minicpmv_query_num > 0) {
                    n_patches = params.minicpmv_query_num;
                } else {
                    // Fallback to hardcoded values for legacy models
                    if (params.minicpmv_version == 20) {
                        n_patches = 96;
                    } else if (params.minicpmv_version == 25) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 26) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 40) {
                        // MiniCPM-V 4.0
                        n_patches = 64;
                    } else if (params.minicpmv_version == 45) {
                        // MiniCPM-V 4.5
                        n_patches = 64;
                    } else if (params.minicpmv_version == 100045) {
                        // MiniCPM-o 4.5
                        n_patches = 64;
                    } else {
                        LOG_ERR("%s: unknown minicpmv version %d\n", __func__, params.minicpmv_version);
                        return -1;
                    }
                }
            } break;
        case MiniCPM_o_4_6:
        case MiniCPM_o_5:
            {
                int gh = 0;
                int gw = 0;
                vision_image_grid_dims(ctx, img, &gh, &gw);
                if (gh <= 0 || gw <= 0) {
                    LOG_ERR("%s: invalid computed vision grid %dx%d\n", __func__, gw, gh);
                    return -1;
                }
                n_patches = gh * gw;
            } break;
        default:
            LOG_ERR("%s: unsupported vision model type %d\n", __func__, static_cast<int>(proj));
            return -1;
    }

    return n_patches;
}

int vision_n_output_tokens(const struct vision_ctx * ctx) {
    return vision_n_output_tokens_for_image(ctx, nullptr);
}

int vision_n_mmproj_embd(const struct vision_ctx * ctx) {
    if (!ctx) {
        LOG_ERR("%s: null vision_ctx\n", __func__);
        return -1;
    }
    switch (ctx->model.model_type) {
        case MiniCPM_o:
            if (!ctx->model.mm_model_proj) {
                LOG_ERR("%s: missing mm_model_proj tensor\n", __func__);
                return -1;
            }
            return ctx->model.mm_model_proj->ne[0];
        case MiniCPM_o_4_6:
        case MiniCPM_o_5:
            if (!ctx->model.mm_ffn_down_w) {
                LOG_ERR("%s: missing mm_ffn_down_w tensor\n", __func__);
                return -1;
            }
            return ctx->model.mm_ffn_down_w->ne[1];
        default:
            LOG_ERR("%s: unknown vision model type %d\n",
                    __func__, static_cast<int>(ctx->model.model_type));
            return -1;
    }
}


//
// vision forward
//
// Shape-only inputs are marked as outputs so the graph allocator keeps their
// storage live across executions. Split transfers still belong to the scheduler.
static bool vision_set_shape_inputs(vision_ctx * ctx, ggml_cgraph * gf, int pos_w, int pos_h) {
    if (!ctx || !gf || pos_w <= 0 || pos_h <= 0) {
        LOG_ERR("%s: invalid arguments (ctx=%p gf=%p pos=%dx%d)\n",
                __func__, (const void *)ctx, (const void *)gf, pos_w, pos_h);
        return false;
    }
    const int n_pos = pos_w * pos_h;
    auto get_inp_tensor = [gf](const char * name) -> ggml_tensor * {
        ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
        if (inp == nullptr) {
            LOG_ERR("vision_set_shape_inputs: failed to get tensor %s\n", name);
            return nullptr;
        }
        if (!(inp->flags & GGML_TENSOR_FLAG_INPUT) || !(inp->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            LOG_ERR("vision_set_shape_inputs: tensor %s is not a persistent input tensor\n", name);
            return nullptr;
        }
        return inp;
    };

    auto set_input_f32 = [&get_inp_tensor](const char * name, const std::vector<float> & values) -> bool {
        ggml_tensor * cur = get_inp_tensor(name);
        if (cur == nullptr || cur->type != GGML_TYPE_F32 ||
            ggml_nelements(cur) != (int64_t)values.size()) {
            LOG_ERR("vision_set_shape_inputs: invalid f32 input tensor %s\n", name);
            return false;
        }
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        return true;
    };

    auto set_input_i32 = [&get_inp_tensor](const char * name, const std::vector<int32_t> & values) -> bool {
        ggml_tensor * cur = get_inp_tensor(name);
        if (cur == nullptr || cur->type != GGML_TYPE_I32 ||
            ggml_nelements(cur) != (int64_t)values.size()) {
            LOG_ERR("vision_set_shape_inputs: invalid i32 input tensor %s\n", name);
            return false;
        }
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        return true;
    };

    // set input per projector
    switch (ctx->model.model_type) {
        case MiniCPM_o:
            {
                if (pos_h > 1024 || pos_w > 1024) {
                    LOG_ERR("%s: legacy position grid %dx%d exceeds 1024\n", __func__, pos_w, pos_h);
                    return false;
                }
                std::vector<int32_t> positions(pos_h * pos_w);
                int bucket_coords_h[1024];
                int bucket_coords_w[1024];
                for (int i = 0; i < pos_h; i++){
                    bucket_coords_h[i] = std::floor(70.0*i/pos_h);
                }
                for (int i = 0; i < pos_w; i++){
                    bucket_coords_w[i] = std::floor(70.0*i/pos_w);
                }
                for (int i = 0, id = 0; i < pos_h; i++){
                    for (int j = 0; j < pos_w; j++){
                        positions[id++] = bucket_coords_h[i]*70 + bucket_coords_w[j];
                    }
                }
                if (!set_input_i32("positions", positions)) {
                    return false;
                }

                int embed_dim = vision_n_mmproj_embd(ctx);
                if (embed_dim <= 0 || (embed_dim % 2) != 0) {
                    LOG_ERR("%s: invalid embed_dim %d for 2D sincos pos embed\n", __func__, embed_dim);
                    return false;
                }

                auto pos_embed_t = get_2d_sincos_pos_embed(embed_dim, std::make_pair(pos_w, pos_h));

                // pos_embed is [embed_dim, n_pos, 1] — same for all batch elements (broadcast)
                std::vector<float> pos_embed(embed_dim * pos_w * pos_h);
                for(int i = 0; i < pos_w * pos_h; ++i){
                    for(int j = 0; j < embed_dim; ++j){
                        pos_embed[i * embed_dim + j] = pos_embed_t[i][j];
                    }
                }

                if (!set_input_f32("pos_embed", pos_embed)) {
                    return false;
                }
                return true;
            }
        case MiniCPM_o_4_6:
        case MiniCPM_o_5:
            {
                const int scale_factor = vision_get_scale_factor(ctx);
                const bool is_4x = (scale_factor == 2);

                std::vector<int32_t> positions(pos_h * pos_w);
                std::vector<int> bucket_coords_h(pos_h);
                std::vector<int> bucket_coords_w(pos_w);
                for (int i = 0; i < pos_h; i++) {
                    bucket_coords_h[i] = std::floor(70.0 * i / pos_h);
                }
                for (int i = 0; i < pos_w; i++) {
                    bucket_coords_w[i] = std::floor(70.0 * i / pos_w);
                }
                for (int i = 0, id = 0; i < pos_h; i++) {
                    for (int j = 0; j < pos_w; j++) {
                        positions[id++] = bucket_coords_h[i] * 70 + bucket_coords_w[j];
                    }
                }
                if (!set_input_i32("positions", positions)) {
                    return false;
                }

                const int half_h = pos_h / 2;
                const int half_w = pos_w / 2;

                auto make_ds_idx = [](int off_r, int off_c, int ds_h, int ds_w, int stride_w) {
                    std::vector<int32_t> idx(ds_h * ds_w);
                    for (int i = 0; i < ds_h; i++) {
                        for (int j = 0; j < ds_w; j++) {
                            idx[i * ds_w + j] = (2 * i + off_r) * stride_w + (2 * j + off_c);
                        }
                    }
                    return idx;
                };

                if (!is_4x) {
                    std::vector<int32_t> window_idx(n_pos);
                    std::vector<int32_t> inv_window_idx(n_pos);
                    {
                        int k = 0;
                        for (int wi = 0; wi < half_h; wi++) {
                            for (int wj = 0; wj < half_w; wj++) {
                                window_idx[k++] = (2 * wi    ) * pos_w + (2 * wj    );
                                window_idx[k++] = (2 * wi    ) * pos_w + (2 * wj + 1);
                                window_idx[k++] = (2 * wi + 1) * pos_w + (2 * wj    );
                                window_idx[k++] = (2 * wi + 1) * pos_w + (2 * wj + 1);
                            }
                        }
                        for (int i = 0; i < n_pos; i++) {
                            inv_window_idx[window_idx[i]] = i;
                        }
                    }
                    if (!set_input_i32("vit_merger_window_idx",     window_idx) ||
                        !set_input_i32("vit_merger_inv_window_idx", inv_window_idx)) {
                        return false;
                    }

                    std::vector<float> window_mask_data(n_pos * n_pos, std::numeric_limits<float>::lowest());
                    for (int wi = 0; wi < n_pos / 4; wi++) {
                        for (int i = 0; i < 4; i++) {
                            for (int j = 0; j < 4; j++) {
                                window_mask_data[(wi * 4 + i) * n_pos + (wi * 4 + j)] = 0.0f;
                            }
                        }
                    }
                    if (!set_input_f32("vit_merger_window_mask", window_mask_data)) {
                        return false;
                    }

                    auto vit_merger_ds_0 = make_ds_idx(0, 0, half_h, half_w, pos_w);
                    auto vit_merger_ds_1 = make_ds_idx(0, 1, half_h, half_w, pos_w);
                    auto vit_merger_ds_2 = make_ds_idx(1, 0, half_h, half_w, pos_w);
                    auto vit_merger_ds_3 = make_ds_idx(1, 1, half_h, half_w, pos_w);
                    if (!set_input_i32("vit_merger_ds_idx_0", vit_merger_ds_0) ||
                        !set_input_i32("vit_merger_ds_idx_1", vit_merger_ds_1) ||
                        !set_input_i32("vit_merger_ds_idx_2", vit_merger_ds_2) ||
                        !set_input_i32("vit_merger_ds_idx_3", vit_merger_ds_3)) {
                        return false;
                    }
                }

                const int merger_h = is_4x ? pos_h : half_h;
                const int merger_w = is_4x ? pos_w : half_w;
                auto merger_ds_0 = make_ds_idx(0, 0, merger_h / 2, merger_w / 2, merger_w);
                auto merger_ds_1 = make_ds_idx(0, 1, merger_h / 2, merger_w / 2, merger_w);
                auto merger_ds_2 = make_ds_idx(1, 0, merger_h / 2, merger_w / 2, merger_w);
                auto merger_ds_3 = make_ds_idx(1, 1, merger_h / 2, merger_w / 2, merger_w);
                if (!set_input_i32("merger_ds_idx_0", merger_ds_0) ||
                    !set_input_i32("merger_ds_idx_1", merger_ds_1) ||
                    !set_input_i32("merger_ds_idx_2", merger_ds_2) ||
                    !set_input_i32("merger_ds_idx_3", merger_ds_3)) {
                    return false;
                }
                return true;
            }
        default:
            LOG_ERR("%s: unknown projector type %d\n",
                    __func__, static_cast<int>(ctx->model.model_type));
            return false;
    }
}

static bool vision_legacy_grid_fits(int width, int height, int patch) {
    return patch > 0 && width / patch > 0 && height / patch > 0 &&
           width / patch <= 1024 && height / patch <= 1024;
}

static bool vision_validate_image_input(const vision_ctx * ctx, const vision_image_f32 & img, int batch_index) {
    const int patch = ctx->model.hparams.patch_size;
    if (patch <= 0 || img.nx <= 0 || img.ny <= 0 || (img.nx % patch) != 0 || (img.ny % patch) != 0) {
        LOG_ERR("%s: invalid vision image %d size %dx%d for patch_size=%d\n",
                __func__, batch_index, img.nx, img.ny, patch);
        return false;
    }
    if (is_minicpm_o_merger_vision(ctx->model)) {
        const int scale = vision_get_scale_factor(ctx);
        const int n_patches_x = img.nx / patch;
        const int n_patches_y = img.ny / patch;
        if ((scale != 2 && scale != 4) ||
            n_patches_x <= 0 || n_patches_y <= 0 ||
            (n_patches_x % scale) != 0 || (n_patches_y % scale) != 0) {
            LOG_ERR("%s: image %d patch grid %dx%d is incompatible with merger scale_factor=%d\n",
                    __func__, batch_index, n_patches_x, n_patches_y, scale);
            return false;
        }
    } else if (ctx->model.model_type == MiniCPM_o &&
               !vision_legacy_grid_fits(img.nx, img.ny, patch)) {
        LOG_ERR("%s: unsupported legacy vision patch grid for image %d\n", __func__, batch_index);
        return false;
    }
    const size_t plane_size = (size_t)img.nx * (size_t)img.ny;
    const size_t image_floats = 3 * plane_size;
    if (img.buf.size() < image_floats) {
        LOG_ERR("%s: input image %d buffer too small (%zu < %zu)\n",
                __func__, batch_index, img.buf.size(), image_floats);
        return false;
    }
    for (size_t i = 0; i < image_floats; ++i) {
        if (!std::isfinite(img.buf[i])) {
            LOG_ERR("%s: input image %d contains non-finite pixel at index %zu\n",
                    __func__, batch_index, i);
            return false;
        }
    }
    return true;
}

static bool vision_encode(vision_ctx * ctx, int n_threads, const vision_image_f32 & first,
                          const vision_image_f32_batch * batch, float * vec) {
    if (!ctx || !vec) {
        LOG_ERR("%s: null context or output buffer\n", __func__);
        return false;
    }
    const int patch = ctx->model.hparams.patch_size;
    const int batch_size = batch ? (int)batch->entries.size() : 1;
    auto entry = [&](int b) -> const vision_image_f32 & {
        return batch ? *batch->entries[b] : first;
    };
    for (int b = 0; b < batch_size; ++b) {
        if (batch && !batch->entries[b]) {
            LOG_ERR("%s: null image entry at batch index %d\n", __func__, b);
            return false;
        }
        const auto & img = entry(b);
        if (b > 0 && (img.nx != first.nx || img.ny != first.ny)) {
            LOG_ERR("%s: batch image %d has size %dx%d, expected %dx%d\n",
                    __func__, b, img.nx, img.ny, first.nx, first.ny);
            return false;
        }
        if (!vision_validate_image_input(ctx, img, b)) {
            return false;
        }
    }
    const size_t plane_size = (size_t)first.nx * (size_t)first.ny;
    const size_t image_floats = 3 * plane_size;

    std::lock_guard<std::mutex> encode_lk(ctx->encode_mtx);
    // Preprocessed images are already planar. Retain staging for callers that
    // supply normalized interleaved RGB, or for a single upload of a true batch.
    const float * pixels = first.buf.data();
    if (batch_size > 1 || !first.planar) {
        ctx->planar_input.resize(image_floats * batch_size);
        for (int b = 0; b < batch_size; ++b) {
            const auto & img = entry(b);
            float * dst = ctx->planar_input.data() + b * image_floats;
            if (img.planar) {
                std::copy_n(img.buf.data(), image_floats, dst);
            } else {
                for (size_t i = 0; i < plane_size; ++i) {
                    dst[i]                  = img.buf[3 * i];
                    dst[plane_size + i]     = img.buf[3 * i + 1];
                    dst[2 * plane_size + i] = img.buf[3 * i + 2];
                }
            }
        }
        pixels = ctx->planar_input.data();
    }

    // Acquire the shared accelerator lock/arbiter after host pixel preparation.
    const vision_htp_yield_hooks htp_hooks = ctx->htp_yield;
    const bool use_htp_arbiter = (htp_hooks.acquire != nullptr && htp_hooks.release != nullptr);
    struct VisionHtpBatonGuard {
        const vision_htp_yield_hooks * hooks = nullptr;
        bool active = false;
        VisionHtpBatonGuard(const vision_htp_yield_hooks * h, bool enable) : hooks(h) {
            if (enable && hooks && hooks->acquire && hooks->release) {
                hooks->acquire(hooks->user_data);
                active = true;
            }
        }
        ~VisionHtpBatonGuard() noexcept {
            if (active && hooks && hooks->release) {
                hooks->release(hooks->user_data);
                active = false;
            }
        }
        VisionHtpBatonGuard(const VisionHtpBatonGuard &) = delete;
        VisionHtpBatonGuard & operator=(const VisionHtpBatonGuard &) = delete;
    } htp_baton(&htp_hooks, use_htp_arbiter);

    std::unique_lock<std::mutex> compute_lk;
    if (!use_htp_arbiter && ctx->compute_mtx != nullptr) {
        const auto wait_t0 = std::chrono::steady_clock::now();
        compute_lk = std::unique_lock<std::mutex>(*ctx->compute_mtx);
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wait_t0).count();
        const uint64_t wait_ns = dt > 0 ? static_cast<uint64_t>(dt) : 0ULL;
        std::lock_guard<std::mutex> stat_lk(ctx->lock_wait_mtx);
        ++ctx->lock_wait_stats.acquires;
        ctx->lock_wait_stats.wait_ns_sum += wait_ns;
        if (wait_ns > ctx->lock_wait_stats.wait_ns_max) {
            ctx->lock_wait_stats.wait_ns_max = wait_ns;
        }
    }

    auto & cache = ctx->graph_cache;
    if (!cache.graph || cache.nx != first.nx || cache.ny != first.ny || cache.batch_size != batch_size) {
        cache = {};
        ctx->debug_print_tensors.clear();
        ggml_backend_sched_reset(ctx->sched.get());
        std::vector<const ggml_tensor *> yield_nodes;
        ggml_cgraph * graph = vision_image_build_graph(ctx, first, batch_size, &yield_nodes);
        if (!graph) {
            LOG_ERR("%s: vision_image_build_graph failed\n", __func__);
            return false;
        }
        ggml_tensor * input = ggml_graph_get_tensor(graph, "inp_raw");
        if (!input || input->type != GGML_TYPE_F32 || !(input->flags & GGML_TENSOR_FLAG_INPUT)) {
            LOG_ERR("%s: missing or invalid inp_raw tensor\n", __func__);
            return false;
        }
        if (!ggml_backend_sched_alloc_graph(ctx->sched.get(), graph)) {
            LOG_ERR("%s: ggml_backend_sched_alloc_graph failed\n", __func__);
            return false;
        }
        if (!vision_set_shape_inputs(ctx, graph, first.nx / patch, first.ny / patch)) {
            ggml_backend_sched_reset(ctx->sched.get());
            cache = {};
            LOG_ERR("%s: vision_set_shape_inputs failed\n", __func__);
            return false;
        }
        cache.graph       = graph;
        cache.pixels      = input;
        cache.nx          = first.nx;
        cache.ny          = first.ny;
        cache.batch_size  = batch_size;
        cache.yield_nodes = std::move(yield_nodes);
    }

    ggml_cgraph * gf = cache.graph;
    if (!cache.pixels || ggml_nelements(cache.pixels) != (int64_t)(image_floats * batch_size)) {
        cache = {};
        LOG_ERR("%s: cached pixel tensor element count mismatch\n", __func__);
        return false;
    }
    ggml_backend_tensor_set(cache.pixels, pixels, 0, ggml_nbytes(cache.pixels));

    // ggml_backend_cpu_set_n_threads(ctx->backend_cpu, n_threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
        }
    }

    struct VisionEvalCbCtx {
        const std::vector<const ggml_tensor *> * yield_nodes = nullptr;
        vision_htp_yield_hooks hooks{};
    };
    auto eval_cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
        auto * cb_ctx = static_cast<VisionEvalCbCtx *>(user_data);
        if (!cb_ctx || !cb_ctx->yield_nodes) {
            return !ask;
        }
        if (ask) {
            for (const ggml_tensor * cut : *cb_ctx->yield_nodes) {
                if (cut == t) {
                    return true;
                }
            }
            return false;
        }
        if (cb_ctx->hooks.should_yield && cb_ctx->hooks.yield &&
            cb_ctx->hooks.should_yield(cb_ctx->hooks.user_data)) {
            cb_ctx->hooks.yield(cb_ctx->hooks.user_data);
        }
        return true;
    };

    struct VisionEvalCbGuard {
        ggml_backend_sched_t sched = nullptr;
        bool installed = false;
        VisionEvalCbGuard(ggml_backend_sched_t s, ggml_backend_sched_eval_callback cb, void * ud, bool enable)
            : sched(s) {
            if (enable && sched && cb) {
                ggml_backend_sched_set_eval_callback(sched, cb, ud);
                installed = true;
            }
        }
        ~VisionEvalCbGuard() noexcept {
            if (installed && sched) {
                ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
                installed = false;
            }
        }
        VisionEvalCbGuard(const VisionEvalCbGuard &) = delete;
        VisionEvalCbGuard & operator=(const VisionEvalCbGuard &) = delete;
    };

    VisionEvalCbCtx eval_cb_ctx{ &cache.yield_nodes, htp_hooks };
    const bool enable_staged_yield =
        use_htp_arbiter &&
        htp_hooks.should_yield != nullptr &&
        htp_hooks.yield != nullptr &&
        !cache.yield_nodes.empty();
    VisionEvalCbGuard eval_cb_guard(ctx->sched.get(), eval_cb, &eval_cb_ctx, enable_staged_yield);

    auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_synchronize(ctx->sched.get());
        cache = {};
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }

    // print debug nodes
    if (ctx->debug_graph) {
        LOG_INF("\n\n---\n\n");
        LOG_INF("\n\nDebug graph:\n\n");
        for (ggml_tensor * t : ctx->debug_print_tensors) {
            std::vector<uint8_t> data(ggml_nbytes(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        }
    }

    // the last node is the embedding tensor
    ggml_tensor * embeddings = ggml_graph_node(gf, -1);
    if (!embeddings) {
        cache = {};
        LOG_ERR("%s: vision graph returned null output tensor\n", __func__);
        return false;
    }

    // sanity check: output shape should be [embd_dim, n_tokens, batch_size]
    const int n_tokens_out = embeddings->ne[1];
    const int expected_n_tokens_out = vision_n_output_tokens_for_image(ctx, &first);
    if (expected_n_tokens_out <= 0 || n_tokens_out != expected_n_tokens_out) {
        cache = {};
        LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
        return false;
    }

    // copy the embeddings to the location passed by the user
    // for batch>1, output is contiguous: [embd * n_tokens * batch_size]
    ggml_backend_tensor_get(embeddings, vec, 0, ggml_nbytes(embeddings));

    if (ctx->debug_graph) {
        cache = {};
    }
    return true;
}

bool vision_image_batch_encode(vision_ctx * ctx, const int n_threads, const vision_image_f32_batch * imgs, float * vec) {
    if (!ctx || !imgs || !vec || imgs->entries.empty()) {
        return false;
    }
    for (size_t b = 0; b < imgs->entries.size(); ++b) {
        if (!imgs->entries[b]) {
            LOG_ERR("%s: null image entry at batch index %zu\n", __func__, b);
            return false;
        }
    }

    const auto & first = *imgs->entries[0];
    // Pre-validate every batch entry (dimensions, merger alignment, buffer size,
    // and finiteness) before any encode writes to `vec`, preventing partial-write
    // corruption when a later entry in a merger batch fails.
    for (size_t b = 0; b < imgs->entries.size(); ++b) {
        const auto & img = *imgs->entries[b];
        if (b > 0 && (img.nx != first.nx || img.ny != first.ny)) {
            LOG_ERR("%s: batch image %zu has size %dx%d, expected %dx%d\n",
                    __func__, b, img.nx, img.ny, first.nx, first.ny);
            return false;
        }
        if (!vision_validate_image_input(ctx, img, static_cast<int>(b))) {
            return false;
        }
    }

    if (imgs->entries.size() > 1 && is_minicpm_o_merger_vision(ctx->model)) {
        const int n_embd = vision_n_mmproj_embd(ctx);
        const int n_tok = vision_n_output_tokens_for_image(ctx, &first);
        if (n_embd <= 0 || n_tok <= 0) {
            LOG_ERR("%s: invalid merger vision dimensions (embd=%d tokens=%d)\n", __func__, n_embd, n_tok);
            return false;
        }
        const size_t stride = (size_t)n_embd * (size_t)n_tok;
        for (size_t b = 0; b < imgs->entries.size(); ++b) {
            if (!vision_encode(ctx, n_threads, *imgs->entries[b], nullptr, vec + b * stride)) {
                return false;
            }
        }
        return true;
    }
    return vision_encode(ctx, n_threads, first, imgs, vec);
}

bool vision_image_encode(struct vision_ctx * ctx, const int n_threads, vision_image_f32 * img, float * vec) {
    if (!ctx || !img || !vec) {
        LOG_ERR("%s: null argument\n", __func__);
        return false;
    }
#if defined(ENABLE_COREML)
    if (!ctx->coreml_model_path.empty()) {
        LOG_INF("vision use CoreML (ANE)\n");
        vision_image_f32_batch imgs;
        imgs.entries.emplace_back(new vision_image_f32(*img));
        return vision_image_batch_encode_coreml(ctx, &imgs, vec);
    }
#endif
    return vision_encode(ctx, n_threads, *img, nullptr, vec);
}

// 🔧 [高清模式] 设置 max_slice_nums 覆盖值
void vision_set_max_slice_nums(struct vision_ctx * ctx, int max_slice_nums) {
    if (ctx) {
        ctx->max_slice_nums_override = max_slice_nums;
        LOG_INF("%s: max_slice_nums_override set to %d\n", __func__, max_slice_nums);
    }
}

// 🔧 [batch encode 开关] 设置/读取多 slice 批量编码优化
void vision_set_batch_encode(struct vision_ctx * ctx, bool enable) {
    if (ctx) {
        ctx->batch_encode = enable;
        LOG_INF("%s: vision batch encode %s\n", __func__, enable ? "enabled" : "disabled");
    }
}

bool vision_get_batch_encode(const struct vision_ctx * ctx) {
    return ctx ? ctx->batch_encode : false;
}

void vision_set_compute_mutex(struct vision_ctx * ctx, std::mutex * mtx) {
    if (ctx) {
        std::lock_guard<std::mutex> lock(ctx->encode_mtx);
        ctx->compute_mtx = mtx;
    }
}

int vision_parse_htp_stages_env(const char * raw, int max_stages) {
    const int cap = std::max(1, max_stages);
    // Default 1 (monolithic ViT inside LLM Prefill UFS bubbles): avoids rapid
    // cross-thread HTP dspqueue switching (and intermittent 1s DSPQUEUE_TIMEOUT
    // retries under oppoll=0) while still cutting ViT wait by >95%.
    // Values >= 2 opt into FLOP-balanced mid-ViT cooperative staging.
    const int def = 1;
    if (raw == nullptr) {
        return def;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return def;
    }
    errno = 0;
    char * end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (end == raw || errno == ERANGE) {
        return def;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' || val <= 0) {
        return def;
    }
    if (val > cap) {
        return cap;
    }
    return static_cast<int>(val);
}

void vision_set_htp_yield_hooks(struct vision_ctx * ctx, const struct vision_htp_yield_hooks * hooks) {
    if (!ctx) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx->encode_mtx);
    const int prev_max = ctx->htp_yield.max_stages;
    if (hooks != nullptr) {
        ctx->htp_yield = *hooks;
    } else {
        ctx->htp_yield = {};
    }
    if (ctx->htp_yield.max_stages != prev_max) {
        ctx->graph_cache = {};
    }
}

void vision_get_lock_wait_stats(const struct vision_ctx * ctx, struct vision_lock_wait_stats * out) {
    if (!out) {
        return;
    }
    *out = {};
    if (!ctx) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx->lock_wait_mtx);
    *out = ctx->lock_wait_stats;
}

void vision_reset_lock_wait_stats(struct vision_ctx * ctx) {
    if (!ctx) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx->lock_wait_mtx);
    ctx->lock_wait_stats = {};
}

const char * vision_backend_name(const struct vision_ctx * ctx) {
    if (!ctx || !ctx->backend) {
        return "none";
    }
    const char * name = ggml_backend_name(ctx->backend);
    return name ? name : "unknown";
}

//
// CoreML / ANE support
//
void vision_set_coreml_model_path(struct vision_ctx * ctx, const char * coreml_model_path) {
    if (ctx && coreml_model_path) {
        ctx->coreml_model_path = std::string(coreml_model_path);
        LOG_INF("%s: CoreML model path set to: %s\n", __func__, coreml_model_path);
    }
}

// forward declaration of the static coreml encode function (defined below)
#if defined(__APPLE__) && defined(ENABLE_COREML)
static bool vision_image_encode_coreml(float * pixel_values, int32_t * position_ids, float * pos_embed_2d, float * vec, const char * coreml_model_path);
#endif

bool vision_coreml_warmup(struct vision_ctx * ctx) {
#if defined(__APPLE__) && defined(ENABLE_COREML)
    if (!ctx || ctx->coreml_model_path.empty()) {
        return false;
    }

    LOG_INF("%s: warming up vision CoreML/ANE model...\n", __func__);
    const int64_t t_start_us = ggml_time_us();

    // ANE model fixed input shapes:
    //   pixel_values:  [1, 3, 14, 14336]
    //   position_ids:  [1, 1024]
    //   pos_embed_2d:  [1024, 1, embed_dim]
    //   output:        [1, n_query, embed_dim]
    const int embed_dim = vision_n_mmproj_embd(ctx);
    const int n_query   = vision_n_output_tokens(ctx);
    if (embed_dim <= 0 || n_query <= 0) {
        LOG_ERR("%s: invalid CoreML vision dimensions (embed_dim=%d n_query=%d)\n", __func__, embed_dim, n_query);
        return false;
    }
    const int n_pixels  = 3 * 14 * 14336;
    const int n_pos     = 1024;

    std::vector<float>   dummy_pixels(n_pixels, 0.0f);
    std::vector<int32_t> dummy_pos_ids(n_pos, 0);
    std::vector<float>   dummy_pos_embed(n_pos * embed_dim, 0.0f);
    std::vector<float>   dummy_output(n_query * embed_dim, 0.0f);

    // run a full dummy inference to trigger ANE model loading & compilation
    bool ok = vision_image_encode_coreml(
        dummy_pixels.data(), dummy_pos_ids.data(), dummy_pos_embed.data(),
        dummy_output.data(), ctx->coreml_model_path.c_str()
    );

    const int64_t t_end_us = ggml_time_us();
    if (ok) {
        LOG_INF("%s: vision CoreML/ANE warmup done in %.2f ms\n", __func__, (t_end_us - t_start_us) / 1000.0);
    } else {
        LOG_WRN("%s: vision CoreML/ANE warmup failed\n", __func__);
    }
    return ok;
#else
    (void)ctx;
    return false;
#endif
}

#if defined(ENABLE_COREML)
static bool vision_image_encode_coreml(float * pixel_values, int32_t * position_ids, float * pos_embed_2d, float * vec, const char * coreml_model_path) {
    static int flag = 0;
    static const void* coremlEncoder = NULL;
    static std::string cached_model_path = "";

    // Check if we need to load a new model
    if (flag == 0 || (coreml_model_path && cached_model_path != coreml_model_path)) {
        if (coremlEncoder) {
            omni_coreml_closeModel(coremlEncoder);
        }
        coremlEncoder = omni_coreml_loadModel(coreml_model_path);
        if (!coremlEncoder) {
            printf("Failed to load CoreML model from: %s\n", coreml_model_path ? coreml_model_path : "null");
            return false;
        }
        cached_model_path = coreml_model_path ? coreml_model_path : "";
        flag = 1;
    }
    omni_coreml_predictWith(coremlEncoder, pixel_values, position_ids, pos_embed_2d, vec);
    return true;
}
#endif

bool vision_image_batch_encode_coreml(vision_ctx * ctx, const vision_image_f32_batch * imgs_c_ptr, float * vec) {
#if defined(ENABLE_COREML)
    const vision_image_f32_batch & imgs = *imgs_c_ptr;
    int batch_size = imgs.entries.size();

    if (batch_size != 1) {
        return false; // only support batch size of 1
    }

    const auto & model   = ctx->model;
    const auto & hparams = model.hparams;

    const int image_size_width  = imgs.entries[0]->nx;
    const int image_size_height = imgs.entries[0]->ny;
    const int patch_size    = hparams.patch_size;
    if (!vision_legacy_grid_fits(image_size_width, image_size_height, patch_size)) {
        return false;
    }
    const int pos_w = image_size_width  / patch_size;
    const int pos_h = image_size_height / patch_size;

    if (pos_w * pos_h > 1024) {
        return false;
    }

    std::vector<float> inp_raw;
    std::vector<int32_t> positions;
    std::vector<float> pos_embed;

    // prepare inp_raw: rearrange image pixels into patch layout for ANE
    // ANE model expects [1, 3, 14, 14336] where patches are laid out horizontally
    {
        const int max_patches = 1024;
        const int nx = max_patches * patch_size;
        const int ny = patch_size;
        const int n = nx * ny;
        inp_raw.assign(3 * n, 0.0f);

        const auto & img = *imgs.entries[0];
        const size_t plane_size = (size_t)img.nx * img.ny;
        int patch_index = 0;
        for (int i = 0; i < image_size_height && patch_index < max_patches; i += patch_size) {
            for (int j = 0; j < image_size_width && patch_index < max_patches; j += patch_size) {
                for (int pi = 0; pi < patch_size; ++pi) {
                    for (int pj = 0; pj < patch_size; ++pj) {
                        const size_t pixel = (i + pi) * image_size_width + (j + pj);
                        const int dst_index = nx * pi + patch_index * patch_size + pj;
                        for (int c = 0; c < 3; ++c) {
                            inp_raw[c * n + dst_index] = img.buf[img.planar ? c * plane_size + pixel : 3 * pixel + c];
                        }
                    }
                }
                patch_index++;
            }
        }
    }

    // prepare position_ids
    {
        positions.assign(std::max(pos_h * pos_w, 1024), 0);
        int bucket_coords_h[1024];
        int bucket_coords_w[1024];
        for (int i = 0; i < pos_h; i++){
            bucket_coords_h[i] = std::floor(70.0*i/pos_h);
        }
        for (int i = 0; i < pos_w; i++){
            bucket_coords_w[i] = std::floor(70.0*i/pos_w);
        }
        for (int i = 0, id = 0; i < pos_h; i++){
            for (int j = 0; j < pos_w; j++){
                positions[id++] = bucket_coords_h[i]*70 + bucket_coords_w[j];
            }
        }
    }

    // prepare pos_embed_2d
    {
        int embed_dim = vision_n_mmproj_embd(ctx);
        if (embed_dim <= 0 || (embed_dim % 2) != 0) {
            LOG_ERR("%s: invalid CoreML embed_dim %d\n", __func__, embed_dim);
            return false;
        }

        auto pos_embed_t = get_2d_sincos_pos_embed(embed_dim, std::make_pair(pos_w, pos_h));

        pos_embed.assign(embed_dim * std::max(pos_w * pos_h, 1024), 0.0f);
        for(int i = 0; i < pos_w * pos_h; ++i){
            for(int j = 0; j < embed_dim; ++j){
                pos_embed[i * embed_dim + j] = pos_embed_t[i][j];
            }
        }
    }

    return vision_image_encode_coreml(inp_raw.data(), positions.data(), pos_embed.data(), vec, ctx->coreml_model_path.c_str());
#else
    (void)ctx; (void)imgs_c_ptr; (void)vec;
    LOG_ERR("%s: CoreML support not compiled. Rebuild with -DENABLE_COREML=ON\n", __func__);
    return false;
#endif
}
