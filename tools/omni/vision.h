#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include <memory>
#include <mutex>

struct vision_ctx;

struct vision_image_size {
    int width;
    int height;
};

// RGB uint8 image
struct vision_image_u8 {
    int nx;
    int ny;

    std::vector<uint8_t> buf;
};

// For images, buf.size() == nx*ny*3
//     Interleaved RGB by default, or planar R/G/B after vision_image_preprocess.
// For audio, only one channel is used, buf.size() == nx*ny
//     nx will be n_frames and ny will be n_mel
struct vision_image_f32 {
    int nx;
    int ny;

    std::vector<float> buf;
    bool planar = false;
};

// forward declarations for deleters
void vision_image_u8_free(struct vision_image_u8  * img);
void vision_image_f32_free(struct vision_image_f32 * img);

struct vision_image_u8_deleter {
    void operator()(vision_image_u8 * val) { vision_image_u8_free(val); }
};
typedef std::unique_ptr<vision_image_u8, vision_image_u8_deleter> vision_image_u8_ptr;
struct vision_image_u8_batch {
    std::vector<vision_image_u8_ptr> entries;
};

struct vision_image_f32_deleter {
    void operator()(vision_image_f32 * val) { vision_image_f32_free(val); }
};
typedef std::unique_ptr<vision_image_f32, vision_image_f32_deleter> vision_image_f32_ptr;
struct vision_overview_pool;
struct vision_image_f32_batch {
    vision_image_f32_batch() = default;
    vision_image_f32_batch(vision_image_f32_batch &&) = default;
    vision_image_f32_batch & operator=(vision_image_f32_batch &&) = default;
    ~vision_image_f32_batch();

    std::vector<vision_image_f32_ptr> entries;

    // for llava-uhd style models, we need to know the grid size
    // note: entries.size() == grid_x * grid_y + 1 (one overview image)
    int grid_x = 0;
    int grid_y = 0;

    vision_image_f32_batch clone() const {
        vision_image_f32_batch new_batch;
        new_batch.grid_x = grid_x;
        new_batch.grid_y = grid_y;
        new_batch.entries.reserve(entries.size());
        for (const auto & entry : entries) {
            new_batch.entries.emplace_back(new vision_image_f32(*entry));
        }
        return new_batch;
    }

private:
    // Return the overview allocation to its context when a one-image batch
    // goes out of scope, even when the caller creates a fresh batch per frame.
    std::weak_ptr<vision_overview_pool> overview_pool;
    friend bool vision_image_preprocess(vision_ctx *, const vision_image_u8 *, vision_image_f32_batch *);
};

struct vision_context_params {
    bool use_gpu = true;
    enum ggml_log_level verbosity = GGML_LOG_LEVEL_INFO;
    const char * coreml_model_path = nullptr; // path to CoreML model (.mlmodelc) for ANE acceleration
    bool allow_htp_shared = false;            // opt-in shared HTP* backend when serialized via compute_mtx
    std::mutex * compute_mtx = nullptr;       // shared mutex serializing HTP* compute against LLM
    ggml_backend_dev_t init_device = nullptr; // pinned accelerator for parallel Omni init
    std::mutex * vulkan_mtx = nullptr;        // shared mutex serializing Vulkan* init/compute against APM & Token2Wav
};


//
// vision functions
//

// vision layers
struct vision_ctx * vision_init(const char * fname, struct vision_context_params ctx_params);
void vision_free(struct vision_ctx * ctx);

// vision processor
void vision_image_u8_free(struct vision_image_u8  * img);
void vision_image_f32_free(struct vision_image_f32 * img);
struct vision_image_u8        * vision_image_u8_init (void);
struct vision_image_f32       * vision_image_f32_init(void);
struct vision_image_f32_batch * vision_image_f32_batch_init(void);

// Returns the packed RGB24 byte count for a bounded live frame, or zero for invalid dimensions.
size_t vision_live_rgb24_size(int width, int height);

// decode an encoded image (PNG/JPEG/...) from memory into a vision_image_u8
bool vision_image_load_from_bytes(const unsigned char * bytes, size_t bytes_length, struct vision_image_u8 * img);

// vision query
int  vision_n_output_tokens(const struct vision_ctx * ctx);
int  vision_n_output_tokens_for_image(const struct vision_ctx * ctx, const struct vision_image_f32 * img);
void vision_image_grid_dims(const struct vision_ctx * ctx, const struct vision_image_f32 * img, int * out_grid_h, int * out_grid_w);
int  vision_get_scale_factor(const struct vision_ctx * ctx);
int  vision_n_mmproj_embd(const struct vision_ctx * ctx);

// Replaces the batch contents, reusing its image buffers when possible.
bool vision_image_preprocess(struct vision_ctx * ctx, const struct vision_image_u8 * img, struct vision_image_f32_batch * res_imgs );

// vision forward
bool vision_image_encode      (struct vision_ctx * ctx, int n_threads, struct vision_image_f32 * img, float * vec);
bool vision_image_batch_encode(struct vision_ctx * ctx, int n_threads, const struct vision_image_f32_batch * imgs, float * vec);

// batch encode 开关：是否对多个尺寸相同的 slice 启用批量编码优化
// 默认关闭；只有大图/高清高刷等 slice 数较多的场景才建议开启
void vision_set_batch_encode(struct vision_ctx * ctx, bool enable);
bool vision_get_batch_encode(const struct vision_ctx * ctx);

// Bind or update the optional compute mutex serializing shared accelerator (e.g. HTP0) execution
void vision_set_compute_mutex(struct vision_ctx * ctx, std::mutex * mtx);
const char * vision_backend_name(const struct vision_ctx * ctx);

// CoreML / ANE support
void vision_set_coreml_model_path(struct vision_ctx * ctx, const char * coreml_model_path);
bool vision_coreml_warmup(struct vision_ctx * ctx);
bool vision_image_batch_encode_coreml(struct vision_ctx * ctx, const struct vision_image_f32_batch * imgs, float * vec);

// Cooperative shared-HTP baton + stage-yield hooks (replaces coarse compute_mtx when set).
struct vision_htp_yield_hooks {
    void * user_data = nullptr;
    void (*acquire)(void * user_data) = nullptr;
    bool (*should_yield)(void * user_data) = nullptr;
    void (*yield)(void * user_data) = nullptr;
    void (*release)(void * user_data) = nullptr;
    // Target number of compute stages per frame (0 = auto / OMNI_VISION_HTP_STAGES,
    // default 1 = monolithic inside LLM UFS bubbles; >=2 = opt-in FLOP-balanced staging).
    int max_stages = 0;
};

struct vision_lock_wait_stats {
    uint64_t acquires = 0;
    uint64_t wait_ns_sum = 0;
    uint64_t wait_ns_max = 0;
};

void vision_set_htp_yield_hooks(struct vision_ctx * ctx, const struct vision_htp_yield_hooks * hooks);
int  vision_parse_htp_stages_env(const char * raw, int max_stages);
void vision_get_lock_wait_stats(const struct vision_ctx * ctx, struct vision_lock_wait_stats * out);
void vision_reset_lock_wait_stats(struct vision_ctx * ctx);
