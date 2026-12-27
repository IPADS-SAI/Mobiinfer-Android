#pragma once

// Thin wrapper around the sdcpp-hexagon fork of stable-diffusion.cpp for
// text-to-image generation on Qualcomm Hexagon (HTP/NPU).
//
// This fork vendors its own (patched) ggml with the ggml-hexagon backend, so
// nothing here touches the llama.cpp-omni ggml or model stack. Everything is
// opaque and C-friendly so it can be driven from JNI or another host language.

#include <cstdint>

#ifndef IMAGEGEN_API
#ifdef _WIN32
#define IMAGEGEN_API __declspec(dllexport)
#else
#define IMAGEGEN_API __attribute__((visibility("default")))
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct imagegen_ctx;

// One LoRA adapter applied for a single generation. Paths point at local
// .safetensors files; weight follows sdcpp's multiplier convention (-2..2,
// 0 disables the adapter). High-noise only matters for split high/low models.
struct imagegen_lora {
    const char * path;
    float weight;
    bool is_high_noise;
};

typedef bool (*imagegen_step_cb)(int sample_pass, int stage, int step, int steps, double elapsed_ms,
                                 void * user_data);
typedef void (*imagegen_preview_cb)(int sample_pass, int step, int width, int height,
                                    const unsigned char * rgb, void * user_data);

struct imagegen_params {
    // MOSS-Image needs several files. All are required for MOSS.
    const char * diffusion_model_path; // DiT, e.g. moss-image-sft-q4k-f16t.gguf (required)
    const char * llm_path;             // text encoder, e.g. qwen3.5-9b-q4km.gguf (required for MOSS)
    const char * t5xxl_path;           // T5/UMT5 encoder, e.g. umt5-xxl-encoder-Q4_K_M.gguf (required for Wan)
    const char * vae_path;             // e.g. flux2-vae.safetensors (required)
    const char * taesd_path;           // optional TAE / TAEHV lightweight decoder; sets use_tae
    const char * tokenizer;            // e.g. tokenizer.json (required)
    // Optional vision tower (mmproj GGUF) for edit models that take reference
    // images through a VLM encoder (Qwen-Image 2.1, Krea 2). NULL -> none.
    const char * llm_vision_path;

    int n_threads;                     // <=0 -> physical cores
    const char * wtype;                // weight type string, e.g. "auto"; NULL -> auto
    // Per-module backend placement, e.g. "diffusion=HTP0,te=cpu,vae=HTP0".
    // NULL -> library default (auto). For hexagon the recommended value keeps
    // the text encoder on CPU and runs DiT + VAE on the NPU.
    const char * backend;              // e.g. "diffusion=HTP0,te=cpu,vae=HTP0"
    bool enable_mmap;                  // mmap weights from disk instead of reading
    // "on" / "off" / "auto", or per-module assignments such as "vae=on". NULL or
    // empty keeps sdcpp's own probe, which currently declines the direct conv
    // path on HTP. Setting "vae=on" is how a caller opts into it.
    const char * conv_direct_mode;
    // Free the TE params+buffers after the prompt is encoded (saves memory,
    // re-loads TE on the next prompt). Useful on memory-tight devices.
    bool release_te_after_encode;
    // A draw drops the text encoder once the prompt is encoded and loads it
    // again for the next prompt (its reload is reported as IMAGEGEN_STAGE_ENCODING).
    // This keeps the encoder resident while the diffusion model runs, for hosts
    // that would rather not pay the reload per prompt.
    bool keep_te_after_encode;
    // Per-module params backend, e.g. "diffusion=cpu,te=cpu,vae=cpu". Setting
    // it disables sdcpp's auto-fit entirely (auto_fit_enabled requires an empty
    // params_backend), so [backend] is used exactly as given. That is how the
    // text encoder is pinned to the NPU while the diffusion weights stay in RAM.
    const char * params_backend;

    // Optional Hexagon DSP arch (e.g. "v85", "v81", "v79") scoped exclusively
    // to sdcpp's vendored ggml-hexagon backend so process-global
    // GGML_HEXAGON_ARCH is not mutated. NULL or "" lets the DSP auto-detect.
    const char * hexagon_arch;

    // Flash attention override via flash_attn_mode: <0 leaves sdcpp's auto
    // probe in charge, 0 forces "off", 1 forces "on". DiT edit models
    // (Qwen-Image, Krea 2, FLUX.2/3) spend most of their time in attention.
    int flash_attn;

    // Called while the weights are being loaded, so a UI can show the first
    // part of the run instead of a spinner. Same stage/step convention as
    // imagegen_step_cb, always with stage IMAGEGEN_STAGE_LOADING. Optional.
    imagegen_step_cb on_load_step;
    void * on_load_step_user_data;
};

// sample_pass counts sampling batches inside one generate_image() call (a
// refiner or a second guidance pass starts a new one); preview only carries
// frames for pass 1, because a later pass starts from noise again and would
// flash the picture back to a blur.
// stage: which phase of the run produced this event, as imagegen_stage_t
// (declared below). A sampling pass reports its denoising steps (step/steps),
// the VAE decode reports its tile grid (also step/steps) - do not mix them.
typedef enum imagegen_stage_t {
    IMAGEGEN_STAGE_LOADING   = 0,  // weights / context being created
    IMAGEGEN_STAGE_ENCODING  = 1,  // text encoder running
    IMAGEGEN_STAGE_SAMPLING  = 2,  // denoising loop, the "real" steps
    IMAGEGEN_STAGE_DECODING  = 3,  // VAE decode (tiled: one event per tile)
    IMAGEGEN_STAGE_DONE      = 4,
} imagegen_stage_t;

struct imagegen_gen_params {
    // Optional LoRA adapters, applied before sampling and stacked in order.
    const imagegen_lora * loras;
    int lora_count;
    const char * prompt;
    const char * negative_prompt;      // NULL -> empty

    int width;                         // <=0 -> 512
    int height;                        // <=0 -> 512
    int steps;                         // <=0 -> model default (8 for MOSS)
    float cfg_scale;                   // <=0 -> model default (3.0 for MOSS)
    // <0 -> pick a random seed in 32-bit range. sdcpp takes the seed as a
    // uint64 (and seeds only the low 32 bits), so a 64-bit value would not be
    // reproducible; callers must pass something < 2^32.
    int64_t seed;

    // Optional image-to-image input. Packed RGB8, init_width * init_height * 3
    // bytes. When non-NULL the run starts from this image instead of noise and
    // uses denoise_strength (<=0 or >=1 -> full denoise).
    const unsigned char * init_image_rgb;
    int init_width;
    int init_height;
    float denoise_strength;

    // Optional inpainting mask, one byte per pixel (mask_width * mask_height,
    // must match the init image). White (255) repaints, black (0) keeps the
    // init pixels; the decoded result is blended with the init image through
    // the mask after VAE decode. Requires init_image_rgb.
    const unsigned char * mask_image;
    int mask_width;
    int mask_height;

    // Optional reference images for edit models (FLUX.2/3 Klein, Qwen-Image
    // 2.1, Krea 2). Each entry is packed RGB8; widths/heights arrays hold the
    // per-image dimensions. reference_args, when non-NULL, is passed verbatim
    // as sdcpp's ref_image_args (e.g. "preset=qwen"); NULL lets the model pick
    // its own default preset.
    const unsigned char * const * reference_images_rgb;
    const int * reference_widths;
    const int * reference_heights;
    int reference_count;
    const char * reference_args;

    // Optional sampler override, e.g. "euler" or "dpm++2m"; NULL or "" keeps
    // the model's default. Any string str_to_sample_method() rejects is an
    // error rather than a silent fallback.
    const char * sample_method;
    // Distilled guidance (model-specific, e.g. 3.5 for FLUX.2 Klein). <=0
    // keeps sdcpp's default.
    float guidance;

    bool vae_tiling;                   // enable tiled VAE decode to bound peak memory
    // Optional tiled decode geometry. tile_size <= 0 leaves the sdcpp default.
    int vae_tile_size;
    float vae_tile_overlap;

    // Called once per denoising step (after the preview projection exists):
    // step/steps describe the current sampling pass, elapsed_ms is the time of
    // the step that just finished. Return false to cancel the generation.
    imagegen_step_cb on_step;
    void * on_step_user_data;

    // Called once per step with a downscaled RGB preview of the current
    // latent (PREVIEW_PROJ, no VAE). width*height*3 bytes, needs no other
    // header. Issued right before on_step.
    imagegen_preview_cb on_preview;
    void * on_preview_user_data;
};

// Progress callback: called once before generation starts (step negotiated by
// the library API has no per-step hook); return false to cancel.
typedef bool (*imagegen_progress_cb)(int step, int steps, void * user_data);


// Optional diagnostics sink: receives one line per progress event, so an
// embedder can see which native phase produced which step/steps pair. Pass
// NULL to disable. The callback runs on the generation thread.
typedef void (*imagegen_trace_cb)(const char * line, void * user_data);
IMAGEGEN_API void imagegen_set_trace_callback(imagegen_trace_cb cb, void * user_data);

// Loads the model. Returns NULL on failure.
IMAGEGEN_API imagegen_ctx * imagegen_init(const imagegen_params * params);
IMAGEGEN_API void imagegen_free(imagegen_ctx * ctx);

// Generates one image and writes it as PNG to out_png_path.
// Returns true on success. On failure *err (if non-NULL) receives a short
// message describing the reason.
// seed_out (optional) receives the seed the image was actually drawn with, so
// callers can display it and reproduce the result later.
IMAGEGEN_API bool imagegen_generate(imagegen_ctx * ctx,
                                    const imagegen_gen_params * params,
                                    const char * out_png_path,
                                    imagegen_progress_cb cb,
                                    void * cb_user_data,
                                    const char ** err,
                                    int64_t * seed_out);

// Returns the detected model version name, or "Unknown".
IMAGEGEN_API const char * imagegen_model_version(const imagegen_ctx * ctx);

// True when the loaded checkpoint is a video model (Wan 2.1/2.2, LTX, ...).
IMAGEGEN_API bool imagegen_supports_video(const imagegen_ctx * ctx);

struct imagegen_video_params {
    const imagegen_lora * loras;
    int lora_count;
    const char * prompt;
    const char * negative_prompt;      // NULL -> empty
    int width;                         // <=0 -> 512
    int height;                        // <=0 -> 512
    int frames;                        // <=0 -> 33 (Wan needs 4n+1)
    int fps;                           // <=0 -> 16
    int steps;                         // <=0 -> 20
    float cfg_scale;                   // <=0 -> model default
    float flow_shift;                  // <=0 -> model default
    int64_t seed;                      // <0 -> random 32-bit
    const char * sample_method;        // NULL/"" -> model default (euler for Wan)
    bool vae_tiling;
    int vae_tile_size;
    float vae_tile_overlap;
    imagegen_step_cb on_step;
    void * on_step_user_data;
    imagegen_preview_cb on_preview;
    void * on_preview_user_data;
};

// Owns packed RGB24 frames (frame_count * width * height * 3 bytes).
struct imagegen_video_result {
    int width;
    int height;
    int frame_count;
    int fps;
    unsigned char * rgb;
    size_t rgb_size;
};

// Generates a video clip. The caller releases the result with
// imagegen_free_video_result().
IMAGEGEN_API bool imagegen_generate_video(imagegen_ctx * ctx,
                                          const imagegen_video_params * params,
                                          imagegen_video_result * out,
                                          const char ** err,
                                          int64_t * seed_out);
IMAGEGEN_API void imagegen_free_video_result(imagegen_video_result * result);

#ifdef __cplusplus
}
#endif
