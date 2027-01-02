#pragma once

// Thin wrapper around upstream stable-diffusion.cpp plus patches/sdcpp for
// text-to-image generation on Qualcomm Hexagon (HTP/NPU).
//
// This fork vendors its own (patched) ggml with the ggml-hexagon backend, so
// nothing here touches the llama.cpp-omni ggml or model stack. Everything is
// opaque and C-friendly so it can be driven from JNI or another host language.

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif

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

typedef bool (*imagegen_step_cb)(int sample_pass, int stage, int step, int steps, double elapsed_ms,
                                 void * user_data);
typedef void (*imagegen_preview_cb)(int sample_pass, int step, int width, int height,
                                    const unsigned char * rgb, void * user_data);

struct imagegen_params {
    // MOSS-Image needs several files. All are required for MOSS.
    const char * diffusion_model_path; // DiT, e.g. moss-image-sft-q4k-f16t.gguf (required)
    const char * llm_path;             // text encoder, e.g. qwen3.5-9b-q4km.gguf (required for MOSS)
    const char * vae_path;             // e.g. flux2-vae.safetensors (required)
    const char * tokenizer;            // e.g. tokenizer.json (required)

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

    // Called while the weights are being loaded, so a UI can show the first
    // part of the run instead of a spinner. Same stage/step convention as
    // imagegen_step_cb, always with stage IMAGEGEN_STAGE_LOADING. Optional.
    imagegen_step_cb on_load_step;
    void * on_load_step_user_data;

    // Appended for video models (MiniMax-H3). Existing image callers leave NULL.
    const char * audio_vae_path;        // optional audio VAE (e.g. minimax_h3_audio_vae_fp32.safetensors)
    const char * llm_vision_path;       // optional vision projector (e.g. mmproj-Qwen3VL-4B-Instruct-F16.gguf)
    const char * weights_override_path; // optional full-weight override / adapter file (pi-H3 adapter)
    const char * max_vram;              // optional per-device GiB budget for managed weights/buffers (H3 on 12GB phones)
    bool disable_prefetch;              // disable async next-segment prefetch (Android H3 defaults false; SD_H3_DISABLE_PREFETCH overrides when set)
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

    bool vae_tiling;                   // enable tiled VAE decode to bound peak memory

    // Phase announcements use pass=0, step=0, steps=0 and elapsed_ms=0.
    // Sampling begins with step=0, steps=pass length; completed steps and
    // decode tiles are 1-based. elapsed_ms is the clock delta from the sampler
    // start or the previous counted progress event. Return false to cancel.
    imagegen_step_cb on_step;
    void * on_step_user_data;

    // Called once per step with a downscaled RGB preview of the current
    // latent (PREVIEW_PROJ, no VAE). width*height*3 bytes, needs no other
    // header. Issued right before on_step.
    imagegen_preview_cb on_preview;
    void * on_preview_user_data;

    // Appended at end of struct to preserve C ABI field offsets for existing callers.
    int vae_tile_size;                 // <=0 -> sdcpp default (256 px)
    float vae_tile_overlap;            // <=0 -> sdcpp default (0.5f)
};

// Progress callback: called once before generation starts (step negotiated by
// the library API has no per-step hook); return false to cancel.
typedef bool (*imagegen_progress_cb)(int step, int steps, void * user_data);


// Optional diagnostics sink: receives one line per progress event, so an
// embedder can see which native phase produced which step/steps pair. Pass
// NULL to disable. The callback runs on the generation thread.
typedef void (*imagegen_trace_cb)(const char * line, void * user_data);
IMAGEGEN_API void imagegen_set_trace_callback(imagegen_trace_cb cb, void * user_data);

// Verifies that the host CPU supports all ARM64 ISA extensions compiled into
// imagegen's vendored ggml-cpu backend (for example armv8.2-a+dotprod+fp16 on
// Android arm64-v8a). Returns true when supported (or on baseline/non-ARM64
// builds). When unsupported, writes a NUL-terminated diagnostic to err_buf
// (if non-NULL and err_buf_size > 0) and returns false. imagegen_init*() also
// enforces this gate before touching sdcpp/ggml-cpu.
IMAGEGEN_API bool imagegen_check_cpu_support(char * err_buf, size_t err_buf_size);

// Loads the model. Returns NULL on failure.
IMAGEGEN_API struct imagegen_ctx * imagegen_init(const struct imagegen_params * params);

// Optional MoE / connectors extension (keeps imagegen_params ABI unchanged).
// When moe is NULL or moe->provider == NULL or moe->mode == 0, behaves identically
// to imagegen_init() with zero external provider calls.
struct sd_moe_provider_v1;
struct imagegen_moe_params {
    const char * embeddings_connectors_path;       // optional (required for LLaDA-Image)
    uint32_t moe_mode;                             // 0=off, 1=auto, 2=required
    uint32_t reserved;
    const struct sd_moe_provider_v1 * moe_provider;
    void * moe_session;
};
IMAGEGEN_API struct imagegen_ctx * imagegen_init_with_moe(const struct imagegen_params * params,
                                                          const struct imagegen_moe_params * moe);

// Same ABI for existing callers. The optional override is consumed on first
// Hexagon registration, before the model (with or without MoE) is initialized.
IMAGEGEN_API struct imagegen_ctx * imagegen_init_with_mbuf(const struct imagegen_params * params,
                                                           const struct imagegen_moe_params * moe,
                                                           const char * hexagon_mbuf);

// Versioned append-only runtime configuration for imagegen_init_v2().
// Keeps imagegen_params and legacy imagegen_init* entrypoints 100% ABI-compatible
// while eliminating process-global setenv() mutations across co-resident runtimes.
#define IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION 1u

struct imagegen_runtime_config_v1 {
    uint32_t abi_version;           // must equal IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION
    uint32_t struct_bytes;          // sizeof(struct imagegen_runtime_config_v1)
    const char * hexagon_mbuf;      // NULL or "" -> SD_HEXAGON_MBUF / arch default
    int32_t hexagon_hostbuf;        // -1=unset, 0=off, 1=on
    int32_t hexagon_conv2d;         // -1=unset, 0=off, 1=on
    int32_t hexagon_parallel_load;  // -1=unset, 0=off, 1=on
    int32_t capacity_margin_mb;     // <=0=unset (SD_CAPACITY_MARGIN_MB / 512 MiB)
    int32_t te_cut_stride;          // <=0=unset (SD_TE_CUT_STRIDE / 8)
    int32_t profile_segments;       // -1=unset, 0=off, 1=on
    int32_t hexagon_oppoll;         // -1=unset, 0=off, 1..10000000=on/polling value
    int32_t hexagon_profile;        // -1=unset, 0=off, 1=basic, 2=pmu, 3=trace
    int32_t hexagon_batch_stats;    // -1=unset, 0=off, 1=on
};

static inline void imagegen_runtime_config_v1_init(struct imagegen_runtime_config_v1 * cfg) {
    if (cfg == NULL) {
        return;
    }
    cfg->abi_version           = IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION;
    cfg->struct_bytes          = (uint32_t)sizeof(struct imagegen_runtime_config_v1);
    cfg->hexagon_mbuf          = NULL;
    cfg->hexagon_hostbuf       = -1;
    cfg->hexagon_conv2d        = -1;
    cfg->hexagon_parallel_load = -1;
    cfg->capacity_margin_mb    = 0;
    cfg->te_cut_stride         = 0;
    cfg->profile_segments      = -1;
    cfg->hexagon_oppoll        = -1;
    cfg->hexagon_profile       = -1;
    cfg->hexagon_batch_stats   = -1;
}

IMAGEGEN_API struct imagegen_ctx * imagegen_init_v2(const struct imagegen_params * params,
                                                    const struct imagegen_moe_params * moe,
                                                    const struct imagegen_runtime_config_v1 * runtime_cfg);

// Versioned device capability contract for ImageGen (append-only C POD).
// Carries sanitized device capability facts across the shared-library boundary
// without coupling libimagegen.so to libmobiinfer.so's C++ ABI.
#define IMAGEGEN_CAPABILITY_CONFIG_ABI_VERSION 1u
#define IMAGEGEN_POLICY_RESOLUTION_ABI_VERSION 1u

// Explicit 4-tier Hexagon VMEM budget classification.
// Wire values MUST stay 1:1 with Android VmemTier.nativeCode.
typedef enum imagegen_vmem_tier {
    IMAGEGEN_VMEM_TIER_NONE        = 0,
    IMAGEGEN_VMEM_TIER_CONSTRAINED = 1,
    IMAGEGEN_VMEM_TIER_STANDARD    = 2,
    IMAGEGEN_VMEM_TIER_HIGH        = 3,
} imagegen_vmem_tier;

// Mirrors common/ram_tier.h (mobiinfer::RamTier) and Android RamTier ordinal values.
typedef enum imagegen_ram_tier {
    IMAGEGEN_RAM_TIER_UNKNOWN  = 0,
    IMAGEGEN_RAM_TIER_LE_6G    = 1,
    IMAGEGEN_RAM_TIER_8G       = 2,
    IMAGEGEN_RAM_TIER_12G      = 3,
    IMAGEGEN_RAM_TIER_16G      = 4,
    IMAGEGEN_RAM_TIER_24G_PLUS = 5,
} imagegen_ram_tier;

// Backend probe status values matching CapabilityStatus wire semantics.
typedef enum imagegen_backend_status {
    IMAGEGEN_BACKEND_STATUS_UNKNOWN     = 0,
    IMAGEGEN_BACKEND_STATUS_READY       = 1,
    IMAGEGEN_BACKEND_STATUS_NOT_PRESENT = 2,
    IMAGEGEN_BACKEND_STATUS_UNSUPPORTED = 3,
    IMAGEGEN_BACKEND_STATUS_FAILED      = 4,
    IMAGEGEN_BACKEND_STATUS_PENDING     = 5,
} imagegen_backend_status;

typedef enum imagegen_policy_status {
    IMAGEGEN_POLICY_OK                   = 0,
    IMAGEGEN_POLICY_ERR_NULL_ARG         = 1,
    IMAGEGEN_POLICY_ERR_STRUCT_TOO_SMALL = 2,
    IMAGEGEN_POLICY_ERR_INVALID_VERSION  = 3,
    IMAGEGEN_POLICY_ERR_INVALID_ENUM     = 4,
    IMAGEGEN_POLICY_ERR_UNSUPPORTED_ARCH = 5,
} imagegen_policy_status;

typedef enum imagegen_resolved_backend {
    IMAGEGEN_BACKEND_CPU     = 0,
    IMAGEGEN_BACKEND_HEXAGON = 1,
    IMAGEGEN_BACKEND_VULKAN  = 2,
} imagegen_resolved_backend;

// Bitflags for imagegen_capability_config_v1.flags. Unknown higher bits are
// ignored for forward compatibility and reported via IMAGEGEN_POLICY_NOTE_UNKNOWN_FLAGS_IGNORED.
enum {
    IMAGEGEN_CAP_FLAG_NONE                = 0u,
    IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP  = 1u << 0,
    IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED  = 1u << 1,
    IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED = 1u << 2,
    IMAGEGEN_CAP_FLAG_VULKAN_QUARANTINED  = 1u << 3,
    IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE = 1u << 4,
};

#define IMAGEGEN_CAP_KNOWN_FLAGS_MASK \
    (IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP | \
     IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED | \
     IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED | \
     IMAGEGEN_CAP_FLAG_VULKAN_QUARANTINED | \
     IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE)

// Informational bitflags returned in imagegen_policy_resolution_v1.notes_flags.
enum {
    IMAGEGEN_POLICY_NOTE_NONE                       = 0u,
    IMAGEGEN_POLICY_NOTE_FORWARD_VERSION_DOWNGRADED = 1u << 0,
    IMAGEGEN_POLICY_NOTE_UNKNOWN_FLAGS_IGNORED      = 1u << 1,
    IMAGEGEN_POLICY_NOTE_HYPEROS_DMABUF_CAPPED      = 1u << 2,
    IMAGEGEN_POLICY_NOTE_HEXAGON_REJECTED_LOW_ARCH  = 1u << 3,
    IMAGEGEN_POLICY_NOTE_HEXAGON_QUARANTINED        = 1u << 4,
    IMAGEGEN_POLICY_NOTE_VULKAN_QUARANTINED         = 1u << 5,
    IMAGEGEN_POLICY_NOTE_VMEM_AUTO_DERIVED          = 1u << 6,
    IMAGEGEN_POLICY_NOTE_LOW_MEMORY_CLAMPED         = 1u << 7,
};

struct imagegen_capability_config_v1 {
    uint32_t struct_size;     // >= sizeof(struct imagegen_capability_config_v1)
    uint32_t abi_version;     // >= 1; higher versions safely read the v1 prefix
    uint32_t ram_tier;        // imagegen_ram_tier
    uint32_t vmem_tier;       // imagegen_vmem_tier (NONE = derive automatically)
    int32_t  hexagon_arch;    // 0 = unknown/absent; >= 73 supported; (0, 73) rejected
    uint32_t hexagon_status;  // imagegen_backend_status
    uint32_t vulkan_status;   // imagegen_backend_status
    uint32_t flags;           // IMAGEGEN_CAP_FLAG_* bitmask
    uint64_t reserved[4];     // must be zero-initialized for forward compatibility
};

struct imagegen_policy_resolution_v1 {
    uint32_t struct_size;               // >= sizeof(struct imagegen_policy_resolution_v1)
    uint32_t abi_version;               // IMAGEGEN_POLICY_RESOLUTION_ABI_VERSION
    uint32_t effective_vmem_tier;       // imagegen_vmem_tier
    uint32_t preferred_backend;         // imagegen_resolved_backend
    uint32_t recommended_htp_sessions;  // 0, 1, or 2
    uint32_t allow_hexagon;             // 0 or 1
    uint32_t allow_vulkan;              // 0 or 1
    uint32_t force_vae_tiling;          // 0 or 1
    int32_t  recommended_tile_size;     // 0 (auto/untiled), 256, 384, or 576
    int32_t  capacity_margin_mb;        // >0 explicit override or 0 (default)
    int64_t  mbuf_dyn_bytes;            // derived dynamic MBUF budget in bytes
    uint32_t notes_flags;               // IMAGEGEN_POLICY_NOTE_* bitmask
    uint32_t status_code;               // imagegen_policy_status
    char     hexagon_mbuf[32];          // NUL-terminated MBUF spec ("" = arch default)
    uint64_t reserved[2];               // zero-filled
};

static inline void imagegen_capability_config_v1_init(struct imagegen_capability_config_v1 * cfg) {
    if (cfg == NULL) {
        return;
    }
    cfg->struct_size    = (uint32_t)sizeof(struct imagegen_capability_config_v1);
    cfg->abi_version    = IMAGEGEN_CAPABILITY_CONFIG_ABI_VERSION;
    cfg->ram_tier       = (uint32_t)IMAGEGEN_RAM_TIER_UNKNOWN;
    cfg->vmem_tier      = (uint32_t)IMAGEGEN_VMEM_TIER_NONE;
    cfg->hexagon_arch   = 0;
    cfg->hexagon_status = (uint32_t)IMAGEGEN_BACKEND_STATUS_UNKNOWN;
    cfg->vulkan_status  = (uint32_t)IMAGEGEN_BACKEND_STATUS_UNKNOWN;
    cfg->flags          = IMAGEGEN_CAP_FLAG_NONE;
    cfg->reserved[0]    = 0u;
    cfg->reserved[1]    = 0u;
    cfg->reserved[2]    = 0u;
    cfg->reserved[3]    = 0u;
}

static inline void imagegen_policy_resolution_v1_init(struct imagegen_policy_resolution_v1 * res) {
    size_t i = 0;
    if (res == NULL) {
        return;
    }
    res->struct_size              = (uint32_t)sizeof(struct imagegen_policy_resolution_v1);
    res->abi_version              = IMAGEGEN_POLICY_RESOLUTION_ABI_VERSION;
    res->effective_vmem_tier      = (uint32_t)IMAGEGEN_VMEM_TIER_NONE;
    res->preferred_backend        = (uint32_t)IMAGEGEN_BACKEND_CPU;
    res->recommended_htp_sessions = 0u;
    res->allow_hexagon            = 0u;
    res->allow_vulkan             = 0u;
    res->force_vae_tiling         = 1u;
    res->recommended_tile_size    = 256;
    res->capacity_margin_mb       = 0;
    res->mbuf_dyn_bytes           = 0;
    res->notes_flags              = IMAGEGEN_POLICY_NOTE_NONE;
    res->status_code              = (uint32_t)IMAGEGEN_POLICY_OK;
    for (i = 0; i < sizeof(res->hexagon_mbuf); ++i) {
        res->hexagon_mbuf[i] = '\0';
    }
    res->reserved[0] = 0u;
    res->reserved[1] = 0u;
}

// Validates a versioned capability config and resolves explicit VMEM/session
// policy into *out. Callers must initialize out->struct_size via
// imagegen_policy_resolution_v1_init(out) before calling. Returns an
// imagegen_policy_status code (IMAGEGEN_POLICY_OK == 0 on success).
IMAGEGEN_API uint32_t imagegen_resolve_policy_v1(
    const struct imagegen_capability_config_v1 * cfg,
    struct imagegen_policy_resolution_v1 * out);

// Validates cfg and applies the resolved VMEM/MBUF/headroom defaults onto
// runtime_cfg atomically (leaving runtime_cfg unchanged on any error). Preserves
// any non-empty caller-supplied runtime_cfg->hexagon_mbuf or explicit positive
// capacity_margin_mb / non-negative hexagon_oppoll override. resolution_out may
// be NULL; when non-NULL its struct_size must be initialized beforehand.
IMAGEGEN_API uint32_t imagegen_apply_capability_config_v1(
    const struct imagegen_capability_config_v1 * cfg,
    struct imagegen_runtime_config_v1 * runtime_cfg,
    struct imagegen_policy_resolution_v1 * resolution_out);

IMAGEGEN_API void imagegen_free(struct imagegen_ctx * ctx);

// Generates one image and writes it as PNG to out_png_path.
// Returns true on success. On failure *err (if non-NULL) receives a short
// message describing the reason.
// seed_out (optional) receives the seed the image was actually drawn with, so
// callers can display it and reproduce the result later.
IMAGEGEN_API bool imagegen_generate(struct imagegen_ctx * ctx,
                                    const struct imagegen_gen_params * params,
                                    const char * out_png_path,
                                    imagegen_progress_cb cb,
                                    void * cb_user_data,
                                    const char ** err,
                                    int64_t * seed_out);

// Returns the detected model version name, or "Unknown".
IMAGEGEN_API const char * imagegen_model_version(const struct imagegen_ctx * ctx);

// ---------------------------------------------------------------------------
// Video generation (MiniMax-H3 / MiniMax-H3 pi-H3 adapters)
// ---------------------------------------------------------------------------

struct imagegen_lora {
    const char * path;
    float weight;
};

struct imagegen_video_gen_params {
    const char * prompt;
    int width;                 // <=0 -> 512
    int height;                // <=0 -> 288
    int frames;                // total frames, e.g. 56 for 2s at 24fps (17k+5 grid)
    int fps;                   // <=0 -> 24
    int steps;                 // <=0 -> model default
    float cfg_scale;           // <=0 -> model default
    float flow_shift;          // <=0 -> model default
    int64_t seed;              // <0 -> random 32-bit
    const float * sigmas;      // optional custom sigma schedule (count includes terminal 0)
    int sigmas_count;
    bool vae_tiling;
    bool temporal_tiling;
    int vae_tile_size;         // <=0 -> sdcpp default (256 px); square tile size in pixels
    int vae_tile_width;        // <=0 -> vae_tile_size
    int vae_tile_height;       // <=0 -> vae_tile_size
    float vae_tile_overlap;    // <=0 -> 0.5 (sdcpp CLI default); spatial tile overlap factor
    const char * extra_tiling_args; // e.g. "temporal_tile_frames=4,temporal_tile_overlap=1"
    const struct imagegen_lora * loras; // optional LoRA adapters (path + weight)
    int lora_count;

    imagegen_step_cb on_step;
    void * on_step_user_data;
};

struct imagegen_video_result {
    int width;
    int height;
    int frames;
    unsigned char * rgb;       // frames * width * height * 3, frame-major RGB24
    float * pcm;               // interleaved samples
    uint32_t sample_rate;
    uint32_t channels;
    uint64_t sample_count;     // samples per channel
    int64_t seed;              // actual seed used when params.seed < 0
};

IMAGEGEN_API bool imagegen_generate_video(struct imagegen_ctx * ctx,
                                          const struct imagegen_video_gen_params * params,
                                          struct imagegen_video_result * result,
                                          const char ** err);
IMAGEGEN_API void imagegen_free_video_result(struct imagegen_video_result * result);

#ifdef __cplusplus
}
#endif
