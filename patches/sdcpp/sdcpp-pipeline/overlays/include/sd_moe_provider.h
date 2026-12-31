#pragma once

/* Pure C ABI between stable-diffusion.cpp and an external MoE executor
 * (e.g. Mobiinfer-Android).
 *
 * Rules:
 *   - Fixed-width integers and explicit struct_bytes/abi_version checks.
 *   - No ggml_tensor*, ggml_type, C++ containers, or cross-DSO heap ownership.
 *   - Synchronous CPU-accessible arrays only for v1.
 *   - Returned status codes are explicit; callbacks that cannot return a value
 *     must zero dst, record the first error, and short-circuit later nodes.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SD_MOE_ABI_VERSION 1u

typedef enum sd_moe_status_t {
    SD_MOE_OK           = 0,
    SD_MOE_UNSUPPORTED  = 1,
    SD_MOE_BAD_PACK     = 2,
    SD_MOE_NO_MEMORY    = 3,
    SD_MOE_CANCELLED    = 4,
    SD_MOE_IO_ERROR     = 5,
    SD_MOE_DEVICE_ERROR = 6,
    SD_MOE_BAD_ARG      = 7,
    SD_MOE_STALE_GEN    = 8,
} sd_moe_status_t;

typedef enum sd_moe_mode_t {
    SD_MOE_MODE_OFF      = 0,
    SD_MOE_MODE_AUTO     = 1,
    SD_MOE_MODE_REQUIRED = 2,
} sd_moe_mode_t;

typedef enum sd_moe_layout_t {
    SD_MOE_LAYOUT_SEPARATE_GATE_UP_DOWN = 1,
    SD_MOE_LAYOUT_FUSED_GATE_UP_DOWN    = 2,
} sd_moe_layout_t;

typedef enum sd_moe_activation_t {
    SD_MOE_ACT_SWIGLU = 1,
} sd_moe_activation_t;

typedef enum sd_moe_weight_dtype_t {
    SD_MOE_DTYPE_F32  = 0,
    SD_MOE_DTYPE_F16  = 1,
    SD_MOE_DTYPE_Q4_0 = 2,
    SD_MOE_DTYPE_Q4_1 = 3,
    SD_MOE_DTYPE_Q8_0 = 8,
    SD_MOE_DTYPE_Q4_K = 12,
    SD_MOE_DTYPE_Q5_K = 13,
    SD_MOE_DTYPE_Q6_K = 14,
} sd_moe_weight_dtype_t;

typedef enum sd_moe_weight_apply_t {
    SD_MOE_WEIGHT_APPLY_AFTER_DOWN = 1,
} sd_moe_weight_apply_t;

typedef struct sd_moe_layer_v1 {
    uint32_t abi_version;
    uint32_t struct_bytes;

    uint64_t generation;

    const char * component;       /* e.g. "conditioner" or "diffusion" */
    uint32_t     component_len;
    const char * layer_path;      /* stable normalized path, e.g. "model.layers.0.mlp" */
    uint32_t     layer_path_len;
    const char * pack_id;         /* optional model bundle identifier */
    uint32_t     pack_id_len;

    const char * gate_tensor_name;
    uint32_t     gate_tensor_name_len;
    const char * up_tensor_name;
    uint32_t     up_tensor_name_len;
    const char * down_tensor_name;
    uint32_t     down_tensor_name_len;

    uint32_t hidden;              /* H */
    uint32_t intermediate;        /* F (per-expert intermediate dim) */
    uint32_t num_experts;         /* E */
    uint32_t top_k;               /* K */

    uint32_t layout;              /* sd_moe_layout_t */
    uint32_t activation;          /* sd_moe_activation_t */
    uint32_t weight_apply;        /* sd_moe_weight_apply_t */

    uint32_t gate_dtype;          /* sd_moe_weight_dtype_t */
    uint32_t up_dtype;            /* sd_moe_weight_dtype_t */
    uint32_t down_dtype;          /* sd_moe_weight_dtype_t */
    uint32_t flags;               /* reserved, must be 0 in v1 */
} sd_moe_layer_v1;

typedef struct sd_moe_call_v1 {
    uint32_t abi_version;
    uint32_t struct_bytes;

    uint64_t request_id;
    uint64_t generation;
    uint64_t layer_handle;

    uint32_t rows;                /* T = S * B */
    uint32_t hidden;              /* H */
    uint32_t top_k;               /* K */
    uint32_t reserved;            /* must be 0 */

    const float   * x;            /* F32 [H, T] */
    const int32_t * logical_ids;  /* I32 [K, T] */
    const float   * weights;      /* F32 [K, T] (row-major [1, K, T]) */
    float         * y;            /* F32 [H, T] */

    uint64_t x_bytes;
    uint64_t ids_bytes;
    uint64_t weights_bytes;
    uint64_t y_bytes;
} sd_moe_call_v1;

typedef struct sd_moe_provider_v1 {
    uint32_t abi_version;
    uint32_t struct_bytes;

    int32_t (*prepare)(void * session, const sd_moe_layer_v1 * spec, uint64_t * handle_out);
    int32_t (*run)(void * session, const sd_moe_call_v1 * call);
    void    (*cancel)(void * session, uint64_t request_id);
    int32_t (*drain)(void * session, uint64_t generation);
    void    (*release)(void * session, uint64_t handle);
} sd_moe_provider_v1;

typedef struct sd_moe_config_t {
    uint32_t mode;                      /* sd_moe_mode_t */
    uint32_t reserved;                  /* must be 0 */
    const sd_moe_provider_v1 * provider;
    void * session;
} sd_moe_config_t;

#ifdef __cplusplus
}
#endif
