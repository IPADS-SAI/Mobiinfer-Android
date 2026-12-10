#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

// Adaptive DMA transfer pacing mode (0=off, 1=host vddrbw, 2=DSP-auto, 3=hybrid).
// Thread-safe runtime toggle for foreground/background lifecycle management.
GGML_BACKEND_API void ggml_hexagon_set_dma_pace_mode(int mode);
GGML_BACKEND_API int  ggml_hexagon_get_dma_pace_mode(void);

#ifdef  __cplusplus
}
#endif
