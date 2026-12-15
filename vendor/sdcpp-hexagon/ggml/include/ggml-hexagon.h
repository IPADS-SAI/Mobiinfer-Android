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

// Scopes an explicit Hexagon arch override (e.g. "v85") to this ggml-hexagon
// instance without mutating process-global GGML_HEXAGON_ARCH. Pass NULL or ""
// to clear. Must be called before ggml_backend_hexagon_reg() initializes.
GGML_BACKEND_API void ggml_backend_hexagon_set_arch(const char * arch);

#ifdef  __cplusplus
}
#endif
