#pragma once

struct clip_ctx;

inline bool mtmd_encoder_is_loaded(const clip_ctx * ctx_v, const clip_ctx * ctx_a) {
    return ctx_v != nullptr || ctx_a != nullptr;
}
