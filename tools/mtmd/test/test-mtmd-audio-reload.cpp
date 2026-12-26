#include "mtmd-state.h"

#include <cassert>
#include <cstdint>

int main() {
    const auto * audio_context = reinterpret_cast<const clip_ctx *>(static_cast<uintptr_t>(1));
    const auto * vision_context = reinterpret_cast<const clip_ctx *>(static_cast<uintptr_t>(2));

    assert(!mtmd_encoder_is_loaded(nullptr, nullptr));
    assert(mtmd_encoder_is_loaded(nullptr, audio_context));
    assert(mtmd_encoder_is_loaded(vision_context, nullptr));
    assert(mtmd_encoder_is_loaded(vision_context, audio_context));
    return 0;
}
