#include "clip.h"
#include "gguf.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static bool write_test_mmproj(const std::string & path, const std::vector<int32_t> & pinpoints, bool include_pinpoints) {
    gguf_context * ctx = gguf_init_empty();
    if (!ctx) {
        return false;
    }

    gguf_set_val_bool(ctx, "clip.has_vision_encoder", true);
    gguf_set_val_str(ctx, "clip.projector_type", "mlp");
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", 1);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", 1);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", 1);
    gguf_set_val_u32(ctx, "clip.vision.block_count", 0);
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", 1);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, "clip.vision.image_size", 1);
    gguf_set_val_u32(ctx, "clip.vision.patch_size", 1);

    const std::array<float, 3> image_mean = { 0.0f, 0.0f, 0.0f };
    const std::array<float, 3> image_std  = { 1.0f, 1.0f, 1.0f };
    gguf_set_arr_data(ctx, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, image_mean.data(), image_mean.size());
    gguf_set_arr_data(ctx, "clip.vision.image_std", GGUF_TYPE_FLOAT32, image_std.data(), image_std.size());
    if (include_pinpoints) {
        gguf_set_arr_data(ctx, "clip.vision.image_grid_pinpoints", GGUF_TYPE_INT32,
                          pinpoints.data(), pinpoints.size());
    }

    const bool written = gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    return written;
}

static bool load_test_mmproj(const std::string & path, bool expect_success) {
    clip_context_params params{};
    params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
    params.no_alloc = true;

    const clip_init_result result = clip_init(path.c_str(), params);
    const bool loaded = result.ctx_v != nullptr && result.ctx_a == nullptr;
    clip_free(result.ctx_v);
    clip_free(result.ctx_a);
    return loaded == expect_success;
}

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    struct test_case {
        const char * name;
        std::vector<int32_t> pinpoints;
        bool include_pinpoints;
        bool expect_success;
    };

    const std::vector<test_case> cases = {
        { "empty",       {},                false, true  },
        { "even",        { 224, 224 },      true,  true  },
        { "odd",         { 224 },           true,  false },
        { "non_positive",{ 0, 224 },        true,  false },
        { "area_overflow", { INT32_MAX, 2 }, true, false },
    };

    for (const auto & test : cases) {
        const std::string path = "test-mtmd-bounds-" + std::to_string(stamp) + "-" + test.name + ".gguf";
        const bool ok = write_test_mmproj(path, test.pinpoints, test.include_pinpoints) &&
                        load_test_mmproj(path, test.expect_success);
        std::remove(path.c_str());
        std::printf("%s: %s\n", test.name, ok ? "PASS" : "FAIL");
        if (!ok) {
            return 1;
        }
    }

    return 0;
}
