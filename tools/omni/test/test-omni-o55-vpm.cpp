#include "../vision.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#define CHECK(expr) \
    do { \
        if (!(expr)) { \
            std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
            return false; \
        } \
    } while (0)

static constexpr int image_size = 32;
static constexpr int patch_size = 4;
static constexpr int embd = 32;
static constexpr float mean[] = {0.25f, 0.5f, 0.75f};
static constexpr float stddev[] = {0.125f, 0.2f, 0.3f};

static bool write_vpm(const std::filesystem::path & path, int scale, ggml_type matrix_type) {
    const gguf_context_ptr gguf(gguf_init_empty());
    const ggml_context_ptr weights(ggml_init({8 * 1024 * 1024, nullptr, false}));
    CHECK(gguf && weights);
    gguf_set_val_str(gguf.get(), "general.model_type", "MiniCPM-o-5.5");
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", image_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", patch_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", 2 * embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 2);
    gguf_set_val_u32(gguf.get(), "clip.vision.projector.scale_factor", scale);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stddev, 3);
    const int32_t insert_layer[] = {0};
    gguf_set_arr_data(gguf.get(), "clip.vision.wa_layer_indexes", GGUF_TYPE_INT32, insert_layer, 1);

    unsigned seed = 42;
    auto add = [&](const char * name, ggml_tensor * tensor, float bias = 0.0f) {
        ggml_set_name(tensor, name);
        std::vector<float> values(ggml_nelements(tensor));
        for (float & value : values) {
            seed = seed * 1664525u + 1013904223u;
            value = bias + ((float)(seed >> 24) / 128.0f - 1.0f) * 0.125f;
        }
        if (tensor->type == GGML_TYPE_Q8_0) {
            ggml_quantize_chunk(tensor->type, values.data(), tensor->data, 0, tensor->ne[1], tensor->ne[0], nullptr);
        } else if (tensor->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(values.data(), static_cast<ggml_fp16_t *>(tensor->data), values.size());
        } else {
            std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
        }
        gguf_add_tensor(gguf.get(), tensor);
    };
    auto matrix = [&](const char * name, int cols, int rows) {
        add(name, ggml_new_tensor_2d(weights.get(), matrix_type, cols, rows));
    };
    auto norm = [&](const char * name, int width, float bias) {
        add(name, ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width), bias);
    };

    add("v.patch_embd.weight", ggml_new_tensor_4d(weights.get(), GGML_TYPE_F16, patch_size, patch_size, 3, embd));
    add("v.position_embd.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, embd, 70 * 70));
    for (int layer = 0; layer < 2; ++layer) {
        const std::string prefix = "v.blk." + std::to_string(layer) + ".";
        for (const char * name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight"}) {
            matrix((prefix + name).c_str(), embd, embd);
        }
        matrix((prefix + "ffn_up.weight").c_str(), embd, 2 * embd);
        matrix((prefix + "ffn_down.weight").c_str(), 2 * embd, embd);
    }
    if (scale == 4) {
        norm("v.vit_merger.ln1.weight", embd, 1.0f);
        norm("v.vit_merger.ln1.bias", embd, 0.0f);
        for (const char * name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight"}) {
            matrix((std::string("v.vit_merger.") + name).c_str(), embd, embd);
        }
        norm("v.vit_merger.ds_ln.weight", 4 * embd, 1.0f);
        norm("v.vit_merger.ds_ln.bias", 4 * embd, 0.0f);
        matrix("v.vit_merger.ds_ffn_up.weight", 4 * embd, 2 * embd);
        matrix("v.vit_merger.ds_ffn_down.weight", 2 * embd, embd);
    }
    norm("mm.input_norm.weight", 4 * embd, 1.0f);
    matrix("mm.up.weight", 4 * embd, 2 * embd);
    matrix("mm.down.weight", 2 * embd, embd);
    return gguf_write_to_file(gguf.get(), path.string().c_str(), false);
}

static float reference_cubic(float p0, float p1, float p2, float p3, float fraction) {
    const float d0 = p0 - p1;
    const float d2 = p2 - p1;
    const float d3 = p3 - p1;
    const float a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
    const float a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
    const float a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;
    return p1 + a1 * fraction + a2 * fraction * fraction + a3 * fraction * fraction * fraction;
}

static vision_image_f32 reference_overview(const vision_image_u8 & src, int nx, int ny) {
    vision_image_f32 rgb{nx, ny, std::vector<float>(3 * nx * ny)};
    const float tx = (float)src.nx / nx;
    const float ty = (float)src.ny / ny;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            const int ix = (int)(tx * x);
            const int iy = (int)(ty * y);
            for (int c = 0; c < 3; ++c) {
                auto pixel = [&](int row, int col) {
                    return src.buf[3 * (std::clamp(row, 0, src.ny - 1) * src.nx + std::clamp(col, 0, src.nx - 1)) + c];
                };
                float rows[4];
                for (int j = 0; j < 4; ++j) {
                    const int row = iy + j - 1;
                    rows[j] = reference_cubic(pixel(row, ix - 1), pixel(row, ix), pixel(row, ix + 1), pixel(row, ix + 2), tx * x - ix);
                }
                const float value = reference_cubic(rows[0], rows[1], rows[2], rows[3], ty * y - iy);
                const auto rounded = (uint8_t)std::clamp(std::round(value), 0.0f, 255.0f);
                rgb.buf[3 * (y * nx + x) + c] = ((float)rounded / 255.0f - mean[c]) / stddev[c];
            }
        }
    }
    return rgb;
}

static bool check_pixels(const vision_image_f32 & planar, const vision_image_f32 & rgb) {
    CHECK(planar.planar && !rgb.planar);
    CHECK(planar.nx == rgb.nx && planar.ny == rgb.ny);
    const size_t pixels = (size_t)rgb.nx * rgb.ny;
    CHECK(planar.buf.size() == 3 * pixels);
    for (size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < 3; ++c) {
            CHECK(std::memcmp(&planar.buf[c * pixels + i], &rgb.buf[3 * i + c], sizeof(float)) == 0);
        }
    }
    return true;
}

static bool check_slices(vision_ctx * ctx) {
    vision_image_u8 src{79, 43, std::vector<uint8_t>(3 * 79 * 43)};
    for (size_t i = 0; i < src.buf.size(); ++i) {
        src.buf[i] = (uint8_t)(i * 29 + i / 11);
    }
    vision_image_f32_batch batch;
    CHECK(vision_image_preprocess(ctx, &src, &batch));
    CHECK(batch.grid_x * batch.grid_y > 1);
    CHECK(batch.entries.size() == 1 + (size_t)batch.grid_x * batch.grid_y);
    const auto & overview = *batch.entries[0];
    CHECK(check_pixels(overview, reference_overview(src, overview.nx, overview.ny)));
    const int width = batch.entries[1]->nx;
    const int height = batch.entries[1]->ny;
    const float tx = (float)(src.nx - 1) / (width * batch.grid_x);
    const float ty = (float)(src.ny - 1) / (height * batch.grid_y);
    vision_image_f32 rgb{width, height, std::vector<float>(3 * width * height)};
    for (int row = 0; row < batch.grid_y; ++row) {
        for (int col = 0; col < batch.grid_x; ++col) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const float px = tx * (col * width + x);
                    const float py = ty * (row * height + y);
                    const int ix = (int)px;
                    const int iy = (int)py;
                    for (int c = 0; c < 3; ++c) {
                        auto pixel = [&](int dy, int dx) -> float {
                            return src.buf[3 * ((iy + dy) * src.nx + ix + dx) + c];
                        };
                        const float top = pixel(0, 0) + (pixel(0, 1) - pixel(0, 0)) * (px - ix);
                        const float bot = pixel(1, 0) + (pixel(1, 1) - pixel(1, 0)) * (px - ix);
                        const auto value = (uint8_t)(top + (bot - top) * (py - iy));
                        rgb.buf[3 * (y * width + x) + c] = ((float)value / 255.0f - mean[c]) / stddev[c];
                    }
                }
            }
            CHECK(check_pixels(*batch.entries[1 + (size_t)row * batch.grid_x + col], rgb));
        }
    }
    return true;
}

static bool check_live_rgb(vision_ctx * ctx) {
    CHECK(vision_live_rgb24_size(448, 448) == 602112);
    CHECK(vision_live_rgb24_size(448, 252) == 338688);
    CHECK(vision_live_rgb24_size(252, 448) == 338688);
    CHECK(vision_live_rgb24_size(400, 896) == 1075200);
    CHECK(vision_live_rgb24_size(896, 896) == 2408448);
    CHECK(vision_live_rgb24_size(1024, 1024) == 3145728);
    CHECK(vision_live_rgb24_size(1025, 448) == 0);
    CHECK(vision_live_rgb24_size(448, 1025) == 0);
    CHECK(vision_live_rgb24_size(-1, 4) == 0);
    CHECK(vision_live_rgb24_size(4, 0) == 0);

    // PPM exercises the legacy decoder without introducing lossy JPEG differences.
    const vision_image_u8 raw{3, 2, {
        3, 17, 233, 251, 5, 97, 71, 83, 109,
        113, 131, 43, 149, 157, 31, 167, 181, 199,
    }};
    const std::string header = "P6\n3 2\n255\n";
    std::vector<uint8_t> ppm(header.begin(), header.end());
    ppm.insert(ppm.end(), raw.buf.begin(), raw.buf.end());
    vision_image_u8 decoded{};
    CHECK(vision_image_load_from_bytes(ppm.data(), ppm.size(), &decoded));
    CHECK(decoded.nx == raw.nx && decoded.ny == raw.ny);
    CHECK(decoded.buf == raw.buf);

    vision_image_f32_batch raw_batch;
    vision_image_f32_batch decoded_batch;
    CHECK(vision_image_preprocess(ctx, &raw, &raw_batch));
    CHECK(vision_image_preprocess(ctx, &decoded, &decoded_batch));
    CHECK(raw_batch.entries.size() == 1 && decoded_batch.entries.size() == 1);
    auto & raw_image = *raw_batch.entries[0];
    auto & decoded_image = *decoded_batch.entries[0];
    CHECK(raw_image.nx == decoded_image.nx && raw_image.ny == decoded_image.ny);
    CHECK(raw_image.buf == decoded_image.buf);
    std::vector<float> raw_embd(vision_n_output_tokens_for_image(ctx, &raw_image) * embd);
    std::vector<float> decoded_embd(raw_embd.size());
    CHECK(vision_image_encode(ctx, 1, &raw_image, raw_embd.data()));
    CHECK(vision_image_encode(ctx, 1, &decoded_image, decoded_embd.data()));
    CHECK(raw_embd == decoded_embd);
    return true;
}

// The HF processor snaps dimensions with Python round(), including ties to even.
// Keep both axes and an odd tie in this table: these are geometry expectations,
// independent of the C++ resize interpolation used by the pixel parity tests.
static bool check_reference_geometry(vision_ctx * ctx) {
    struct test_case { int width, height, expected_width, expected_height; };
    for (const test_case & tc : {
            test_case{16, 25, 32, 32}, // resized height 40: 2.5 * 16 rounds to 32
            test_case{32, 20, 32, 32}, // resized width 40: 2.5 * 16 rounds to 32
            test_case{16, 49, 16, 64}, // resized height 56: 3.5 * 16 rounds to 64
            test_case{32, 32, 32, 32}, // already aligned
        }) {
        vision_image_u8 src{tc.width, tc.height,
                            std::vector<uint8_t>(3 * tc.width * tc.height, 127)};
        vision_image_f32_batch batch;
        CHECK(vision_image_preprocess(ctx, &src, &batch));
        CHECK(batch.entries.size() == 1);
        const auto & image = *batch.entries.front();
        if (image.nx != tc.expected_width || image.ny != tc.expected_height) {
            std::fprintf(stderr, "reference geometry %dx%d: got %dx%d, expected %dx%d\n",
                         tc.width, tc.height, image.nx, image.ny,
                         tc.expected_width, tc.expected_height);
            return false;
        }
    }
    return true;
}

static bool test_vpm(const std::filesystem::path & path, int scale, ggml_type matrix_type) {
    CHECK(write_vpm(path, scale, matrix_type));
    vision_context_params params;
    params.use_gpu = false;
    params.verbosity = GGML_LOG_LEVEL_WARN;
    const std::unique_ptr<vision_ctx, decltype(&vision_free)> ctx(vision_init(path.string().c_str(), params), vision_free);
    const std::unique_ptr<vision_ctx, decltype(&vision_free)> cold(vision_init(path.string().c_str(), params), vision_free);
    CHECK(ctx && cold);
    CHECK(vision_get_scale_factor(ctx.get()) == scale);
    if (scale == 4) {
        CHECK(check_reference_geometry(ctx.get()));
    }
    CHECK(check_slices(ctx.get()));
    CHECK(check_live_rgb(ctx.get()));

    vision_image_u8 src{13, 11, std::vector<uint8_t>(3 * 13 * 11)};
    std::vector<float> first_output;
    const vision_image_f32_ptr * entry_storage = nullptr;
    const float * pixel_storage = nullptr;
    for (int frame = 0; frame < 4; ++frame) {
        for (size_t i = 0; i < src.buf.size(); ++i) {
            src.buf[i] = (uint8_t)(i * 19 + (frame % 2) * 43);
        }
        vision_image_f32_batch prep;
        CHECK(vision_image_preprocess(ctx.get(), &src, &prep));
        CHECK(prep.entries.size() == 1);
        auto & planar = *prep.entries[0];
        if (frame == 0) {
            entry_storage = prep.entries.data();
            pixel_storage = planar.buf.data();
        }
        CHECK(prep.entries.data() == entry_storage && planar.buf.data() == pixel_storage);

        auto rgb = reference_overview(src, planar.nx, planar.ny);
        CHECK(check_pixels(planar, rgb));
        const int tokens = vision_n_output_tokens_for_image(ctx.get(), &planar);
        CHECK(tokens == (planar.nx / patch_size / scale) * (planar.ny / patch_size / scale));
        std::vector<float> got(tokens * embd), want(got.size());
        CHECK(vision_image_encode(ctx.get(), 1, &planar, got.data()));

        // Change the aspect ratio while keeping the same patch count, so the
        // reference context has to rebuild its graph for each frame.
        vision_image_f32 other_shape{16, 64, std::vector<float>(3 * 16 * 64)};
        CHECK(other_shape.nx * other_shape.ny == rgb.nx * rgb.ny);
        std::vector<float> scratch(vision_n_output_tokens_for_image(cold.get(), &other_shape) * embd);
        CHECK(vision_image_encode(cold.get(), 1, &other_shape, scratch.data()));
        CHECK(vision_image_encode(cold.get(), 1, &rgb, want.data()));
        CHECK(std::all_of(got.begin(), got.end(), [](float value) { return std::isfinite(value); }));
        CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);

        if (frame == 0) {
            first_output = got;
        } else {
            CHECK((got == first_output) == (frame % 2 == 0));
        }
    }
    return true;
}

int test_omni_o55_vpm() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("omni-vpm-fixture-" + std::to_string(stamp) + ".gguf");
    const bool ok = test_vpm(path, 4, GGML_TYPE_F16) && test_vpm(path, 2, GGML_TYPE_Q8_0);
    std::filesystem::remove(path);
    if (ok) {
        std::puts("MiniCPM-o 5.5 VPM parity passed (16x F16 and 4x Q8_0)");
    }
    return ok ? 0 : 1;
}
