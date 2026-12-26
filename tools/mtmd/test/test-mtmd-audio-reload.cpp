#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "mtmd.h"
#include "mtmd-state.h"

#include <chrono>
#include <cstdio>
#include <filesystem>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

// Small audio-only projector for loader lifecycle tests. No encoder graph is run.
static bool write_projector(const char * path, int width = 8) {
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_val_bool(file.get(), "clip.has_audio_encoder", true);
    gguf_set_val_str(file.get(), "clip.projector_type", "qwen2a");
    gguf_set_val_u32(file.get(), "clip.audio.embedding_length", 8);
    gguf_set_val_u32(file.get(), "clip.audio.attention.head_count", 1);
    gguf_set_val_u32(file.get(), "clip.audio.feed_forward_length", 16);
    gguf_set_val_u32(file.get(), "clip.audio.block_count", 0);
    gguf_set_val_u32(file.get(), "clip.audio.projection_dim", width);
    gguf_set_val_f32(file.get(), "clip.audio.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(file.get(), "clip.audio.num_mel_bins", 80);

    ggml_context_ptr ctx(ggml_init({ 65536, nullptr, false }));
    auto add = [&](const char * name, ggml_tensor * tensor) {
        ggml_set_name(tensor, name);
        ggml_set_zero(tensor);
        gguf_add_tensor(file.get(), tensor);
    };
    add("a.conv1d.1.weight", ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 3, 80, 8));
    add("a.conv1d.1.bias",   ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8));
    add("a.conv1d.2.weight", ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 3, 8, 8));
    add("a.conv1d.2.bias",   ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8));
    add("mm.a.fc.weight",    ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, width));
    add("mm.a.fc.bias",      ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width));
    return gguf_write_to_file(file.get(), path, false);
}

static llama_model_ptr make_text_model() {
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_val_str(file.get(), "general.architecture", "llama");
    gguf_set_val_str(file.get(), "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_u32(file.get(), "llama.vocab_size", 32);
    gguf_set_val_u32(file.get(), "llama.context_length", 128);
    gguf_set_val_u32(file.get(), "llama.embedding_length", 8);
    gguf_set_val_u32(file.get(), "llama.block_count", 1);
    gguf_set_val_u32(file.get(), "llama.feed_forward_length", 16);
    gguf_set_val_u32(file.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(file.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(file.get(), [](ggml_tensor * t, void *) {
        ggml_set_zero(t);
    }, nullptr, params));
}

int main() {
    ggml_backend_load_all();
    auto model = make_text_model();
    CHECK(model);
    const auto * audio = reinterpret_cast<const clip_ctx *>(static_cast<uintptr_t>(1));
    const auto * vision = reinterpret_cast<const clip_ctx *>(static_cast<uintptr_t>(2));
    CHECK(!mtmd_encoder_is_loaded(nullptr, nullptr));
    CHECK(mtmd_encoder_is_loaded(nullptr, audio));
    CHECK(mtmd_encoder_is_loaded(vision, nullptr));
    CHECK(mtmd_encoder_is_loaded(vision, audio));

    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = (std::filesystem::temp_directory_path() /
                       ("mtmd-audio-" + std::to_string(nonce) + ".gguf")).string();
    auto params = mtmd_context_params_default();
    params.warmup = false;
    params.use_gpu = false;
    CHECK(!mtmd_init_from_file(path.c_str(), model.get(), params));
    CHECK(write_projector(path.c_str()));
    mtmd::context_ptr ctx(mtmd_init_from_file(path.c_str(), model.get(), params));
    CHECK(std::remove(path.c_str()) == 0);
    CHECK(ctx && mtmd_support_audio(ctx.get()) && !mtmd_support_vision(ctx.get()));
    CHECK(mtmd_vision_loaded(ctx.get()));
    // Already resident: reloading must not reopen the now absent file.
    CHECK(mtmd_vision_reload(ctx.get()));
    CHECK(mtmd_get_audio_sample_rate(ctx.get()) == 16000);
    CHECK(mtmd_vision_unload(ctx.get()));
    CHECK(!mtmd_vision_loaded(ctx.get()) && mtmd_support_audio(ctx.get()));
    CHECK(!mtmd_vision_reload(ctx.get()));
    CHECK(mtmd_support_audio(ctx.get()) && !mtmd_support_vision(ctx.get()));
    CHECK(!mtmd_vision_loaded(ctx.get()));

    // Reload must use the same text projection width check as initial load.
    CHECK(write_projector(path.c_str(), 16));
    CHECK(!mtmd_init_from_file(path.c_str(), model.get(), params));
    const bool wrong_width = mtmd_vision_reload(ctx.get());
    CHECK(std::remove(path.c_str()) == 0);
    CHECK(!wrong_width);
    CHECK(!mtmd_vision_loaded(ctx.get()) && mtmd_support_audio(ctx.get()));
    CHECK(mtmd_get_audio_sample_rate(ctx.get()) == -1);

    CHECK(write_projector(path.c_str()));
    CHECK(mtmd_vision_reload(ctx.get()));
    CHECK(std::remove(path.c_str()) == 0);
    CHECK(mtmd_vision_loaded(ctx.get()) && mtmd_get_audio_sample_rate(ctx.get()) == 16000);
    return 0;
}
