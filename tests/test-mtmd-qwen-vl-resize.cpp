// Qwen-VL smart_resize must round like the reference processor (Python round(),
// halves to even). A 1280x720 photo on Qwen3-VL (factor 32) is 1280x704, not 1280x736.
// The tiny qwen3vl_merger projector below has factor 8 (patch 4, merge 2), so a side
// of 8k+4 pixels is an exact tie. The image token grid is read through the public API.
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#define REQUIRE(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)
#include "dense-jni-host/tiny-projector.h"

static void tensor_data(ggml_tensor * t, void *) {
    std::vector<float> data(ggml_nelements(t), 0.0f);
    const std::string name(t->name);
    if (name == "token_embd.weight" || name.find("norm.weight") != std::string::npos) {
        std::fill(data.begin(), data.end(), 1.0f);
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_model(const char * vocab_path) {
    gguf_context_ptr gguf(gguf_init_from_file(vocab_path, {true, nullptr}));
    REQUIRE(gguf, "missing in-tree Qwen vocabulary");
    llama_model_saver ms(LLM_ARCH_QWEN3VL, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "qwen3vl");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(4096));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, uint32_t(32));
    const int32_t sections[] = {8, 4, 4, 0};
    gguf_set_arr_data(gguf.get(), "qwen3vl.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), tensor_data, nullptr, mp));
    REQUIRE(model, "tiny Qwen3-VL model init failed");
    return model;
}

// transformers Qwen2-VL smart_resize, without the min/max branches (not reached here).
static int reference_side(int side, int factor) {
    return std::max(factor, static_cast<int>(std::nearbyint(static_cast<double>(side) / factor)) * factor);
}

int main(int argc, char ** argv) {
    llama_backend_init();
    int failed = 0;
    try {
        auto model = make_model(argc > 1 ? argv[1] : "models/ggml-vocab-qwen2.gguf");
        const auto mmproj = std::filesystem::temp_directory_path() / "test-mtmd-qwen-vl-resize.gguf";
        write_mmproj(mmproj.string());
        auto vp = mtmd_context_params_default();
        vp.use_gpu = false;
        vp.print_timings = false;
        vp.warmup = false;
        mtmd::context_ptr vision(mtmd_init_from_file(mmproj.c_str(), model.get(), vp));
        std::filesystem::remove(mmproj);
        REQUIRE(vision, "projector init failed");

        constexpr int factor = 8; // patch 4 x spatial merge 2
        // {width, height}: exact ties (x.5 factors) rounding down or up to even, and non-ties.
        const int sizes[][2] = {{60, 36}, {36, 60}, {20, 44}, {52, 52}, {64, 40}, {57, 41}};
        for (const auto & wh : sizes) {
            const int w = wh[0], h = wh[1];
            std::vector<unsigned char> rgb(static_cast<size_t>(w) * h * 3, 128);
            mtmd::bitmap bmp(w, h, rgb.data());
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            const char * marker = mtmd_default_marker();
            const std::string prompt = std::string("x ") + marker;
            mtmd_input_text text{prompt.c_str(), false, true};
            const mtmd_bitmap * bitmaps[] = {bmp.ptr.get()};
            REQUIRE(mtmd_tokenize(vision.get(), chunks.ptr.get(), &text, bitmaps, 1) == 0, "tokenize failed");
            const mtmd_image_tokens * image = nullptr;
            for (size_t i = 0; i < chunks.size(); ++i) {
                if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    image = mtmd_input_chunk_get_tokens_image(chunks[i]);
                }
            }
            REQUIRE(image, "no image chunk");
            const int nx = static_cast<int>(mtmd_image_tokens_get_nx(image));
            const int ny = static_cast<int>(mtmd_image_tokens_get_ny(image));
            const int want_nx = reference_side(w, factor) / factor;
            const int want_ny = reference_side(h, factor) / factor;
            const bool ok = nx == want_nx && ny == want_ny;
            std::printf("%s %dx%d -> tokens %dx%d (reference %dx%d, resized %dx%d)\n", ok ? "PASS" : "FAIL",
                        w, h, nx, ny, want_nx, want_ny, reference_side(w, factor), reference_side(h, factor));
            failed += !ok;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        failed++;
    }
    llama_backend_free();
    std::printf("RESULT %s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
