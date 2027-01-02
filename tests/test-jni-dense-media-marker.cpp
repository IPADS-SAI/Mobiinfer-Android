// Host regression for literal mtmd markers on the default dense JNI vision path.
// Runs the real lifecycle/chat sources, a tiny Qwen3-VL graph and projector,
// and the in-tree Qwen vocabulary. Private access is only for fixture setup.
#include "jni_dense_session.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "src/llama-model-saver.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

#define REQUIRE(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)
#include "tiny-projector.h"

using namespace mobiinfer;
static constexpr llama_token kAnswer = 32; // ASCII A in the in-tree Qwen vocabulary.

// No portable MoE provider is created. Unused device-policy sections are removed
// by section GC; trap accidental provider use instead of mocking inference.
extern "C" [[noreturn]] void unused_provider_dtor() asm("_ZN12portable_moe8ProviderD1Ev");
extern "C" [[noreturn]] void unused_provider_dtor() { std::abort(); }

static std::vector<llama_token> decoded_tokens;
static int image_tokens = 0;

// Observe successful decodes from both JNI and the shared mtmd library, while
// still executing real llama_decode (including the image embedding batches).
extern "C" int32_t llama_decode(llama_context * ctx, llama_batch batch) {
    using decode_fn = int32_t (*)(llama_context *, llama_batch);
    static auto decode = reinterpret_cast<decode_fn>(dlsym(RTLD_NEXT, "llama_decode"));
    REQUIRE(decode, "cannot resolve real llama_decode");
    const int rc = decode(ctx, batch);
    if (rc == 0) {
        if (batch.token) {
            decoded_tokens.insert(decoded_tokens.end(), batch.token, batch.token + batch.n_tokens);
        } else if (batch.embd) {
            image_tokens += batch.n_tokens;
        }
    }
    return rc;
}

static void tensor_data(ggml_tensor * t, void *) {
    REQUIRE(t->type == GGML_TYPE_F32, "unexpected fixture tensor type");
    std::vector<float> data(ggml_nelements(t), 0.0f);
    const std::string name(t->name);
    if (name == "token_embd.weight" || name.find("norm.weight") != std::string::npos) {
        std::fill(data.begin(), data.end(), 1.0f);
    } else if (name == "output.weight") {
        std::fill(data.begin() + kAnswer * 64, data.begin() + (kAnswer + 1) * 64, 10.0f);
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

static DenseSessionCallbacks callbacks() {
    DenseSessionCallbacks c;
    c.get_active_backend = [] { return RuntimeBackend::CPU; };
    c.set_last_error = [](const std::string & error) { std::cerr << error << '\n'; };
    c.get_sampling_temperature = [] { return 0.0f; };
    c.make_cpu_openmp_blocktime_guard = [] { return ScopedOpenmpBlocktime(false, 0, 0, nullptr); };
    c.tight_htp_vmem = [] { return false; };
    return c;
}

struct Session {
    DenseSession s{callbacks()};
    Session(llama_model * model, const std::string & projector) {
        s.model_ = model;
        auto cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 64;
        cp.n_threads = cp.n_threads_batch = 1;
        s.context_ = llama_init_from_model(model, cp);
        REQUIRE(s.context_, "context init failed");
        s.n_ctx_ = llama_n_ctx(s.context_);
        s.batch_size_ = 64;
        s.batch_ = llama_batch_init(64, 0, 1);
        s.chat_templates_ = common_chat_templates_init(model, "");
        s.sampler_ = s.new_sampler(0.0f);
        s.sampler_applied_temp_ = 0.0f;
        // Exercise production projector initialization, including media_marker.
        REQUIRE(s.load_mmproj(projector, 1) == 0, "projector load failed");
        decoded_tokens.clear();
        image_tokens = 0;
    }
    ~Session() {
        mtmd_free(s.ctx_vision_);
        common_sampler_free(s.sampler_);
        llama_batch_free(s.batch_);
        llama_free(s.context_);
        s.model_ = nullptr;
    }
    int prompt(const std::string & text) {
        std::string error;
        return s.process_user_prompt(text, 4, {}, error);
    }
    void output() {
        decoded_tokens.clear();
        std::string text;
        for (int i = 0; i < 4; ++i) {
            const auto step = s.generate_next_token();
            REQUIRE(!step.done, "generation stopped early");
            text += step.text;
        }
        std::cout << "output_tokens=";
        for (auto token : decoded_tokens) std::cout << token << ',';
        std::cout << " text=" << text << '\n';
        REQUIRE(decoded_tokens == std::vector<llama_token>(4, kAnswer), "image output tokens changed");
        REQUIRE(text == "AAAA", "image output text changed");
    }
};

static void expect_success(const char * name, int rc) {
    std::cout << name << " rc=" << rc << '\n';
    REQUIRE(rc == 0, std::string(name) + " failed");
}

static void expect_literal(llama_model * model) {
    // Compare decoded text: BPE merges the marker with neighbouring spaces.
    std::string text;
    for (auto token : decoded_tokens) text += common_token_to_piece(llama_model_get_vocab(model), token, true);
    REQUIRE(text.find("<__media__>") != std::string::npos, "literal marker text was not decoded");
}

// STB accepts binary PPM; this also exercises encoded-image history replay.
static std::vector<uint8_t> encoded_image() {
    const std::string header = "P6\n16 16\n255\n";
    std::vector<uint8_t> result(header.begin(), header.end());
    result.resize(result.size() + 16 * 16 * 3, 127);
    return result;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " models/ggml-vocab-qwen2.gguf\n";
        return 2;
    }
    // Test the app default, independent of a developer's diagnostic override.
    unsetenv("LLAMA_MEDIA_MARKER");
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    mtmd_helper_log_set([](ggml_log_level level, const char * message, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << message;
    }, nullptr);
    ggml_backend_load_all();
    const auto projector = std::filesystem::temp_directory_path() /
        ("dense-media-marker-" + std::to_string(getpid()) + ".gguf");
    int failures = 0;
    int passed = 0;
    try {
        auto model = make_model(argv[1]);
        write_mmproj(projector.string());
        auto run = [&](const char * name, const std::function<void(Session &)> & test) {
            try {
                Session q(model.get(), projector.string());
                test(q);
                ++passed;
                std::cout << "PASS " << name << '\n';
            } catch (const std::exception & e) {
                ++failures;
                std::cout << "FAIL " << name << ": " << e.what() << '\n';
            }
        };
        run("user-literal", [&](Session & q) {
            expect_success("system", q.s.apply_system_prompt("system", false));
            expect_success("user-literal", q.prompt("Explain <__media__> from the docs."));
            expect_literal(model.get());
        });
        run("system-literal", [&](Session & q) {
            expect_success("system-literal", q.s.apply_system_prompt("Explain <__media__> from the docs.", false));
            expect_literal(model.get());
            expect_success("user", q.prompt("hello"));
        });
        for (const std::string role : {"system", "user", "assistant"}) {
            run(("restore-" + role + "-literal").c_str(), [&](Session & q) {
                std::vector<RestoreTurn> turns = {{"system", "system", {}}, {"user", "hello", {}}, {"assistant", "reply", {}}};
                for (auto & turn : turns) {
                    if (turn.role == role) turn.text = "Explain <__media__> from the docs.";
                }
                expect_success("restore-literal", q.s.restore_history(turns));
                expect_literal(model.get());
                expect_success("user-after-restore", q.prompt("continue"));
            });
        }
        run("ordinary-image", [&](Session & q) {
            expect_success("system", q.s.apply_system_prompt("system", false));
            const std::vector<uint8_t> rgb(16 * 16 * 3, 127);
            expect_success("image", q.s.prefill_image_rgb(rgb.data(), 16, 16));
            std::cout << "live image_tokens=" << image_tokens << '\n';
            REQUIRE(image_tokens > 0, "image embeddings were not decoded");
            expect_success("image-user", q.prompt("describe the image"));
            q.output();
        });
        run("restore-image", [&](Session & q) {
            expect_success("restore-image", q.s.restore_history({
                {"system", "system", {}}, {"user", "describe the image", {encoded_image()}}, {"assistant", "reply", {}}}));
            std::cout << "restored image_tokens=" << image_tokens << '\n';
            REQUIRE(image_tokens > 0, "restored image embeddings were not decoded");
            expect_success("user-after-image-restore", q.prompt("continue"));
            q.output();
        });
        run("image-with-literal", [&](Session & q) {
            expect_success("system", q.s.apply_system_prompt("system", false));
            const auto image = encoded_image();
            expect_success("encoded-image", q.s.prefill_image_encoded(image.data(), image.size()));
            REQUIRE(image_tokens > 0, "encoded image embeddings were not decoded");
            expect_success("image-user-literal", q.prompt("Explain <__media__> and the image."));
            expect_literal(model.get());
            q.output();
        });
    } catch (const std::exception & e) {
        ++failures;
        std::cerr << "FAIL fixture: " << e.what() << '\n';
    }
    std::filesystem::remove(projector);
    std::cout << "RESULT " << passed << " passed, " << failures << " failed\n";
    return failures ? 1 : 0;
}
